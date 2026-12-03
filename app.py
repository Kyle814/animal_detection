"""Backyard animal detection Lambda.

Flow: phone auto-uploads a photo to S3 -> S3 event invokes this Lambda ->
YOLOv8 looks for animals -> if any are found, an SNS alert is published.
"""

import json
import logging
import os
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from urllib.parse import unquote_plus

import boto3

logger = logging.getLogger()
logger.setLevel(os.environ.get("LOG_LEVEL", "INFO"))

# Every animal class in the COCO dataset that YOLOv8 is trained on.
COCO_ANIMALS = "bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe"

TARGET_ANIMALS = {
    a.strip().lower()
    for a in os.environ.get("TARGET_ANIMALS", COCO_ANIMALS).split(",")
    if a.strip()
}
CONFIDENCE_THRESHOLD = float(os.environ.get("CONFIDENCE_THRESHOLD", "0.5"))
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    os.path.join(os.environ.get("LAMBDA_TASK_ROOT", "/var/task"), "yolov8n.pt"),
)
# Optional: load weights from S3 (e.g. a fine-tuned best.pt) instead of the baked-in
# model, so a new model can be deployed without rebuilding the container image.
MODEL_S3_URI = os.environ.get("MODEL_S3_URI", "")
# Optional: include a temporary link to the photo in the alert.
INCLUDE_IMAGE_LINK = os.environ.get("INCLUDE_IMAGE_LINK", "false").lower() == "true"
IMAGE_LINK_EXPIRY_SECONDS = int(os.environ.get("IMAGE_LINK_EXPIRY_SECONDS", "86400"))
# Photos under this prefix are processed and measured but never alert. Used to replay
# labeled datasets through the live pipeline for evaluation (training/replay_dataset.py).
REPLAY_PREFIX = os.environ.get("REPLAY_PREFIX", "replay/")

s3_client = boto3.client("s3")
sns_client = boto3.client("sns")

METRICS_NAMESPACE = os.environ.get("METRICS_NAMESPACE", "AnimalDetection")

_model = None


def emit_metrics(metrics, dimensions=None, properties=None):
    """Publish CloudWatch metrics via Embedded Metric Format (a JSON log line).

    CloudWatch turns these log lines into metrics automatically, so no extra
    API calls, IAM permissions, or packages are needed.
    metrics: {name: (value, unit)}
    properties: extra log-only fields (searchable in Logs Insights, not metrics)
    """
    dims = {"Service": "animal-detection", **(dimensions or {})}
    payload = {
        "_aws": {
            "Timestamp": int(time.time() * 1000),
            "CloudWatchMetrics": [
                {
                    "Namespace": METRICS_NAMESPACE,
                    "Dimensions": [list(dims)],
                    "Metrics": [{"Name": n, "Unit": u} for n, (_, u) in metrics.items()],
                }
            ],
        },
        **(properties or {}),
        **dims,
        **{n: v for n, (v, _) in metrics.items()},
    }
    print(json.dumps(payload))


def seconds_since_upload(record):
    """Time between S3 receiving the photo and now (None if unavailable)."""
    event_time = record.get("eventTime")
    if not event_time:
        return None
    uploaded = datetime.fromisoformat(event_time.replace("Z", "+00:00"))
    return (datetime.now(timezone.utc) - uploaded).total_seconds()


def get_model():
    """Load YOLO once per container so warm invocations skip the load."""
    global _model
    if _model is None:
        from ultralytics import YOLO

        path = MODEL_PATH
        if MODEL_S3_URI:
            bucket, _, key = MODEL_S3_URI.removeprefix("s3://").partition("/")
            path = os.path.join(tempfile.gettempdir(), os.path.basename(key))
            logger.info("Downloading model from %s", MODEL_S3_URI)
            s3_client.download_file(bucket, key, path)
        logger.info("Loading model from %s", path)
        _model = YOLO(path)
    return _model


def detect_animals(image_path):
    """Return a Counter of {animal: count} for confident detections."""
    model = get_model()
    results = model(image_path, conf=CONFIDENCE_THRESHOLD, verbose=False)

    found = Counter()
    for result in results:
        for box in result.boxes:
            label = model.names[int(box.cls[0])].lower()
            confidence = float(box.conf[0])
            if label in TARGET_ANIMALS and confidence >= CONFIDENCE_THRESHOLD:
                found[label] += 1
                logger.info("Detected %s (%.2f)", label, confidence)
    return found


def build_message(found, bucket, key):
    summary = ", ".join(
        f"{count} {animal}" if count > 1 else animal
        for animal, count in found.most_common()
    )
    lines = ["🚨 Wildlife Alert! 🚨", f"Detected: {summary}", f"Photo: {key}"]
    if INCLUDE_IMAGE_LINK:
        url = s3_client.generate_presigned_url(
            "get_object",
            Params={"Bucket": bucket, "Key": key},
            ExpiresIn=IMAGE_LINK_EXPIRY_SECONDS,
        )
        lines.append(url)
    return "\n".join(lines)


def process_record(record):
    bucket = record["s3"]["bucket"]["name"]
    # S3 URL-encodes keys in event payloads (spaces become '+', etc.).
    key = unquote_plus(record["s3"]["object"]["key"])

    ext = os.path.splitext(key)[1].lower()
    if ext not in IMAGE_EXTENSIONS:
        logger.info("Skipping non-image object s3://%s/%s", bucket, key)
        return {"key": key, "skipped": True}

    # Use a unique temp file so nested keys work and /tmp doesn't fill up
    # across warm invocations.
    fd, local_path = tempfile.mkstemp(suffix=ext)
    os.close(fd)
    try:
        download_start = time.perf_counter()
        s3_client.download_file(bucket, key, local_path)
        image_bytes = os.path.getsize(local_path)
        inference_start = time.perf_counter()
        found = detect_animals(local_path)
        inference_ms = (time.perf_counter() - inference_start) * 1000
        download_ms = (inference_start - download_start) * 1000
    finally:
        os.remove(local_path)

    replay = bool(REPLAY_PREFIX) and key.startswith(REPLAY_PREFIX)
    alerted = bool(found) and not replay
    if alerted:
        sns_client.publish(
            TopicArn=os.environ["SNS_TOPIC_ARN"],
            Message=build_message(found, bucket, key),
            Subject="Backyard Wildlife Alert",
        )
        logger.info("Alert sent for s3://%s/%s: %s", bucket, key, dict(found))
    elif found:
        logger.info("Replay photo, alert suppressed: s3://%s/%s: %s", bucket, key, dict(found))
    else:
        logger.info("No animals in s3://%s/%s", bucket, key)

    metrics = {
        "PhotosProcessed": (1, "Count"),
        "AlertsSent": (1 if alerted else 0, "Count"),
        "AnimalsDetected": (sum(found.values()), "Count"),
        "DownloadLatency": (download_ms, "Milliseconds"),
        "InferenceLatency": (inference_ms, "Milliseconds"),
        "ImageSize": (image_bytes, "Bytes"),
    }
    # Upload-to-result latency: S3 receiving the photo -> detection done / alert sent.
    latency = seconds_since_upload(record)
    if latency is not None:
        metrics["EndToEndLatency"] = (latency * 1000, "Milliseconds")
    emit_metrics(metrics, properties={
        "Source": "replay" if replay else "live",
        "Key": key,
        "Animals": dict(found),
    })
    # Per-species counts track real backyard visitors only, so replays don't skew them.
    for animal, count in (found.items() if not replay else ()):
        emit_metrics({"Detections": (count, "Count")}, {"Animal": animal})

    return {"key": key, "animals": dict(found)}


def lambda_handler(event, context):
    results = [process_record(r) for r in event.get("Records", [])]
    return {"statusCode": 200, "body": json.dumps(results)}
