"""Run a YOLO model over a batch of backyard photos and report how many would alert.

Since most backyard photos are empty, nearly every alert is a false alert. Run this
with the current model to get a "before" number, then again with your fine-tuned
model to get the "after".

Examples:
  # Last 24 hours of photos in S3 with the current model
  python training/count_false_alerts.py --bucket my-bucket

  # A specific day, saving flagged photos (with boxes drawn) for review
  python training/count_false_alerts.py --bucket my-bucket --date 2026-12-01 --save-flagged flagged/

  # A local folder with a fine-tuned model
  python training/count_false_alerts.py --local-dir photos/ --model runs/detect/train/weights/best.pt
"""

import argparse
import csv
import os
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent
COCO_ANIMALS = "bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--bucket", help="S3 bucket the phone uploads to")
    src.add_argument("--local-dir", help="Folder of photos instead of S3")
    p.add_argument("--prefix", default="", help="S3 key prefix (folder) to scan")
    p.add_argument("--date", help="Only photos uploaded on this UTC date (YYYY-MM-DD)")
    p.add_argument("--hours", type=float, default=24, help="Otherwise, photos from the last N hours (default 24)")
    p.add_argument("--max", type=int, default=0, help="Stop after N photos (0 = no limit)")
    p.add_argument("--cache-dir", default=str(REPO_ROOT / "training" / "cache"),
                   help="Where S3 photos are downloaded (reused on later runs)")
    p.add_argument("--model", default=str(REPO_ROOT / "yolov8n.pt"))
    p.add_argument("--conf", type=float, default=0.5, help="Confidence threshold (match CONFIDENCE_THRESHOLD)")
    p.add_argument("--classes", default=None,
                   help="Comma-separated classes that alert (default: COCO animals for the stock "
                        "model, or every class for a fine-tuned model)")
    p.add_argument("--save-flagged", help="Folder to save flagged photos with boxes drawn, for review")
    p.add_argument("--csv", default="false_alerts.csv", help="Per-photo results file")
    return p.parse_args()


def s3_photos(args):
    """Yield local paths of S3 photos in the requested time window (downloading if needed)."""
    import boto3

    s3 = boto3.client("s3")
    if args.date:
        start = datetime.strptime(args.date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        end = start + timedelta(days=1)
    else:
        end = datetime.now(timezone.utc)
        start = end - timedelta(hours=args.hours)

    cache = Path(args.cache_dir) / args.bucket
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=args.bucket, Prefix=args.prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if Path(key).suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            if not (start <= obj["LastModified"] < end):
                continue
            local = cache / key
            if not local.exists() or local.stat().st_size != obj["Size"]:
                local.parent.mkdir(parents=True, exist_ok=True)
                s3.download_file(args.bucket, key, str(local))
            yield local


def local_photos(args):
    for path in sorted(Path(args.local_dir).rglob("*")):
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def main():
    args = parse_args()
    model = YOLO(args.model)
    names = {i: n.lower() for i, n in model.names.items()}

    if args.classes:
        targets = {c.strip().lower() for c in args.classes.split(",") if c.strip()}
    elif "person" in names.values():  # stock COCO model
        targets = set(COCO_ANIMALS.split(","))
    else:  # fine-tuned model: every class it knows is an animal
        targets = set(names.values())
    unknown = targets - set(names.values())
    if unknown:
        print(f"Warning: model has no class named {sorted(unknown)}", file=sys.stderr)

    if args.save_flagged:
        os.makedirs(args.save_flagged, exist_ok=True)

    photos = s3_photos(args) if args.bucket else local_photos(args)
    total = flagged = 0
    per_animal = Counter()
    rows = []
    for path in photos:
        if args.max and total >= args.max:
            break
        total += 1
        result = model(str(path), conf=args.conf, verbose=False)[0]
        found = Counter(
            names[int(b.cls[0])] for b in result.boxes
            if names[int(b.cls[0])] in targets and float(b.conf[0]) >= args.conf
        )
        if found:
            flagged += 1
            per_animal.update(found)
            if args.save_flagged:
                result.save(filename=str(Path(args.save_flagged) / f"{total:05d}_{path.name}"))
        rows.append({"photo": str(path), "alert": bool(found),
                     "animals": ";".join(f"{a}:{c}" for a, c in found.items())})
        if total % 100 == 0:
            print(f"...{total} photos, {flagged} would alert", file=sys.stderr)

    with open(args.csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["photo", "alert", "animals"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nModel:            {args.model}")
    print(f"Confidence:       {args.conf}")
    print(f"Photos scanned:   {total}")
    print(f"Would alert:      {flagged} ({flagged / total:.1%})" if total else "Would alert:      0")
    if per_animal:
        print("By animal:        " + ", ".join(f"{a} {c}" for a, c in per_animal.most_common()))
    print(f"Per-photo results: {args.csv}")
    if flagged:
        print("\nReview the flagged photos: any without a real animal are false alerts.")


if __name__ == "__main__":
    main()
