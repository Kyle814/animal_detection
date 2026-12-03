# animal_detection

My phone takes pictures automatically and uploads them to an S3 bucket. Each upload triggers an AWS Lambda function that runs a YOLOv8 object detection model on the photo. If it spots an animal, it sends me an alert through Amazon SNS.

The model is a pretrained YOLOv8n, fine-tuned on backyard wildlife (deer, raccoon, fox, squirrel, ...) with a SageMaker spot training job.

```
                       ┌────────────── SageMaker (spot GPU) ──────────────┐
                       │  fine-tunes YOLOv8n on Open Images → best.pt     │
                       └───────────────────────┬──────────────────────────┘
                                               ▼  s3://…-artifacts/models/
Phone ──upload──▶ S3 photos bucket ──event──▶ Lambda (container, YOLOv8) ──▶ SNS ──▶ 📧 / 📱
                                               │
                                               └──▶ CloudWatch metrics (latency, detections)
```

All AWS resources are defined in one CloudFormation template ([infra/template.yaml](infra/template.yaml)).

## Repo layout

| Path | Purpose |
| --- | --- |
| `app.py` | Lambda handler: downloads the photo, runs YOLOv8, publishes an SNS alert, emits metrics |
| `Dockerfile`, `requirements.txt` | Lambda container image (CPU-only PyTorch + ultralytics) |
| `yolov8n.pt` | Pretrained YOLOv8 nano weights, baked into the image as the default model |
| `infra/template.yaml` | CloudFormation: S3 buckets, Lambda, SNS, IAM roles, SageMaker role, phone upload user |
| `infra/deploy.sh` | Builds and pushes the image to ECR, then deploys the stack |
| `infra/deployer-policy.json` | Least-privilege IAM policy for whoever runs the deploy |
| `ecr-lifecycle-policy.json` | Deletes untagged ECR images after 1 day |
| `s3-lifecycle-policy.json` | Standalone copy of the photo lifecycle rule (the template already applies it) |
| `training/` | Dataset prep, SageMaker fine-tuning, false-alert measurement. See [training/README.md](training/README.md) |
| `tests/` | Unit tests (AWS and the model are mocked) |

## Deploy

Prerequisites: AWS CLI v2, Docker, Git Bash (on Windows), and an IAM user with [infra/deployer-policy.json](infra/deployer-policy.json) attached (or admin).

```bash
ALERT_EMAIL=you@example.com ./infra/deploy.sh
```

This creates the ECR repository, builds and pushes the image, and deploys the stack. **Confirm the SNS subscription email** so alerts can reach you. Run `./infra/deploy.sh` again after changing code; it reuses the stack's existing settings.

### Test without the phone

Upload any photos to the photos bucket. Each upload triggers the Lambda exactly like the phone would:

```bash
aws s3 cp training/dataset/images/test/ s3://animal-detection-photos-ACCOUNT_ID-REGION/test/ --recursive
```

### Connect the phone

The stack creates an IAM user that can only upload to the photos bucket. Create a key for it and enter it in your phone's S3 upload app:

```bash
aws iam create-access-key --user-name $(aws cloudformation describe-stacks --stack-name animal-detection \
    --query "Stacks[0].Outputs[?OutputKey=='PhoneUploaderUserName'].OutputValue" --output text)
```

## Fine-tune the model

See [training/README.md](training/README.md). In short:

```bash
python training/prepare_dataset.py                       # Open Images animals (+ backyard backgrounds later)
python training/launch_training.py upload-data
python training/launch_training.py train --wait --deploy  # SageMaker spot GPU → Lambda
```

The Lambda loads the new weights from S3 (`MODEL_S3_URI`), so deploying a model needs no image rebuild.

## Results

Fine-tuned YOLOv8n on 2,342 class-balanced Open Images photos across 9 backyard species (deer, raccoon, fox, squirrel, rabbit, skunk, cat, dog, bird). It ran as a SageMaker managed spot job on an `ml.g5.xlarge` (NVIDIA A10G), 100 epochs.

| Split | Precision | Recall | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- |
| Validation (296 images) | 0.847 | 0.746 | 0.825 | 0.663 |
| **Held-out test (328 images, never trained on)** | **0.747** | **0.693** | **0.755** | **0.591** |

The same photos sent through the live pipeline, before and after fine-tuning:

| Photo | Stock YOLOv8n (COCO) | Fine-tuned |
| --- | --- | --- |
| Deer | "cow" ×2 (0.64) | **deer (0.85)** |
| Raccoon | "bear" (0.91) | **raccoon (0.93)** |

Training and serving numbers:

| | |
| --- | --- |
| Training time / billed time | 36.7 min / 13.4 min (**spot saved 63%**) |
| Warm Lambda: download + inference | 83 ms + 190 ms (319 ms billed duration) |
| Warm upload → alert (end to end) | ~1.6 s |
| Cold start (first photo on a new container) | ~5 s |
| Lambda memory used | ~590 MB of 2,048 MB |

### Camera-trap replay and retraining

Open Images photos are clear and well framed. To test the model on photos that look like a real outdoor camera, 1,630 labeled [ENA24](https://lila.science/datasets/ena24detection) camera-trap photos were replayed through the live pipeline with alerts suppressed ([training/replay_dataset.py](training/replay_dataset.py)). The first model got the species right in only 21.9% of them and detected nothing in 61.3%.

The model was then retrained (v2) with 1,704 ENA24 photos added ([training/add_camera_trap.py](training/add_camera_trap.py)). None of the replay photos were trained on. Camera traps shoot bursts of near-identical frames, so each class was also split by photo ID: the 515 replay photos later in the sequence than any training photo form a **clean** evaluation set. The identical photos were then replayed again.

| ENA24 replay, photo level (threshold 0.5) | v1 | v2 |
| --- | --- | --- |
| **Clean set (515 photos): correct species** | 23.1% | **50.9%** |
| Clean set: no detection | 60.0% | 27.4% |
| All 1,350 photos of trained species: correct species | 21.9% | 75.6% |
| All 1,350: no detection | 61.3% | 14.7% |
| Untrained species (280 photos) that still alerted | 36.8% | 64.3% |
| Open Images test mAP50 (same 328 images) | 0.755 | 0.763 |

The clean-set number is the fair one. Photos from the full set can share a burst with training photos, which inflates the 75.6%. v2 now alerts on more untrained animals, such as opossum and bobcat, often under a similar-looking class like fox. For a backyard alert that's usually fine, but the species name is wrong. Per-class tables: [training/replay/](training/replay/).

v2 training: 3,791 train images, 83.5 min trained / 30.9 min billed on `ml.g5.xlarge` spot. Replay latency (1,630 photos, 1 per second): upload → result p50 1.15 s, p95 1.54 s; inference p50 147 ms.

## Configuration

Stack parameters (set as Lambda environment variables):

| Parameter | Env var | Default | Description |
| --- | --- | --- | --- |
| `AlertEmail` | — | — | Alert recipient (SNS email subscription) |
| `TargetAnimals` | `TARGET_ANIMALS` | COCO animals | Comma-separated classes that alert. Set automatically when a fine-tuned model is deployed |
| `ConfidenceThreshold` | `CONFIDENCE_THRESHOLD` | `0.5` | Minimum detection confidence |
| `ModelS3Uri` | `MODEL_S3_URI` | empty | Fine-tuned weights in S3. Empty = baked-in `yolov8n.pt` |

Also supported directly as env vars: `INCLUDE_IMAGE_LINK` (adds a pre-signed photo link), `IMAGE_LINK_EXPIRY_SECONDS`, `LOG_LEVEL`.

## Metrics

Each processed photo writes CloudWatch metrics to the `AnimalDetection` namespace via [Embedded Metric Format](https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/CloudWatch_Embedded_Metric_Format.html):

| Metric | Unit | Meaning |
| --- | --- | --- |
| `PhotosProcessed` | Count | Photos analyzed |
| `AlertsSent` | Count | Photos that triggered an alert |
| `AnimalsDetected` | Count | Animals found in a photo |
| `Detections` (dimension `Animal`) | Count | Detections per species |
| `EndToEndLatency` | ms | From S3 receiving the photo to detection finished / alert sent |
| `InferenceLatency` | ms | YOLOv8 inference time |
| `DownloadLatency` | ms | S3 download time |
| `ImageSize` | Bytes | Size of each photo |

Training jobs report `precision`, `recall`, `mAP50` and `mAP50-95` (val and held-out test) in the SageMaker console.

## Testing

```bash
python -m unittest discover tests
```
