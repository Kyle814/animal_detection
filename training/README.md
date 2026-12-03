# Fine-tuning YOLOv8 for backyard wildlife

The stock `yolov8n.pt` is trained on COCO, which has no deer, raccoon, fox, squirrel, rabbit or skunk. In testing it called a deer a "cow" and a raccoon a "bear". These scripts fine-tune it on SageMaker using public Open Images photos, so no backyard sightings are needed. Empty frames from your own camera can be added later to cut false alerts.

Requires the stack from `infra/` to be deployed (it creates the artifacts bucket and SageMaker role).

```bash
pip install -r training/requirements.txt
```

## 1. Build the dataset

```bash
python training/prepare_dataset.py
```

- Downloads Open Images V7 photos of deer, raccoon, fox, squirrel, rabbit, skunk, cat, dog and bird. Change the list with `--classes`.
- **Samples per class** (default up to 300 train / 40 val / 40 test images each). Random sampling would give about 900 bird boxes and 1 fox, because Open Images is dominated by dogs and birds. Skunk has only about 40 usable images, so it will be the weakest class.
- Skips drawings and cartoons (`IsDepiction`).
- The **test** split is never trained on. It gives an unbiased score and doubles as photos for testing the pipeline.
- Writes `training/dataset/data.yaml`.

The first run downloads the Open Images training label file (about 2 GB) and needs about 5 GB of free disk.

Once the phone has collected some photos, add empty backyard frames as background images:

```bash
python training/prepare_dataset.py --bucket animal-detection-photos-ACCOUNT_ID-REGION --backgrounds 300
```

The background filter uses the stock model, so it can miss animals it doesn't know or small ones. Skim the `bg_*` images and delete any that contain an animal.

### Add camera-trap photos

Open Images photos are mostly daytime and well framed. Replaying ENA24 camera-trap photos through the pipeline (step 4) showed the model misses most animals in camera-trap shots, which include night IR, motion blur and small, distant animals. This step adds labeled ENA24 photos to the train and val splits in S3. The Open Images test split stays unchanged, so test mAP50 still compares with earlier models.

```bash
python training/add_camera_trap.py            # dry run: counts per class
python training/add_camera_trap.py --apply
```

- Photos from the replay run (`--exclude-run`, default `ena24-full`) are never trained on.
- Camera traps shoot in bursts, so neighbouring photos are near-duplicates. Each class's photo IDs are split 60/40: training photos come only from the early block, with a 10-ID gap at the boundary. The replay photos in the late block are written to `replay/ena24-full/clean_eval.json` as a clean evaluation subset.
- Photos are copied straight from LILA's public bucket to S3. Don't run `upload-data` afterwards: `--delete` would remove them unless they are also in `training/dataset/`.

## 2. Upload and train on SageMaker

```bash
python training/launch_training.py upload-data
python training/launch_training.py train --wait --deploy
```

- Runs [sagemaker/train.py](sagemaker/train.py) on a **spot** GPU (`ml.g6.xlarge` by default; `--instance-type ml.g5.xlarge` if g6 spot capacity is unavailable). `--on-demand` disables spot.
- Checkpoints sync to S3, so a spot interruption resumes instead of restarting.
- Per-epoch `precision`, `recall`, `mAP50`, `mAP50-95` appear as metrics in the SageMaker console, plus final val and held-out test scores.
- When done, it prints training vs billed time (the spot saving), downloads weights, metrics and plots to `training/models/<job>/`, and with `--deploy` points the Lambda at the new model by updating the stack (`ModelS3Uri`, `TargetAnimals`). No image rebuild is needed.

Deploy, or roll back to, any finished job:

```bash
python training/launch_training.py deploy yolo-finetune-YYYYMMDD-HHMMSS
```

New accounts often have a GPU quota of 0 for some instance types. Check **Service Quotas → SageMaker → "ml.<type> for spot training job usage"**.

## 3. Measure false alerts

Count how many photos from a day would trigger an alert. Most backyard photos are empty, so most alerts are false. Compare the stock and fine-tuned models:

```bash
python training/count_false_alerts.py --bucket BUCKET --date 2026-12-01 --save-flagged flagged/
python training/count_false_alerts.py --bucket BUCKET --date 2026-12-01 \
    --model training/models/<job>/best.pt --save-flagged flagged-after/
```

Look through the `flagged/` folders: every photo without a real animal is a false alert.

## 4. Replay camera-trap photos through the live pipeline

[replay_dataset.py](replay_dataset.py) uploads labeled ENA24 photos under `replay/` in the photos bucket. The Lambda processes them like phone photos but sends no alerts, and `evaluate` scores the results from its logs:

```bash
python training/replay_dataset.py replay --run-id ena24-full
python training/replay_dataset.py evaluate ena24-full

# After retraining: the identical photos, scored in full and on the clean subset
python training/replay_dataset.py replay --from-run ena24-full --run-id ena24-full-v2
python training/replay_dataset.py evaluate ena24-full-v2
python training/replay_dataset.py evaluate ena24-full-v2 --only training/replay/ena24-full/clean_eval.json
```
