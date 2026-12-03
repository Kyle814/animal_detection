"""Build a YOLO fine-tuning dataset for backyard wildlife.

1. Downloads labeled animal photos from Google's Open Images V7 (boxes included).
2. Mixes in empty photos of YOUR backyard from S3 as "background" images
   (images with no labels), which teach the model what "nothing there" looks like
   and cut down false alerts.
3. Writes data.yaml, ready for `yolo detect train`.

Example:
  python training/prepare_dataset.py --bucket my-bucket --backgrounds 300

Then train (a free Colab/Kaggle GPU works well):
  yolo detect train model=yolov8n.pt data=training/dataset/data.yaml epochs=100 imgsz=640
"""

import argparse
import random
import re
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# Open Images class names (case-sensitive). Backyard visitors in North America.
DEFAULT_CLASSES = "Deer,Raccoon,Fox,Squirrel,Rabbit,Skunk,Cat,Dog,Bird"
COCO_ANIMALS = {"bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--classes", default=DEFAULT_CLASSES,
                   help=f"Comma-separated Open Images classes (default: {DEFAULT_CLASSES})")
    # Sampled PER CLASS so rare animals (raccoon, fox, skunk) aren't drowned out by the
    # tens of thousands of dog/bird photos in Open Images.
    p.add_argument("--train-per-class", type=int, default=300, help="Max training photos per class")
    p.add_argument("--val-per-class", type=int, default=40, help="Max validation photos per class")
    p.add_argument("--test-per-class", type=int, default=40,
                   help="Max test photos per class. Never trained on: for an unbiased score and "
                        "for uploading to S3 to test the pipeline")
    p.add_argument("--bucket", help="S3 bucket with your backyard photos (for background images)")
    p.add_argument("--prefix", default="", help="S3 key prefix to sample backgrounds from")
    p.add_argument("--backgrounds", type=int, default=300, help="Number of backyard background photos")
    p.add_argument("--filter-conf", type=float, default=0.25,
                   help="Skip backyard photos where the stock model sees an animal at this confidence "
                        "(keeps real animals out of the 'empty' set). 0 disables the filter.")
    p.add_argument("--out", default=str(REPO_ROOT / "training" / "dataset"))
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def balanced_image_ids(split_dir, classes, per_class, seed):
    """Pick up to `per_class` image IDs for each class from the Open Images box labels.

    Skips drawings/cartoons (IsDepiction=1). Returns (ids, {class: count}).
    """
    names = dict(line.strip().split(",", 1) for line in
                 (split_dir / "metadata" / "classes.csv").read_text(encoding="utf-8").splitlines())
    mid_to_class = {mid: name for mid, name in names.items() if name in classes}
    missing = set(classes) - set(mid_to_class.values())
    if missing:
        sys.exit(f"Not Open Images classes: {sorted(missing)}")

    candidates = {c: set() for c in classes}
    with open(split_dir / "labels" / "detections.csv", encoding="utf-8") as f:
        next(f)
        for line in f:
            cols = line.split(",", 12)
            # cols: ImageID, Source, LabelName, Confidence, XMin..YMax, IsOccluded, IsTruncated,
            #       IsGroupOf, IsDepiction, ...
            if cols[2] in mid_to_class and cols[11] == "0":
                candidates[mid_to_class[cols[2]]].add(cols[0])

    rng = random.Random(seed)
    chosen, counts = set(), {}
    # Rarest classes first, so their images are claimed before the common ones fill up.
    for c in sorted(classes, key=lambda c: len(candidates[c])):
        pool = sorted(candidates[c] - chosen)
        rng.shuffle(pool)
        already = sum(1 for i in chosen if i in candidates[c])
        pick = pool[:max(0, per_class - already)]
        chosen.update(pick)
        counts[c] = already + len(pick)
    return sorted(chosen), counts


def download_open_images(classes, out, train_n, val_n, test_n, seed):
    import fiftyone as fo
    import fiftyone.zoo as foz

    zoo_dir = Path(fo.config.dataset_zoo_dir) / "open-images-v7"
    splits = [("train", "train", train_n), ("validation", "val", val_n), ("test", "test", test_n)]
    for oi_split, yolo_split, n in splits:
        if n <= 0:
            continue
        labels_csv = zoo_dir / oi_split / "labels" / "detections.csv"
        if not labels_csv.exists():
            print(f"Downloading Open Images '{oi_split}' box labels (the train file is ~2 GB)...")
            foz.load_zoo_dataset("open-images-v7", split=oi_split, label_types=["detections"],
                                 classes=classes, max_samples=1, dataset_name="backyard-tmp",
                                 drop_existing_dataset=True).delete()

        image_ids, counts = balanced_image_ids(zoo_dir / oi_split, classes, n, seed)
        print(f"'{oi_split}': {len(image_ids)} photos, per class: {counts}")
        ds = foz.load_zoo_dataset(
            "open-images-v7",
            split=oi_split,
            label_types=["detections"],
            classes=classes,
            image_ids=image_ids,
            only_matching=True,  # keep only boxes for the classes we asked for
            dataset_name=f"backyard-wildlife-{oi_split}",
            drop_existing_dataset=True,
        )
        label_field = next(iter(ds.get_field_schema(embedded_doc_type=fo.Detections)))
        ds.export(
            export_dir=str(out),
            dataset_type=fo.types.YOLOv5Dataset,
            label_field=label_field,
            split=yolo_split,
            classes=classes,  # fixes the class order so it matches data.yaml
        )
        print(f"  exported {len(ds)} photos to {out}/images/{yolo_split}")


def list_s3_photos(s3, bucket, prefix):
    keys = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        keys += [o["Key"] for o in page.get("Contents", [])
                 if Path(o["Key"]).suffix.lower() in IMAGE_EXTENSIONS]
    return keys


def add_backgrounds(bucket, prefix, count, filter_conf, out, seed):
    import boto3

    s3 = boto3.client("s3")
    keys = list_s3_photos(s3, bucket, prefix)
    if not keys:
        sys.exit(f"No photos found in s3://{bucket}/{prefix}")
    random.Random(seed).shuffle(keys)
    print(f"Found {len(keys)} backyard photos; picking {count} empty ones as backgrounds...")

    model = None
    if filter_conf > 0:
        from ultralytics import YOLO

        model = YOLO(str(REPO_ROOT / "yolov8n.pt"))

    cache = out / "_s3_cache"
    cache.mkdir(parents=True, exist_ok=True)
    added = skipped = 0
    for key in keys:
        if added >= count:
            break
        local = cache / re.sub(r"[^\w.-]", "_", key)
        if not local.exists():
            s3.download_file(bucket, key, str(local))

        if model is not None:
            result = model(str(local), conf=filter_conf, verbose=False)[0]
            if any(model.names[int(b.cls[0])] in COCO_ANIMALS for b in result.boxes):
                skipped += 1
                continue

        split = "val" if added % 5 == 0 else "train"  # 80/20 split
        name = "bg_" + local.name
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        shutil.copy(local, out / "images" / split / name)
        (out / "labels" / split / (Path(name).stem + ".txt")).touch()  # empty = no objects
        added += 1

    shutil.rmtree(cache)
    print(f"  added {added} background photos (skipped {skipped} that may contain an animal)")
    if added < count:
        print(f"  warning: only found {added} of the {count} requested", file=sys.stderr)


def write_data_yaml(out, classes):
    # Lowercase names so they match TARGET_ANIMALS in the Lambda.
    lines = [f"path: {out.resolve().as_posix()}", "train: images/train", "val: images/val"]
    if (out / "images" / "test").is_dir():
        lines.append("test: images/test")
    lines.append("names:")
    lines += [f"  {i}: {c.lower()}" for i, c in enumerate(classes)]
    (out / "data.yaml").write_text("\n".join(lines) + "\n")
    # fiftyone also writes a dataset.yaml; remove it so there's one source of truth.
    (out / "dataset.yaml").unlink(missing_ok=True)


def summarize(out):
    for split in ("train", "val", "test"):
        images = list((out / "images" / split).glob("*"))
        bg = sum(1 for p in images if p.name.startswith("bg_"))
        print(f"  {split}: {len(images)} images ({len(images) - bg} animal, {bg} background)")


def main():
    args = parse_args()
    out = Path(args.out)
    classes = [c.strip() for c in args.classes.split(",") if c.strip()]

    download_open_images(classes, out, args.train_per_class, args.val_per_class, args.test_per_class,
                         args.seed)
    if args.bucket and args.backgrounds > 0:
        add_backgrounds(args.bucket, args.prefix, args.backgrounds, args.filter_conf, out, args.seed)
    else:
        print("No --bucket given; skipping backyard background photos (recommended to add them).")
    write_data_yaml(out, classes)

    print(f"\nDataset ready: {out / 'data.yaml'}")
    summarize(out)
    print("\nSet TARGET_ANIMALS in the Lambda to: " + ",".join(c.lower() for c in classes))


if __name__ == "__main__":
    main()
