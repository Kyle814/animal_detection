"""Add ENA24 camera-trap photos to the training dataset in S3, without leaking the replay set.

The Open Images dataset taught the model what each animal looks like in ordinary
photos, but the ENA24 replay showed it misses most animals in camera-trap shots
(night IR, motion blur, animals small in the frame). This adds labeled camera-trap
photos to the train and val splits. The Open Images test split stays as it was, so
test mAP50 can be compared with earlier models.

Camera traps shoot in bursts, so neighbouring ENA24 photos are near-duplicates. To
keep a clean evaluation set, each class's photo IDs are sorted and split: the early
block (minus a gap at the boundary) can be used for training, and the replay photos
in the late block form the clean evaluation subset. Photos in the replay run are
never used for training.

Photos are copied from LILA's public bucket straight into the artifacts bucket;
nothing is stored on the local disk.

  python training/add_camera_trap.py            # dry run: show counts
  python training/add_camera_trap.py --apply    # copy photos + write labels to S3
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
from botocore import UNSIGNED
from botocore.config import Config

from replay_dataset import (CLASS_MAP, RUNS_DIR, SOURCE_BUCKET, SOURCE_PREFIX, SOURCE_REGION,
                            load_labels)

CLASSES = ["deer", "raccoon", "fox", "squirrel", "rabbit", "skunk", "cat", "dog", "bird"]  # data.yaml order


def build_split(labels_path, exclude_run, train_frac, gap, per_class, val_frac, seed):
    d = json.loads(Path(labels_path).read_text())
    cats = {c["id"]: c["name"] for c in d["categories"]}
    images = {i["id"]: i for i in d["images"]}
    boxes = defaultdict(list)
    for a in d["annotations"]:
        boxes[a["image_id"]].append((cats[a["category_id"]], a["bbox"]))

    manifest = json.loads((RUNS_DIR / exclude_run / "manifest.json").read_text())
    replayed = {p["key"].rsplit("/", 1)[1]: p["label"] for p in manifest["photos"]}

    # Photos whose every box maps to the same trained class.
    by_class = defaultdict(list)
    for image_id, bs in boxes.items():
        mapped = {CLASS_MAP.get(name) for name, _ in bs}
        if len(mapped) == 1 and None not in mapped:
            by_class[mapped.pop()].append(int(image_id))

    rng = random.Random(seed)
    train, val, clean_eval = [], [], []
    for cls in CLASSES:
        ids = sorted(by_class[cls])
        cut = ids[int(len(ids) * train_frac)]
        pool = [i for i in ids if i < cut - gap and f"{i}.jpg" not in replayed]
        clean_eval += [f"{i}.jpg" for i in ids if i >= cut and f"{i}.jpg" in replayed]
        rng.shuffle(pool)
        pool = pool[:per_class]
        n_val = round(len(pool) * val_frac)
        val += [(i, cls) for i in pool[:n_val]]
        train += [(i, cls) for i in pool[n_val:]]

    def label_lines(i):
        img = images[str(i)]
        w, h = img["width"], img["height"]
        lines = []
        for name, (x, y, bw, bh) in boxes[str(i)]:
            cx, cy = min(max((x + bw / 2) / w, 0), 1), min(max((y + bh / 2) / h, 0), 1)
            lines.append(f"{CLASSES.index(CLASS_MAP[name])} {cx:.6f} {cy:.6f} "
                         f"{min(bw / w, 1):.6f} {min(bh / h, 1):.6f}")
        return "\n".join(lines) + "\n"

    items = [("train", i, c, label_lines(i)) for i, c in train] + [("val", i, c, label_lines(i)) for i, c in val]
    return items, sorted(clean_eval, key=lambda f: int(f[:-4]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stack", default="animal-detection")
    p.add_argument("--region", default=None)
    p.add_argument("--labels", default=str(RUNS_DIR / "ena24.json"))
    p.add_argument("--exclude-run", default="ena24-full", help="Replay run whose photos stay out of training")
    p.add_argument("--train-frac", type=float, default=0.6, help="Early share of each class's IDs usable for training")
    p.add_argument("--gap", type=int, default=10, help="IDs skipped at the boundary (burst neighbours)")
    p.add_argument("--per-class", type=int, default=300)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--apply", action="store_true", help="Copy to S3 (default: dry run)")
    args = p.parse_args()

    load_labels(args.labels)  # downloads ena24.json if missing
    items, clean_eval = build_split(args.labels, args.exclude_run, args.train_frac, args.gap,
                                    args.per_class, args.val_frac, args.seed)
    counts = Counter((s, c) for s, _, c, _ in items)
    for split in ("train", "val"):
        print(f"{split:>5}: {sum(v for (s, _), v in counts.items() if s == split):>4}  " +
              ", ".join(f"{c} {counts[(split, c)]}" for c in CLASSES))
    print(f"clean eval subset of {args.exclude_run}: {len(clean_eval)} photos")

    split_file = RUNS_DIR / args.exclude_run / "clean_eval.json"
    if not args.apply:
        print("Dry run. Re-run with --apply to copy to S3.")
        return
    split_file.write_text(json.dumps({
        "description": "Replay photos later in each class's ID sequence than any ENA24 training photo",
        "train_frac": args.train_frac, "gap": args.gap, "photos": clean_eval}, indent=1))

    session = boto3.Session(region_name=args.region)
    outputs = session.client("cloudformation").describe_stacks(StackName=args.stack)["Stacks"][0]["Outputs"]
    bucket = {o["OutputKey"]: o["OutputValue"] for o in outputs}["ArtifactsBucketName"]
    src = boto3.client("s3", region_name=SOURCE_REGION, config=Config(signature_version=UNSIGNED))
    dst = session.client("s3")

    def copy(item):
        split, i, _, label = item
        body = src.get_object(Bucket=SOURCE_BUCKET, Key=f"{SOURCE_PREFIX}{i}.jpg")["Body"].read()
        dst.put_object(Bucket=bucket, Key=f"dataset/images/{split}/ena24_{i}.jpg", Body=body,
                       ContentType="image/jpeg")
        dst.put_object(Bucket=bucket, Key=f"dataset/labels/{split}/ena24_{i}.txt", Body=label.encode())

    with ThreadPoolExecutor(16) as pool:
        for n, _ in enumerate(pool.map(copy, items), 1):
            if n % 200 == 0 or n == len(items):
                print(f"  copied {n}/{len(items)}", flush=True)
    print(f"Done. Clean eval list: {split_file}")


if __name__ == "__main__":
    main()
