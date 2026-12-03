"""Replay a labeled camera-trap dataset through the LIVE pipeline and score it.

Streams ENA24 camera-trap photos (Eastern North America, CDLA-Permissive) from
LILA's public S3 bucket straight into the photos bucket under replay/<run>/, at a
steady pace like a real camera. The deployed Lambda processes each one exactly as
it would a phone photo, but photos under replay/ never send alerts. Nothing is
stored on the local disk.

Afterwards, `evaluate` pulls each photo's detections and latencies from the
Lambda's CloudWatch logs and compares them with the ENA24 labels.

  python training/replay_dataset.py replay --per-class 150
  python training/replay_dataset.py evaluate <run-id>

  # After retraining: replay the identical photos, then score all of them and the clean subset
  python training/replay_dataset.py replay --from-run ena24-full --run-id ena24-full-v2
  python training/replay_dataset.py evaluate ena24-full-v2 --only training/replay/ena24-full/clean_eval.json
"""

import argparse
import json
import random
import statistics
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import boto3
from botocore import UNSIGNED
from botocore.config import Config

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = REPO_ROOT / "training" / "replay"
LABELS_URL = "https://storage.googleapis.com/public-datasets-lila/ena24/ena24.json"
SOURCE_BUCKET = "us-west-2.opendata.source.coop"
SOURCE_PREFIX = "agentmorris/lila-wildlife/ena24/images/"
SOURCE_REGION = "us-west-2"
LOG_GROUP = "/aws/lambda/animal-detection"

# ENA24 species -> the fine-tuned model's class. Anything else is "other wildlife"
# the model was never trained on (scored only on whether it still alerts).
CLASS_MAP = {
    "White_Tailed_Deer": "deer",
    "Northern Raccoon": "raccoon",
    "Grey Fox": "fox", "Red Fox": "fox",
    "Eastern Fox Squirrel": "squirrel", "Eastern Gray Squirrel": "squirrel",
    "Eastern Cottontail": "rabbit",
    "Striped Skunk": "skunk",
    "Domestic Cat": "cat",
    "Dog": "dog",
    "American Crow": "bird", "Bird": "bird", "Wild Turkey": "bird", "Chicken": "bird",
}
SKIP = {"Human", "Vehicle"}  # human images were removed from ENA24's public release


def load_labels(path):
    path = Path(path)
    if not path.exists():
        print(f"Downloading ENA24 labels to {path}...")
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(LABELS_URL, path)
    d = json.loads(path.read_text())
    cats = {c["id"]: c["name"] for c in d["categories"]}
    species = defaultdict(set)
    for a in d["annotations"]:
        species[a["image_id"]].add(cats[a["category_id"]])
    files = {i["id"]: i["file_name"] for i in d["images"]}
    # Single-species photos only, so "the right animal was detected" is unambiguous.
    return {files[i]: s.pop() for i, s in species.items() if len(s) == 1 and not s & SKIP}


def pick(photos, per_class, other_per_class, seed):
    """Spread picks evenly across the ENA24 species that map to each class."""
    rng = random.Random(seed)
    by_species = defaultdict(list)
    for f, sp in sorted(photos.items()):
        by_species[sp].append(f)
    for files in by_species.values():
        rng.shuffle(files)

    chosen = []
    groups = defaultdict(list)
    for sp in by_species:
        groups[CLASS_MAP.get(sp, f"other:{sp}")].append(sp)
    for label, sps in sorted(groups.items()):
        quota = other_per_class if label.startswith("other:") else per_class
        take, i = [], 0
        while len(take) < quota and any(by_species[s] for s in sps):
            sp = sps[i % len(sps)]
            if by_species[sp]:
                take.append((by_species[sp].pop(), sp, label))
            i += 1
        chosen += take
    rng.shuffle(chosen)  # interleave species, like a real camera
    return chosen


def cmd_replay(args, photos_bucket, session):
    if args.from_run:  # the same photos, in the same order, for a like-for-like comparison
        prev = json.loads((RUNS_DIR / args.from_run / "manifest.json").read_text())["photos"]
        chosen = [(p["key"].rsplit("/", 1)[1], p["species"], p["label"]) for p in prev]
    else:
        chosen = pick(load_labels(args.labels), args.per_class, args.other_per_class, args.seed)
    run_id = args.run_id or f"ena24-{datetime.now():%Y%m%d-%H%M%S}"
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    counts = Counter(label for _, _, label in chosen)
    print(f"Run {run_id}: {len(chosen)} photos at {args.rate}/s "
          f"(~{len(chosen) / args.rate / 60:.0f} min)")
    print("  " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))

    src = boto3.client("s3", region_name=SOURCE_REGION, config=Config(signature_version=UNSIGNED))
    dst = session.client("s3")
    manifest = {"run_id": run_id, "from_run": args.from_run, "started": datetime.now().isoformat(), "photos": []}
    interval = 1 / args.rate
    for n, (fname, species, label) in enumerate(chosen, 1):
        t0 = time.monotonic()
        body = src.get_object(Bucket=SOURCE_BUCKET, Key=SOURCE_PREFIX + fname)["Body"].read()
        key = f"replay/{run_id}/{fname}"
        dst.put_object(Bucket=photos_bucket, Key=key, Body=body, ContentType="image/jpeg")
        manifest["photos"].append({"key": key, "species": species, "label": label})
        if n % 100 == 0 or n == len(chosen):
            print(f"  uploaded {n}/{len(chosen)}", flush=True)
            (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
        time.sleep(max(0.0, interval - (time.monotonic() - t0)))

    manifest["finished"] = datetime.now().isoformat()
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"Done. Give the Lambda a minute, then run: python training/replay_dataset.py evaluate {run_id}")


def fetch_results(logs, run_id, start_ms):
    results = {}
    pattern = f'{{ $.Source = "replay" && $.Key = "replay/{run_id}/*" }}'
    kwargs = {"logGroupName": LOG_GROUP, "filterPattern": pattern, "startTime": start_ms}
    while True:
        page = logs.filter_log_events(**kwargs)
        for e in page["events"]:
            rec = json.loads(e["message"])
            results[rec["Key"]] = rec
        if "nextToken" not in page:
            return results
        kwargs["nextToken"] = page["nextToken"]


def pct(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, round(p / 100 * (len(values) - 1)))]


def cmd_evaluate(args, photos_bucket, session):
    run_dir = RUNS_DIR / args.run_id
    manifest = json.loads((run_dir / "manifest.json").read_text())
    start_ms = int(datetime.fromisoformat(manifest["started"]).timestamp() * 1000) - 60_000
    results = fetch_results(session.client("logs"), args.run_id, start_ms)
    suffix, subset_note = "", ""
    if args.only:  # score just a subset of the photos, e.g. the clean evaluation list
        only = Path(args.only)
        keep = set(json.loads(only.read_text())["photos"])
        manifest["photos"] = [p for p in manifest["photos"] if p["key"].rsplit("/", 1)[1] in keep]
        suffix = f"-{only.stem}"
        subset_note = f" Subset: {len(manifest['photos'])} photos listed in {only.name}."

    per = defaultdict(Counter)
    confusion = defaultdict(Counter)
    for p in manifest["photos"]:
        rec = results.get(p["key"])
        label = p["label"]
        if rec is None:
            per[label]["not_processed"] += 1
            continue
        found = set(rec.get("Animals", {}))
        per[label]["n"] += 1
        if label.startswith("other:"):
            per[label]["alerted" if found else "silent"] += 1
        elif label in found:
            per[label]["correct"] += 1
        elif found:
            per[label]["wrong_only"] += 1
        else:
            per[label]["missed"] += 1
        for f in found or {"(nothing)"}:
            confusion[label][f] += 1

    targets = sorted(k for k in per if not k.startswith("other:"))
    others = sorted(k for k in per if k.startswith("other:"))
    tot = Counter()
    for k in targets:
        tot.update(per[k])
    processed = [results[p["key"]] for p in manifest["photos"] if p["key"] in results]
    lat = {m: [r[m] for r in processed if m in r]
           for m in ("EndToEndLatency", "InferenceLatency", "DownloadLatency")}

    lines = [f"# Replay evaluation: {args.run_id}", "",
             f"ENA24 camera-trap photos replayed through the live pipeline "
             f"({manifest['started'][:16]} to {manifest.get('finished', '?')[:16]}). "
             f"Scored {len(manifest['photos'])}, processed {len(processed)}.{subset_note}", "",
             "## Detection on the 9 trained classes (photo level)", "",
             "Correct = the true animal was among the detections (an alert naming the right animal). "
             "Wrong only = detections, but not the true animal. Missed = no detection, so no alert.", "",
             "| Class | Photos | Correct | Wrong only | Missed | Any alert |", "|---|---|---|---|---|---|"]

    def row(name, c):
        n = c["n"] or 1
        return (f"| {name} | {c['n']} | {c['correct'] / n:.1%} | {c['wrong_only'] / n:.1%} | "
                f"{c['missed'] / n:.1%} | {(c['correct'] + c['wrong_only']) / n:.1%} |")
    lines += [row(k, per[k]) for k in targets] + [row("**All 9 classes**", tot)]

    lines += ["", "## Wildlife the model was never trained on", "",
              "| Species | Photos | Still alerted | Labeled as |", "|---|---|---|---|"]
    for k in others:
        c = per[k]
        top = ", ".join(f"{a} {n}" for a, n in confusion[k].most_common(3))
        lines.append(f"| {k.split(':', 1)[1]} | {c['n']} | {c['alerted'] / (c['n'] or 1):.1%} | {top} |")

    lines += ["", "## What each class was detected as", "", "| True class | Top detections |", "|---|---|"]
    for k in targets:
        lines.append(f"| {k} | " + ", ".join(f"{a} {n}" for a, n in confusion[k].most_common(4)) + " |")

    lines += ["", "## Latency over the run (ms)", "", "| Metric | p50 | p95 | max | n |", "|---|---|---|---|---|"]
    for m, v in lat.items():
        if v:
            lines.append(f"| {m} | {statistics.median(v):.0f} | {pct(v, 95):.0f} | {max(v):.0f} | {len(v)} |")

    report = "\n".join(lines) + "\n"
    (run_dir / f"results{suffix}.md").write_text(report, encoding="utf-8")
    summary = {"run_id": args.run_id, "uploaded": len(manifest["photos"]), "processed": len(processed),
               "per_class": {k: dict(v) for k, v in per.items()},
               "confusion": {k: dict(v) for k, v in confusion.items()},
               "latency_ms": {m: {"p50": statistics.median(v), "p95": pct(v, 95), "max": max(v), "n": len(v)}
                              for m, v in lat.items() if v}}
    (run_dir / f"results{suffix}.json").write_text(json.dumps(summary, indent=2))
    print(report)
    if len(processed) < len(manifest["photos"]):
        print(f"Note: {len(manifest['photos']) - len(processed)} photos not found in the logs yet; "
              "re-run in a minute.", file=sys.stderr)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stack", default="animal-detection")
    p.add_argument("--region", default=None)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("replay", help="Stream ENA24 photos into the photos bucket")
    r.add_argument("--labels", default=str(RUNS_DIR / "ena24.json"))
    r.add_argument("--per-class", type=int, default=150, help="Photos per trained class")
    r.add_argument("--other-per-class", type=int, default=40, help="Photos per untrained species")
    r.add_argument("--rate", type=float, default=1.0, help="Uploads per second")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--run-id")
    r.add_argument("--from-run", help="Replay exactly the photos of an earlier run")
    e = sub.add_parser("evaluate", help="Score a finished replay from the Lambda's logs")
    e.add_argument("run_id")
    e.add_argument("--only", help="JSON file with a 'photos' list of file names to score")
    args = p.parse_args()

    session = boto3.Session(region_name=args.region)
    outputs = session.client("cloudformation").describe_stacks(StackName=args.stack)["Stacks"][0]["Outputs"]
    photos_bucket = {o["OutputKey"]: o["OutputValue"] for o in outputs}["PhotosBucketName"]
    {"replay": cmd_replay, "evaluate": cmd_evaluate}[args.command](args, photos_bucket, session)


if __name__ == "__main__":
    main()
