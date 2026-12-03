"""SageMaker training entry point: fine-tune YOLOv8 on the dataset in the 'train' channel.

SageMaker downloads the dataset from S3 to /opt/ml/input/data/train, runs this
script on a GPU instance, and uploads everything in /opt/ml/model to S3 as
model.tar.gz when it finishes. Checkpoints go to /opt/ml/checkpoints, which
SageMaker syncs to S3, so an interrupted spot job resumes where it left off.

Launched by training/launch_training.py; hyperparameters arrive as CLI args.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def ensure_headless_opencv():
    """ultralytics may install the GUI build of OpenCV, which needs libGL."""
    try:
        import cv2  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "opencv-python"], check=False)
        subprocess.run([sys.executable, "-m", "pip", "install", "--force-reinstall",
                        "--no-deps", "opencv-python-headless"], check=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="yolov8n.pt", help="Starting weights (pretrained)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--patience", type=int, default=20, help="Stop early after N epochs without improvement")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--data-dir", default=os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))
    p.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    p.add_argument("--checkpoint-dir", default="/opt/ml/checkpoints")
    return p.parse_args()


def localize_data_yaml(data_dir):
    """data.yaml was written on the laptop with a local 'path'; point it at the channel."""
    import yaml

    src = Path(data_dir) / "data.yaml"
    cfg = yaml.safe_load(src.read_text())
    cfg["path"] = str(Path(data_dir).resolve())
    if not (Path(data_dir) / "images" / "test").is_dir():
        cfg.pop("test", None)
    dst = Path("/tmp/data.yaml")
    dst.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return dst, cfg


def box_metrics(results):
    return {
        "precision": float(results.box.mp),
        "recall": float(results.box.mr),
        "mAP50": float(results.box.map50),
        "mAP50-95": float(results.box.map),
    }


def log_metrics(prefix, metrics):
    # SageMaker scrapes these lines (see metric definitions in launch_training.py).
    for name, value in metrics.items():
        print(f"METRIC {prefix}_{name}={value:.5f}", flush=True)


def main():
    args = parse_args()
    ensure_headless_opencv()
    from ultralytics import YOLO

    data_yaml, cfg = localize_data_yaml(args.data_dir)
    print(f"Classes: {cfg['names']}")

    project = Path(args.checkpoint_dir)
    last = project / "train" / "weights" / "last.pt"
    def on_epoch_end(trainer):  # per-epoch curves in the SageMaker console
        log_metrics("val", {k.split("/")[1].replace("(B)", ""): v
                            for k, v in trainer.metrics.items() if k.startswith("metrics/")})

    if last.exists():
        print(f"Resuming interrupted training from {last}")
        model = YOLO(str(last))
        model.add_callback("on_fit_epoch_end", on_epoch_end)
        model.train(resume=True)
    else:
        model = YOLO(args.model)
        model.add_callback("on_fit_epoch_end", on_epoch_end)
        model.train(
            data=str(data_yaml),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            patience=args.patience,
            workers=args.workers,
            project=str(project),
            name="train",
            exist_ok=True,
            plots=True,
        )

    run_dir = project / "train"
    best = run_dir / "weights" / "best.pt"
    out = Path(args.model_dir)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, out / "best.pt")

    # Final evaluation of the best weights.
    tuned = YOLO(str(best))
    summary = {"classes": list(cfg["names"].values()) if isinstance(cfg["names"], dict) else cfg["names"]}
    summary["val"] = box_metrics(tuned.val(data=str(data_yaml), split="val", plots=False))
    log_metrics("final_val", summary["val"])
    if "test" in cfg:
        summary["test"] = box_metrics(tuned.val(data=str(data_yaml), split="test", plots=False))
        log_metrics("test", summary["test"])
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))

    # Keep the training curves, confusion matrix, etc. alongside the weights.
    for f in run_dir.iterdir():
        if f.suffix in {".png", ".jpg", ".csv", ".yaml"}:
            shutil.copy(f, out / f.name)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
