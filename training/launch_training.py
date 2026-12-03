"""Fine-tune YOLOv8 on SageMaker and deploy the result to the detector Lambda.

Uses the CloudFormation stack from infra/ (artifacts bucket + SageMaker role).

  # 1. Upload training/dataset/ (from prepare_dataset.py) to S3
  python training/launch_training.py upload-data

  # 2. Train on a spot GPU, wait for it, then point the Lambda at the new model
  python training/launch_training.py train --wait --deploy

  # Deploy (or roll back to) the model from any finished job
  python training/launch_training.py deploy yolo-finetune-20261202-153000
"""

import argparse
import io
import json
import subprocess
import sys
import tarfile
import time
from datetime import datetime
from pathlib import Path

import boto3

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = REPO_ROOT / "training" / "sagemaker"
DATASET_DIR = REPO_ROOT / "training" / "dataset"
MODELS_DIR = REPO_ROOT / "training" / "models"
# AWS Deep Learning Container for PyTorch training (GPU). Resolved with the SageMaker SDK.
TRAINING_IMAGE = "763104351884.dkr.ecr.{region}.amazonaws.com/pytorch-training:2.3-gpu-py311"
METRICS = ["precision", "recall", "mAP50", "mAP50-95"]


def stack_outputs(cfn, stack):
    outputs = cfn.describe_stacks(StackName=stack)["Stacks"][0]["Outputs"]
    return {o["OutputKey"]: o["OutputValue"] for o in outputs}


def cmd_upload_data(args, ctx):
    if not (DATASET_DIR / "data.yaml").exists():
        sys.exit(f"No dataset at {DATASET_DIR}. Run training/prepare_dataset.py first.")
    dest = f"s3://{ctx['bucket']}/dataset/"
    print(f"Syncing {DATASET_DIR} -> {dest}")
    subprocess.run(["aws", "s3", "sync", str(DATASET_DIR), dest, "--delete", "--only-show-errors",
                    "--exclude", "_s3_cache/*", "--region", ctx["region"]], check=True)
    print("Done.")


def upload_source(s3, bucket, job_name):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for f in SOURCE_DIR.iterdir():
            if f.is_file() and f.suffix in {".py", ".txt"}:
                tar.add(f, arcname=f.name)
    key = f"code/{job_name}/sourcedir.tar.gz"
    s3.put_object(Bucket=bucket, Key=key, Body=buf.getvalue())
    return f"s3://{bucket}/{key}"


def cmd_train(args, ctx):
    sm, s3 = ctx["sm"], ctx["s3"]
    bucket = ctx["bucket"]
    job_name = f"yolo-finetune-{datetime.now():%Y%m%d-%H%M%S}"
    source_uri = upload_source(s3, bucket, job_name)

    hyperparameters = {
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "patience": args.patience,
        "model": args.base_model,
        # Read by the SageMaker training toolkit inside the PyTorch container:
        "sagemaker_program": "train.py",
        "sagemaker_submit_directory": source_uri,
        "sagemaker_region": ctx["region"],
    }
    metric_definitions = [
        {"Name": f"{prefix}:{m}", "Regex": f"METRIC {prefix}_{m}=([0-9.]+)"}
        for prefix in ("val", "final_val", "test") for m in METRICS
    ]
    stopping = {"MaxRuntimeInSeconds": args.max_hours * 3600}
    if args.spot:
        stopping["MaxWaitTimeInSeconds"] = args.max_hours * 2 * 3600  # time spent waiting for spot capacity

    sm.create_training_job(
        TrainingJobName=job_name,
        RoleArn=ctx["outputs"]["SageMakerTrainingRoleArn"],
        AlgorithmSpecification={
            "TrainingImage": TRAINING_IMAGE.format(region=ctx["region"]),
            "TrainingInputMode": "File",
            "MetricDefinitions": metric_definitions,
        },
        HyperParameters={k: json.dumps(v) for k, v in hyperparameters.items()},
        InputDataConfig=[{
            "ChannelName": "train",
            "DataSource": {"S3DataSource": {
                "S3DataType": "S3Prefix",
                "S3Uri": f"s3://{bucket}/dataset/",
                "S3DataDistributionType": "FullyReplicated",
            }},
        }],
        OutputDataConfig={"S3OutputPath": f"s3://{bucket}/training-output/"},
        ResourceConfig={"InstanceType": args.instance_type, "InstanceCount": 1, "VolumeSizeInGB": 30},
        StoppingCondition=stopping,
        EnableManagedSpotTraining=args.spot,
        CheckpointConfig={"S3Uri": f"s3://{bucket}/checkpoints/{job_name}/",
                          "LocalPath": "/opt/ml/checkpoints"},
        Tags=[{"Key": "project", "Value": ctx["stack"]}],
    )
    print(f"Started training job {job_name} ({args.instance_type}, {'spot' if args.spot else 'on-demand'})")
    print(f"Console: https://{ctx['region']}.console.aws.amazon.com/sagemaker/home"
          f"?region={ctx['region']}#/jobs/{job_name}")

    if args.wait or args.deploy:
        if wait_for_job(sm, job_name) and args.deploy:
            cmd_deploy(argparse.Namespace(job_name=job_name), ctx)


def wait_for_job(sm, job_name):
    last = None
    while True:
        job = sm.describe_training_job(TrainingJobName=job_name)
        status = (job["TrainingJobStatus"], job.get("SecondaryStatus"))
        if status != last:
            print(f"[{datetime.now():%H:%M:%S}] {status[0]} - {status[1]}")
            last = status
        if job["TrainingJobStatus"] in ("Completed", "Failed", "Stopped"):
            break
        time.sleep(60)

    if job["TrainingJobStatus"] != "Completed":
        print(f"Job ended: {job['TrainingJobStatus']}: {job.get('FailureReason', '')}", file=sys.stderr)
        print(f"Logs: CloudWatch log group /aws/sagemaker/TrainingJobs, stream prefix {job_name}")
        return False

    train_s, billed_s = job.get("TrainingTimeInSeconds", 0), job.get("BillableTimeInSeconds", 0)
    print(f"Training time: {train_s / 60:.1f} min, billed: {billed_s / 60:.1f} min", end="")
    if train_s and billed_s < train_s:
        print(f" (spot saved {1 - billed_s / train_s:.0%})")
    else:
        print()
    return True


def fetch_model(s3, sm, job_name, bucket):
    """Download model.tar.gz, keep best.pt + metrics locally, and publish best.pt to models/."""
    job = sm.describe_training_job(TrainingJobName=job_name)
    artifact = job["ModelArtifacts"]["S3ModelArtifacts"]
    src_bucket, _, src_key = artifact.removeprefix("s3://").partition("/")
    local_dir = MODELS_DIR / job_name
    local_dir.mkdir(parents=True, exist_ok=True)
    tar_path = local_dir / "model.tar.gz"
    s3.download_file(src_bucket, src_key, str(tar_path))
    with tarfile.open(tar_path) as tar:
        for member in tar.getmembers():  # flat files only; ignore anything path-like
            if member.isfile():
                with tar.extractfile(member) as src:
                    (local_dir / Path(member.name).name).write_bytes(src.read())
    tar_path.unlink()

    model_key = f"models/{job_name}/best.pt"
    s3.upload_file(str(local_dir / "best.pt"), bucket, model_key)
    metrics = json.loads((local_dir / "metrics.json").read_text())
    return f"s3://{bucket}/{model_key}", metrics, local_dir


def cmd_deploy(args, ctx):
    cfn = ctx["cfn"]
    model_uri, metrics, local_dir = fetch_model(ctx["s3"], ctx["sm"], args.job_name, ctx["bucket"])
    print(f"\nModel files and plots: {local_dir}")
    for split in ("val", "test"):
        if split in metrics:
            print(f"{split:>5}: " + "  ".join(f"{k}={v:.3f}" for k, v in metrics[split].items()))

    target_animals = ",".join(metrics["classes"])
    stack = cfn.describe_stacks(StackName=ctx["stack"])["Stacks"][0]
    overrides = {"ModelS3Uri": model_uri, "TargetAnimals": target_animals}
    params = [
        {"ParameterKey": p["ParameterKey"], "ParameterValue": overrides[p["ParameterKey"]]}
        if p["ParameterKey"] in overrides else {"ParameterKey": p["ParameterKey"], "UsePreviousValue": True}
        for p in stack["Parameters"]
    ]
    print(f"\nDeploying {model_uri} to the Lambda (TARGET_ANIMALS={target_animals})...")
    cfn.update_stack(StackName=ctx["stack"], UsePreviousTemplate=True, Parameters=params,
                     Capabilities=["CAPABILITY_IAM"])
    cfn.get_waiter("stack_update_complete").wait(StackName=ctx["stack"])
    print("Deployed. The next photo uploaded will use the fine-tuned model.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stack", default="animal-detection")
    p.add_argument("--region", default=None)
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("upload-data", help="Sync training/dataset/ to the artifacts bucket")

    t = sub.add_parser("train", help="Start a SageMaker fine-tuning job")
    t.add_argument("--epochs", type=int, default=100)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--imgsz", type=int, default=640)
    t.add_argument("--patience", type=int, default=20)
    t.add_argument("--base-model", default="yolov8n.pt")
    t.add_argument("--instance-type", default="ml.g6.xlarge", help="GPU instance (NVIDIA L4 by default)")
    t.add_argument("--on-demand", dest="spot", action="store_false", help="Disable spot (default: spot)")
    t.add_argument("--max-hours", type=int, default=3)
    t.add_argument("--wait", action="store_true", help="Wait for the job to finish")
    t.add_argument("--deploy", action="store_true", help="Deploy the model to the Lambda when done")

    d = sub.add_parser("deploy", help="Deploy a finished job's model to the Lambda")
    d.add_argument("job_name")

    args = p.parse_args()
    session = boto3.Session(region_name=args.region)
    cfn = session.client("cloudformation")
    outputs = stack_outputs(cfn, args.stack)
    ctx = {
        "region": session.region_name, "stack": args.stack, "outputs": outputs,
        "bucket": outputs["ArtifactsBucketName"], "cfn": cfn,
        "s3": session.client("s3"), "sm": session.client("sagemaker"),
    }
    {"upload-data": cmd_upload_data, "train": cmd_train, "deploy": cmd_deploy}[args.command](args, ctx)


if __name__ == "__main__":
    main()
