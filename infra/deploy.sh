#!/usr/bin/env bash
# Build the detector image, push it to ECR, and deploy the CloudFormation stack.
#
#   ALERT_EMAIL=you@example.com ./infra/deploy.sh      # first deploy
#   ./infra/deploy.sh                                  # later deploys reuse the stack's settings
#
# Optional env vars: AWS_REGION (default: your CLI region), PROJECT (default: animal-detection)
set -euo pipefail

cd "$(dirname "$0")/.."
PROJECT="${PROJECT:-animal-detection}"
REGION="${AWS_REGION:-$(aws configure get region)}"
STACK="$PROJECT"
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
REGISTRY="$ACCOUNT.dkr.ecr.$REGION.amazonaws.com"
TAG=$(date +%Y%m%d-%H%M%S)
IMAGE="$REGISTRY/$PROJECT:$TAG"
export AWS_REGION="$REGION"

echo "==> ECR repository"
if ! aws ecr describe-repositories --repository-names "$PROJECT" >/dev/null 2>&1; then
    aws ecr create-repository --repository-name "$PROJECT" \
        --image-scanning-configuration scanOnPush=true >/dev/null
fi
aws ecr put-lifecycle-policy --repository-name "$PROJECT" \
    --lifecycle-policy-text file://ecr-lifecycle-policy.json >/dev/null

echo "==> Build and push $IMAGE"
aws ecr get-login-password | docker login --username AWS --password-stdin "$REGISTRY"
# --provenance=false: Lambda rejects multi-manifest images
docker build --provenance=false -t "$IMAGE" .
docker push "$IMAGE"

echo "==> Deploy stack $STACK"
PARAMS=(ImageUri="$IMAGE")
if [[ -n "${ALERT_EMAIL:-}" ]]; then
    PARAMS+=(AlertEmail="$ALERT_EMAIL")
elif ! aws cloudformation describe-stacks --stack-name "$STACK" >/dev/null 2>&1; then
    echo "First deploy needs ALERT_EMAIL=you@example.com" >&2
    exit 1
fi
aws cloudformation deploy \
    --template-file infra/template.yaml \
    --stack-name "$STACK" \
    --capabilities CAPABILITY_IAM \
    --parameter-overrides "${PARAMS[@]}" \
    --no-fail-on-empty-changeset

aws cloudformation describe-stacks --stack-name "$STACK" \
    --query "Stacks[0].Outputs[].[OutputKey,OutputValue]" --output table
echo
echo "Check your inbox and confirm the SNS subscription so alerts can arrive."
