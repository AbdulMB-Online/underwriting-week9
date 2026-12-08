#!/usr/bin/env bash
# Week 9 lab: build and push the risk agent image, then start the one-off task.
#
#   infra/run-task.sh push   Power User role. Needs the foundation stack.
#   infra/run-task.sh run    Admin role (starting a task hands the two roles to ECS, which
#                            needs iam:PassRole). Needs the endpoints stack and the input file.
#
# Names are read from the foundation stack's outputs, so nothing is typed twice. Keep the
# terminal output of both commands: it is the build, push and deploy evidence.
#
# Settings (environment variables):
#   AWS_REGION        your home region. Falls back to the AWS CLI's configured region.
#   FOUNDATION_STACK  default cohort2-team-abdul-underwriting-foundation
#   ENDPOINTS_STACK   default cohort2-team-abdul-underwriting-endpoints
set -euo pipefail

FOUNDATION_STACK=${FOUNDATION_STACK:-cohort2-team-abdul-underwriting-foundation}
ENDPOINTS_STACK=${ENDPOINTS_STACK:-cohort2-team-abdul-underwriting-endpoints}
REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
INPUT_FILE=data/risk_inputs/APP-SEVERE-MULTI-HAZARD.json

die() {
  echo "error: $*" >&2
  exit 1
}

case "${1:-}" in
  push | run) ;;
  *)
    echo "usage: $0 push|run" >&2
    exit 2
    ;;
esac

command -v aws >/dev/null || die "the AWS CLI is not installed"
REGION=${AWS_REGION:-${AWS_DEFAULT_REGION:-$(aws configure get region 2>/dev/null || true)}}
[ -n "$REGION" ] || die "set AWS_REGION to your home region"

# One output of the foundation stack, by key.
output() {
  local value
  value=$(aws cloudformation describe-stacks --region "$REGION" --stack-name "$FOUNDATION_STACK" \
    --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue | [0]" --output text)
  [ -n "$value" ] && [ "$value" != "None" ] || die "stack $FOUNDATION_STACK has no output $1"
  echo "$value"
}

push() {
  command -v docker >/dev/null || die "docker is not installed"
  local image_uri registry
  image_uri=$(output ImageUri)
  registry=${image_uri%%/*}

  echo "== Log in to $registry"
  aws ecr get-login-password --region "$REGION" |
    docker login --username AWS --password-stdin "$registry"

  # linux/amd64 because Fargate runs x86_64 here: an ARM image fails with "exec format error".
  # --provenance=false keeps the push to one plain image manifest.
  echo "== Build the runtime stage for linux/amd64 as $image_uri"
  docker build --platform linux/amd64 --target runtime --provenance=false \
    -t "$image_uri" "$REPO_ROOT"

  echo "== Push $image_uri"
  docker push "$image_uri"
  echo "== Pushed. Next: create the endpoints stack, then infra/run-task.sh run"
}

run() {
  local cluster family subnet group log_group input_uri results_uri
  cluster=$(output ClusterName)
  family=$(output TaskDefinitionFamily)
  subnet=$(output PrivateSubnetId)
  group=$(output TaskSecurityGroupId)
  log_group=$(output LogGroupName)
  input_uri=$(output InputUri)
  results_uri=$(output ResultsUri)

  # Without the endpoints the task waits several minutes and then fails to pull the image.
  local endpoints_status
  endpoints_status=$(aws cloudformation describe-stacks --region "$REGION" \
    --stack-name "$ENDPOINTS_STACK" --query 'Stacks[0].StackStatus' --output text 2>/dev/null ||
    true)
  [ "$endpoints_status" = "CREATE_COMPLETE" ] ||
    die "stack $ENDPOINTS_STACK is ${endpoints_status:-missing}, not CREATE_COMPLETE (it is created from infra/endpoints.yaml)"

  # The task role cannot list the bucket, so a missing input would look like AccessDenied.
  aws s3 ls --region "$REGION" "$input_uri" >/dev/null ||
    die "input not found. Upload it: aws s3 cp $INPUT_FILE $input_uri"

  echo "== Start one task of $family on $cluster (Fargate, private subnet, no public IP)"
  local started task_arn failure
  started=$(aws ecs run-task --region "$REGION" \
    --cluster "$cluster" \
    --task-definition "$family" \
    --launch-type FARGATE \
    --count 1 \
    --network-configuration "awsvpcConfiguration={subnets=[$subnet],securityGroups=[$group],assignPublicIp=DISABLED}" \
    --propagate-tags TASK_DEFINITION \
    --query '[tasks[0].taskArn, failures[0].reason]' --output text)
  IFS=$'\t' read -r task_arn failure <<<"$started"
  [ "$task_arn" != "None" ] || die "the task did not start: $failure"
  echo "task: $task_arn"

  echo "== Wait for the task to stop (image pull, one model call, result upload)"
  aws ecs wait tasks-stopped --region "$REGION" --cluster "$cluster" --tasks "$task_arn"

  local stopped stop_code stopped_reason exit_code container_reason
  stopped=$(aws ecs describe-tasks --region "$REGION" --cluster "$cluster" --tasks "$task_arn" \
    --query 'tasks[0].[stopCode, stoppedReason, containers[0].exitCode, containers[0].reason]' \
    --output text)
  IFS=$'\t' read -r stop_code stopped_reason exit_code container_reason <<<"$stopped"
  echo "stop code:      $stop_code"
  echo "stopped reason: $stopped_reason"
  echo "exit code:      $exit_code"
  [ "$container_reason" = "None" ] || echo "container:      $container_reason"

  echo "== Container log ($log_group)"
  aws logs get-log-events --region "$REGION" --log-group-name "$log_group" \
    --log-stream-name "risk/risk-agent/${task_arn##*/}" --start-from-head \
    --query 'events[].message' --output text ||
    echo "(no log stream: the container never started)"

  echo "== Result files ($results_uri)"
  aws s3 ls --region "$REGION" "$results_uri" || true

  echo "== Take your screenshots, then delete stack $ENDPOINTS_STACK: it bills until DELETE_COMPLETE"
  [ "$exit_code" = "0" ] || die "the task did not exit 0"
}

"$1"
