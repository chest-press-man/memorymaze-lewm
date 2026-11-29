#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/../../_common/cluster_env.sh"
source "$common_dir/submit.sh"
run_name="${1:?Usage: bash eval_job.sh RUN_NAME [EVALUATION_SUFFIX]}"
(( $# <= 2 )) || { echo "Usage: bash eval_job.sh RUN_NAME [EVALUATION_SUFFIX]" >&2; exit 2; }
validate_run_name "$run_name"
evaluation_name="evaluation${2:+_$2}"
validate_run_name "$evaluation_name"
run_dir="$script_dir/../runs/$run_name"
require_file "$run_dir/training/checkpoints/best.pt"
require_file "$common_dir/data/segments_reviewed.json"
require_file "$common_dir/artifacts/baseline500_v2/inference.pt"
submit_and_record_job "$run_dir/jobs.tsv" "eval/$evaluation_name" \
  -p 4000ada -c 3 -m 20G -G 1 -t 0-01:00:00 \
  conda run --no-capture-output -p "$conda_prefix" bash "$script_dir/evaluate.sh" "$@"
