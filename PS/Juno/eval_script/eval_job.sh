#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "$script_dir/../../_common/cluster_env.sh"
source "$common_dir/submit.sh"
usage="Usage: bash eval_job.sh RUN_NAME {team|single_image} [EVALUATION_SUFFIX]"
run_name="${1:?$usage}"
protocol="${2:?$usage}"
(( $# <= 3 )) || { echo "$usage" >&2; exit 2; }
validate_run_name "$run_name"
case "$protocol" in
  team|single_image) ;;
  *) echo "$usage" >&2; exit 2 ;;
esac
evaluation_name="${protocol}${3:+_$3}"
validate_run_name "$evaluation_name"
run_dir="$script_dir/../runs/$run_name"
for variant in control dynamic_cls; do
  require_file "$run_dir/$variant/training/checkpoints/best.pt"
  require_file "$run_dir/$variant/training/training_summary.json"
done
require_file "$common_dir/data/segments_reviewed.json"
require_file "$common_dir/artifacts/baseline500_v2/inference.pt"
submit_and_record_job "$run_dir/jobs.tsv" "eval/$evaluation_name" \
  -p 4000ada -c 3 -m 20G -G 1 -t 0-01:00:00 \
  conda run --no-capture-output -p "$conda_prefix" bash "$script_dir/evaluate.sh" "$@"
