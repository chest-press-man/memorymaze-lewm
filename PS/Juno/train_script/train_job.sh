#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "$script_dir/../../_common/cluster_env.sh"
source "$common_dir/submit.sh"
usage="Usage: bash train_job.sh RUN_NAME {control|dynamic_cls} [--resume] [--stop-after N]"
run_name="${1:?$usage}"
variant="${2:?$usage}"
validate_run_name "$run_name"
case "$variant" in
  control|dynamic_cls) ;;
  *) echo "$usage" >&2; exit 2 ;;
esac
require_file "$common_dir/data/splits.json"
require_file "$common_dir/artifacts/baseline500_v2/inference.pt"
submit_and_record_job "$script_dir/../runs/$run_name/jobs.tsv" "train/$variant" \
  -p 4000ada -c 3 -m 20G -G 1 -t 0-04:00:00 \
  conda run --no-capture-output -p "$conda_prefix" bash "$script_dir/train.sh" "$@"
