#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/../../_common/cluster_env.sh"
source "$common_dir/submit.sh"
run_name="${1:?Usage: bash train_job.sh RUN_NAME [--resume | --stop-after N]}"
validate_run_name "$run_name"
require_file "$common_dir/data/splits.json"
require_file "$common_dir/data/pretrained/cube/config.json"
require_file "$common_dir/data/pretrained/cube/weights.pt"
submit_and_record_job "$script_dir/../runs/$run_name/jobs.tsv" train \
  -p 4000ada -c 3 -m 20G -G 1 -t 0-04:00:00 \
  conda run --no-capture-output -p "$conda_prefix" bash "$script_dir/train.sh" "$@"
