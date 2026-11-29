#!/usr/bin/env bash
set -euo pipefail

paper_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$paper_dir/../_common/cluster_env.sh"
run_name="${1:?Usage: bash train.sh RUN_NAME [--resume | --stop-after N]}"
shift
validate_run_name "$run_name"
train_options=()
while (( $# )); do
  case "$1" in
    --resume) train_options+=("$1"); shift ;;
    --stop-after)
      [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || { echo "--stop-after requires a positive update count" >&2; exit 2; }
      train_options+=("$1" "$2")
      shift 2
      ;;
    *) echo "Unknown training argument: $1" >&2; exit 2 ;;
  esac
done

setup_job_environment
export PYTHONPATH="$paper_dir:$PYTHONPATH"
exec "$python_bin" -m memorymaze_lewm train \
  --config "$paper_dir/configs/baseline500.json" \
  --splits "$common_dir/data/splits.json" \
  --pretrained "$common_dir/data/pretrained/cube" \
  --model-factory model.slot_jepa:build_model \
  --run "$paper_dir/runs/$run_name/training" "${train_options[@]}"
