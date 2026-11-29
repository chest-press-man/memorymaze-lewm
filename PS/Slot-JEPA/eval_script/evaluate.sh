#!/usr/bin/env bash
set -euo pipefail

paper_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$paper_dir/../_common/cluster_env.sh"
run_name="${1:?Usage: bash evaluate.sh RUN_NAME [EVALUATION_SUFFIX]}"
(( $# <= 2 )) || { echo "Usage: bash evaluate.sh RUN_NAME [EVALUATION_SUFFIX]" >&2; exit 2; }
evaluation_name="evaluation${2:+_$2}"
validate_run_name "$run_name"
validate_run_name "$evaluation_name"
run_dir="$paper_dir/runs/$run_name"

setup_job_environment
export PYTHONPATH="$paper_dir:$PYTHONPATH"
exec "$python_bin" "$paper_dir/eval_script/compare.py" \
  --checkpoint "$run_dir/training/checkpoints/best.pt" \
  --baseline "$common_dir/artifacts/baseline500_v2/inference.pt" \
  --segments "$common_dir/data/segments_reviewed.json" \
  --out "$run_dir/$evaluation_name"
