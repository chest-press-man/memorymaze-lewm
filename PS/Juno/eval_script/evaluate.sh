#!/usr/bin/env bash
set -euo pipefail

paper_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "$paper_dir/../_common/cluster_env.sh"
usage="Usage: bash evaluate.sh RUN_NAME {team|single_image} [EVALUATION_SUFFIX]"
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
setup_job_environment
export PYTHONPATH="$paper_dir:$PYTHONPATH"
run_dir="$paper_dir/runs/$run_name"
mkdir -p "$run_dir/evaluation"
exec 9>"$run_dir/evaluation/.$evaluation_name.lock"
flock -n 9 || { echo "Evaluation is already active for $run_name/$evaluation_name" >&2; exit 1; }
exec "$python_bin" "$paper_dir/eval_script/compare.py" \
  --run "$run_dir" --baseline "$common_dir/artifacts/baseline500_v2/inference.pt" \
  --segments "$common_dir/data/segments_reviewed.json" \
  --protocol "$protocol" --out "$run_dir/evaluation/$evaluation_name"
