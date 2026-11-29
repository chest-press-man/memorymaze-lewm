#!/usr/bin/env bash
set -euo pipefail

paper_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "$paper_dir/../_common/cluster_env.sh"
usage="Usage: bash train.sh RUN_NAME {control|dynamic_cls} [--resume] [--stop-after N]"
run_name="${1:?$usage}"
variant="${2:?$usage}"
shift 2
validate_run_name "$run_name"
case "$variant" in
  control|dynamic_cls) ;;
  *) echo "$usage" >&2; exit 2 ;;
esac
setup_job_environment
export PYTHONPATH="$paper_dir:$PYTHONPATH"
run_dir="$paper_dir/runs/$run_name/$variant"
mkdir -p "$run_dir"
exec 9>"$run_dir/.train.lock"
flock -n 9 || { echo "Training is already active for $run_name/$variant" >&2; exit 1; }
exec "$python_bin" "$paper_dir/train_script/train.py" \
  --config "$paper_dir/configs/baseline500.json" \
  --splits "$common_dir/data/splits.json" \
  --init-checkpoint "$common_dir/artifacts/baseline500_v2/inference.pt" \
  --run "$run_dir/training" --variant "$variant" "$@"
