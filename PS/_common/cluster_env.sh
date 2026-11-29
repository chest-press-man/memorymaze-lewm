# Sourced by workers and submission scripts.
common_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
project_dir="$(cd "$common_dir/../.." && pwd -P)"
conda_prefix="$common_dir/.conda"
baseline_dir="$common_dir/memorymaze-lewm"
python_bin="$conda_prefix/bin/python"

[[ -x "$python_bin" && -f "$baseline_dir/memorymaze_lewm/__main__.py" ]] || {
  echo "Prepare the Conda environment and the baseline checkout as described in PS/README.md." >&2
  exit 1
}

cd "$project_dir"

setup_job_environment() {
  export PYTHONPATH="$baseline_dir${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
  export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
  export XDG_CACHE_HOME="$common_dir/.cache"
  export HF_HOME="$XDG_CACHE_HOME/huggingface"
  export TORCH_HOME="$XDG_CACHE_HOME/torch"
  export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
  export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
  export TMPDIR="$common_dir/tmp"
  mkdir -p "$HF_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR" "$TMPDIR"
}

validate_run_name() {
  [[ "$1" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || { echo "Invalid run or evaluation name: $1" >&2; exit 2; }
}

require_file() {
  [[ -s "$1" ]] || { echo "Missing input: $1" >&2; exit 1; }
}
