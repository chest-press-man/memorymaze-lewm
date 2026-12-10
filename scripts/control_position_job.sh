#!/usr/bin/env bash
# Optional convenience wrapper, invoked INSIDE jobsubmit GPU job.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -z "${LEWM_CONDA_ENV:-}" ]; then
  echo 'Set LEWM_CONDA_ENV to an installed compatible Conda environment name.' >&2
  exit 2
fi
exec conda run --no-capture-output -n "$LEWM_CONDA_ENV" python -m scripts.control_position_run "$@"
