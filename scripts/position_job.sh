#!/usr/bin/env bash
# Intended to execute INSIDE a GPU allocation created with jobsubmit.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "$#" -lt 1 ]; then
  echo 'Usage: bash scripts/position_job.sh [--mode check|smoke|full --checkpoint PATH --splits PATH --segments PATH --out NEW_PATH]'
  exit 2
fi
# This environment was retained by the user; no new environment or installation implied.
if [ -z "${LEWM_CONDA_ENV:-}" ]; then
  echo "Set LEWM_CONDA_ENV to an installed compatible Conda environment name." >&2
  exit 2
fi
exec conda run --no-capture-output -n "$LEWM_CONDA_ENV" python -m scripts.position_run "$@"
