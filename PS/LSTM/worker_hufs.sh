#!/usr/bin/env bash
set -euo pipefail

study_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
config="${1:?Missing config.env}"
stage="${2:?Missing stage}"
set -a
source "$config"
set +a

export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
export PYTHONPATH="$study_dir/lewm_memory_exp${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="$LEWM_OUT/matplotlib"
mkdir -p "$MPLCONFIGDIR"
cd "$LEWM_OUT"
exec 9>"$LEWM_OUT/job.lock"
flock -n 9 || { echo 'An experiment job already holds the run lock.' >&2; exit 2; }

sha256sum --check "$LEWM_OUT/inputs.sha256"
if [[ -s "$LEWM_OUT/team-revision.txt" ]]; then
  if command -v git >/dev/null 2>&1; then
    head="$(git -C "$LEWM_REPO" rev-parse HEAD)"
  else
    head="$(cat "$LEWM_REPO/.git/HEAD")"
  fi
  [[ "$head" == "$(cat "$LEWM_OUT/team-revision.txt")" ]] || {
    echo 'The team source revision changed. Use a new run.' >&2
    exit 2
  }
fi

if [[ "$stage" == 0 ]]; then
  nvidia-smi
fi

if [[ "$stage" == reeval ]]; then
  if [[ -s "$LEWM_OUT/source-models.sha256" ]]; then
    sha256sum --check "$LEWM_OUT/source-models.sha256"
  fi
  exec "$LEWM_PYTHON" -u -m lewm_memory.reevaluate
fi

if [[ "$stage" == position ]]; then
  exec "$LEWM_PYTHON" -u -m lewm_memory.position_eval \
    --repo "$LEWM_REPO" --baseline "$LEWM_BASELINE_CKPT" \
    --checkpoint "$LEWM_OUT/models/s2_lstm_inj_ms_rev.pt" --splits "$LEWM_SPLITS" \
    --segments "$3" --out "$LEWM_OUT/position/$4" --device "$LEWM_DEVICE"
fi

case "$stage" in
  1) test -s markers/stage0.done ;;
  2|3a|3b|3c|3d|3all)
    test -s markers/stage1.done
    if [[ "$stage" != 2 ]]; then test -s markers/stage2.done; fi
    "$LEWM_PYTHON" -c '
import json
from pathlib import Path
gate = json.loads(Path("results/gates.json").read_text())["gate1"]
if not gate["pass"]:
    gain = gate["gain"]
    raise SystemExit(f"Gate 1 stopped progression (validation AUROC gain {gain:.4f}).")
'
    ;;
esac

check_stage3b() {
  "$LEWM_PYTHON" -c '
import json
from pathlib import Path
result = json.loads(Path("results/gates.json").read_text())["stage3b"]
if not result["completed"]:
    raise SystemExit(result["reason"])
'
}

run_stage() {
  "$LEWM_PYTHON" -u -m lewm_memory.pipeline --stage "$1"
  if [[ "$1" == 3b ]]; then check_stage3b; fi
}

# The scheduler owns GPU visibility, stdout/stderr and job termination.
if [[ "$stage" == 3all ]]; then
  for part in 3a 3b 3c 3d; do
    if [[ -s "markers/stage$part.done" ]]; then
      if [[ "$part" != 3b ]] || check_stage3b; then
        echo "Skipping completed stage $part"
        continue
      fi
    fi
    run_stage "$part"
  done
else
  run_stage "$stage"
fi
