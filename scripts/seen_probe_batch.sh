#!/bin/bash
# Submit through jobsubmit only; never run on the login node.
# stage=pilot: tests + latent extraction + probe fit/validation for control and b.
# stage=test : frozen-probe evaluation on the common test segments + comparison.
set -euo pipefail
stage=${1:?pilot or test}
splits=${2:?baseline data/splits.json}
weights_root=${3:?runs/full_v1 holding control/ and b/}
manifest=${4:?seen manifest}
out_root=${5:?output root}
device=${6:-cuda}
cd "$(dirname "$0")/.."
run() { bash scripts/cluster_run.sh -m memorymaze_lewm.seen_probe "$@"; }
if [ "$stage" = pilot ]; then
  if [ -e "$out_root" ]; then echo 'Use a fresh output root' >&2; exit 2; fi
  mkdir -p "$out_root"
  bash scripts/cluster_run.sh -m pytest tests -q -p no:cacheprovider 2>&1 | tee "$out_root/tests.log"
  for arm in control b; do
    run extract --checkpoint "$weights_root/$arm/inference.pt" --manifest "$manifest" --splits "$splits" --out "$out_root/$arm/latents" --device "$device"
    run train --latents "$out_root/$arm/latents" --out "$out_root/$arm/probe"
  done
  run compare --runs control="$out_root/control/probe" b="$out_root/b/probe" --split probe_val --out "$out_root/compare_val"
elif [ "$stage" = test ]; then
  for arm in control b; do
    run evaluate --latents "$out_root/$arm/latents" --probe "$out_root/$arm/probe/probe.pt" --split test --out "$out_root/$arm/eval_test"
  done
  run compare --runs control="$out_root/control/eval_test" b="$out_root/b/eval_test" --split test --out "$out_root/compare_test"
  for arm in control b; do
    bash scripts/cluster_run.sh -m scripts.seen_probe_h0_diag "$out_root/$arm/latents" "$out_root/$arm/h0_diag"
  done
else
  exit 2
fi
