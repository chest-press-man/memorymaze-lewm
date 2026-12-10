#!/bin/bash
# Submit through jobsubmit; never execute this workload on the login node.
set -euo pipefail
mode=${1:?smoke or full}
baseline_root=${2:?baseline project root}
out_root=${3:?fresh experiment output root}
case "$mode" in smoke|full) ;; *) exit 2 ;; esac
cd "$(dirname "$0")/.."
if [ -e "$out_root" ]; then
  echo 'Use a fresh output root; existing logs and results are preserved.' >&2
  exit 2
fi
mkdir -p "$out_root"
bash scripts/cluster_run.sh scripts/cluster_gpu_check.py
if [ "$mode" = smoke ]; then
  bash scripts/cluster_run.sh -m pytest tests/test_spatial_dense.py -q
else
  bash scripts/cluster_run.sh -m scripts.spatial_preflight --baseline-root "$baseline_root" --out "$out_root/preflight"
fi
for arm in control a b c; do
  extra=()
  if [ "$mode" = smoke ]; then extra=(--smoke); fi
  bash scripts/cluster_run.sh -m scripts.spatial_run --arm "$arm" \
    --baseline-root "$baseline_root" --out "$out_root/$arm" "${extra[@]}" \
    2>&1 | tee "$out_root/$arm.log"
done

if [ "$mode" = full ]; then
  bash scripts/cluster_run.sh -m scripts.spatial_compare --root "$out_root"
fi
