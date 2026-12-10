#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
src=runs/rlewm_dense_memory_10k_v1
seen=runs/team_seen_v1
out=results/dense_memory_10k
# Verify required originals before writing anything.
required=("$src/provenance.json" "$src/splits.json" "$src/checkpoints/update_10000.pt" data/seen_manifest_auto.json "$seen/comparison/compare_test.json" "$seen/comparison/compare_test.png")
for model in lewm rlewm_motion dense_memory; do
  required+=("$seen/$model/latent/provenance.json" "$seen/$model/probe/probe_config.json" "$seen/$model/probe/metrics_probe_val.csv" "$seen/$model/probe/metrics_probe_val.json" "$seen/$model/eval/metrics_test.csv" "$seen/$model/eval/metrics_test.json")
done
for f in "${required[@]}"; do
  [[ -f "$f" ]] || { echo "Missing: $f" >&2; exit 1; }
done
mkdir -p "$out/training" "$out/seen_classification/comparison"
cp "$src/provenance.json" "$src/splits.json" "$out/training/"
for f in "$src"/*.csv "$src"/*.json; do
  if [[ -f "$f" ]]; then cp "$f" "$out/training/"; fi
done
cp data/seen_manifest_auto.json "$out/seen_classification/manifest_auto.json"
for model in lewm rlewm_motion dense_memory; do
  dest="$out/seen_classification/$model"
  mkdir -p "$dest/latent" "$dest/probe" "$dest/eval"
  cp "$seen/$model/latent/provenance.json" "$dest/latent/"
  for part in probe eval; do
    for f in "$seen/$model/$part/"*.json "$seen/$model/$part/"*.csv "$seen/$model/$part/"*.png; do
      if [[ -f "$f" ]]; then cp "$f" "$dest/$part/"; fi
    done
  done
done
cp "$seen/comparison/compare_test.json" "$seen/comparison/compare_test.png" "$out/seen_classification/comparison/"
sha256sum "$src/checkpoints/update_10000.pt" \
  runs/rlewm_belief_motion_10step/checkpoints/best.pt \
  artifacts/team_vjepa/dense_b/inference.pt \
  artifacts/baseline500_v2/inference.pt \
  data/seen_manifest_auto.json > "$out/artifact_sha256.txt"
git rev-parse HEAD > "$out/source_base_commit.txt"
# Dirty worktree is reported, not staged automatically.
git status --short > "$out/source_worktree_status.txt"
find "$out" -type f -printf '%s %p\n' | sort -nr | sed -n '1,30p'
printf '\nCollected results under %s\n' "$out"
