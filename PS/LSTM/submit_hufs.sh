#!/usr/bin/env bash
set -euo pipefail

study_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
common_dir="$(cd "${LEWM_COMMON_DIR:-$study_dir/../_common}" && pwd -P)"
source "$study_dir/submit_job.sh"

if (( $# < 2 || $# > 3 )); then
  echo 'Usage: bash submit_hufs.sh RUN_NAME {0|1|2|3a|3b|3c|3d|3all|position [EVAL_NAME]|reeval [SOURCE_RUN]}' >&2
  exit 2
fi
run_name="$1"
stage="$2"
[[ "$run_name" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || exit 2
case "$stage" in 0|1|2|3a|3b|3c|3d|3all|position|reeval) ;; *) exit 2 ;; esac
if [[ "$stage" != reeval && "$stage" != position ]] && (( $# != 2 )); then exit 2; fi

run_dir="$study_dir/runs/$run_name"
config="$run_dir/config.env"
if [[ ! -f "$config" ]]; then
  [[ "$stage" == 0 || "$stage" == reeval ]] || { echo 'Submit stage 0 first.' >&2; exit 2; }
  repo="${LEWM_REPO:-$common_dir/memorymaze-lewm-seen}"
  splits="${LEWM_SPLITS:-$common_dir/data/splits.json}"
  manifest="${LEWM_MANIFEST:-$common_dir/artifacts/vjepa21_seen_v2/seen_manifest_auto.json}"
  checkpoint="${LEWM_BASELINE_CKPT:-$common_dir/artifacts/vjepa21_seen_v2/inference.pt}"
  python="${LEWM_PYTHON:-$common_dir/.conda/bin/python}"
  source_run=''
  if [[ "$stage" == reeval ]]; then
    source_name="${3:?Specify the completed training run name.}"
    [[ "$source_name" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ && "$source_name" != "$run_name" ]] || exit 2
    source_run="$study_dir/runs/$source_name"
    source "$source_run/config.env"
    sha256sum --check "$source_run/inputs.sha256"
    repo="$LEWM_REPO" splits="$LEWM_SPLITS" checkpoint="$LEWM_BASELINE_CKPT" python="$LEWM_PYTHON"
    manifest="$common_dir/artifacts/vjepa21_seen_v2/seen_manifest.json"
    [[ -s "$source_run/results/arms.json" ]] || { echo 'Source run has no completed evaluations.' >&2; exit 2; }
  fi
  [[ -x "$python" && -s "$repo/memorymaze_lewm/seen_probe.py" && -s "$splits" ]] || {
    printf 'Check Python (%s), team seen_probe.py (%s), and splits (%s).\n' "$python" "$repo" "$splits" >&2
    exit 2
  }
  for file in "$checkpoint" "$manifest"; do
    [[ -s "$file" ]] || { echo "Missing input: $file" >&2; exit 2; }
  done
  hash="$(sha256sum < "$checkpoint")"
  case "${hash%% *}" in
    f74efbefa5c142ee21d0e3eda2885cdb2c7141bf0b4e2e8236299c9d2110878b|b888d3213e8b4bb4e093ed5455baf24989f1d34c076d316d89c64ffc028f3f00) ;;
    *) echo "Unexpected B seed 42 SHA256: $checkpoint ($hash)" >&2; exit 2 ;;
  esac
  if [[ "$stage" == reeval ]]; then
    hash="$(sha256sum < "$manifest")"
    [[ "$hash" == 6d601e31e6e7c034* ]] || { echo "Expected team v2 manifest: $manifest ($hash)" >&2; exit 2; }
  fi
  mkdir -p "$run_dir"
  cp "${LEWM_CONFIG:-$study_dir/lewm_memory_exp/configs/cluster.json}" "$run_dir/cluster.json"
  {
    printf 'LEWM_REPO=%q\nLEWM_SPLITS=%q\nLEWM_MANIFEST=%q\n' "$repo" "$splits" "$manifest"
    printf 'LEWM_BASELINE_CKPT=%q\nLEWM_PYTHON=%q\nLEWM_OUT=%q\n' "$checkpoint" "$python" "$run_dir"
    printf 'LEWM_CONFIG=%q\nLEWM_DEVICE=cuda\n' "$run_dir/cluster.json"
    printf 'LEWM_EVAL_SOURCE=%q\n' "$source_run"
  } > "$config.tmp"
  sha256sum "$checkpoint" "$manifest" "$splits" "$run_dir/cluster.json" > "$run_dir/inputs.sha256"
  if [[ -n "$source_run" ]]; then
    cp "$source_run/results/arms.json" "$run_dir/source-arms.json"
    sha256sum "$run_dir/source-arms.json" >> "$run_dir/inputs.sha256"
    if [[ -d "$source_run/models" ]]; then
      find "$source_run/models" -maxdepth 1 -type f -name '*.pt' -exec sha256sum {} + > "$run_dir/source-models.sha256"
    fi
    if [[ -s "$source_run/team-revision.txt" ]]; then
      cp "$source_run/team-revision.txt" "$run_dir/team-revision.txt"
    fi
  elif [[ -e "$repo/.git" ]]; then
    git -C "$repo" rev-parse HEAD > "$run_dir/team-revision.txt"
  fi
  mv "$config.tmp" "$config"
fi

if (source "$config"; [[ -n "${LEWM_EVAL_SOURCE:-}" ]]); then
  [[ "$stage" == reeval ]] || { echo 'This is an evaluation-only run.' >&2; exit 2; }
  if (( $# == 3 )); then
    (source "$config"; [[ "$LEWM_EVAL_SOURCE" == "$study_dir/runs/$3" ]]) || {
      echo 'This evaluation run is already linked to another source run.' >&2
      exit 2
    }
  fi
else
  [[ "$stage" != reeval ]] || { echo 'Use a new run name for re-evaluation.' >&2; exit 2; }
fi

walltime=0-04:00:00
worker_args=()
job_label="$stage"
if [[ "$stage" == 3all ]]; then
  [[ -s "$run_dir/markers/stage2.done" ]] || { echo 'Complete stage 2 before submitting 3all.' >&2; exit 2; }
  walltime=0-12:00:00
fi
if [[ "$stage" == position ]]; then
  name="${3:-001_ridge}"
  [[ "$name" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || { echo 'Invalid evaluation name.' >&2; exit 2; }
  segments="${LEWM_POSITION_SEGMENTS:-$common_dir/data/segments_reviewed.json}"
  [[ -s "$run_dir/models/s2_lstm_inj_ms_rev.pt" && -s "$segments" ]] || {
    echo "Expected the stage-2 checkpoint and reviewed position segments ($segments)." >&2; exit 2;
  }
  [[ ! -e "$run_dir/position/$name" ]] || { echo 'Use a fresh position evaluation name.' >&2; exit 2; }
  worker_args=("$segments" "$name")
  job_label="position/$name"
fi

submit_and_record_job "$run_dir/jobs.tsv" "$job_label" \
  -p 4000ada -c 3 -m 20G -G 1 -t "${LEWM_WALLTIME:-$walltime}" \
  bash "$study_dir/worker_hufs.sh" "$config" "$stage" "${worker_args[@]}"
