#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
paper_dir="$(cd "$script_dir/.." && pwd -P)"
source "$paper_dir/../_common/cluster_env.sh"
usage="Usage: bash run_pipeline.sh RUN_NAME [--prepare | --prepare-job JOB_ID]"
run_name="${1:?$usage}"
shift
validate_run_name "$run_name"
case "${1:-ready}:$#" in
  ready:0|--prepare:1) ;;
  --prepare-job:2) [[ "$2" =~ ^[0-9]+$ ]] || { echo "$usage" >&2; exit 2; } ;;
  *) echo "$usage" >&2; exit 2 ;;
esac

run_dir="$paper_dir/runs/$run_name"
mkdir -p "$run_dir"
exec 9>"$run_dir/.pipeline.lock"
flock -n 9 || { echo "A pipeline is already active for $run_name" >&2; exit 1; }
if [[ -s "$run_dir/jobs.tsv" || -e "$run_dir/control" || -e "$run_dir/dynamic_cls" || -e "$run_dir/evaluation" ]]; then
  echo "This run already has activity. Read jobs.tsv and continue with the individual Job scripts." >&2
  exit 1
fi

submit_stage() {
  local output
  if ! output="$(bash "$@" 2>&1)"; then
    printf '%s\n' "$output" >&2
    return 1
  fi
  printf '%s\n' "$output" >&2
  awk '/^Job [0-9]+ recorded in / { id = $2 } END { if (!id) exit 1; print id }' <<< "$output"
}

wait_for_success() {
  local label="$1" id="$2" row state code previous=""
  while true; do
    row="$(sacct -n -P -X -j "$id" -o JobIDRaw,State%40,ExitCode)"
    IFS='|' read -r state code < <(
      awk -F'|' -v id="$id" '$1 == id {
        for (i=2; i<=3; i++) { sub(/^ +/, "", $i); sub(/ +$/, "", $i) }
        status=$2; code=$3
      } END { print status "|" code }' <<< "$row"
    )
    state="${state%% *}"
    if [[ "${state:-ACCOUNTING_PENDING}" != "$previous" ]]; then
      previous="${state:-ACCOUNTING_PENDING}"
      printf '%s Job %s %s\n' "$label" "$id" "$previous"
    fi
    case "$state" in
      COMPLETED) [[ "$code" == "0:0" ]] && return 0 ;;
      ""|PENDING|RUNNING|CONFIGURING|COMPLETING|SUSPENDED|STOPPED|REQUEUED|REQUEUE_FED|REQUEUE_HOLD|RESIZING|SIGNALING|STAGE_OUT)
        sleep 30
        continue
        ;;
    esac
    printf '%s Job %s stopped (%s, exit %s). See %s/jobs/%s/.\n' "$label" "$id" "$state" "$code" "$HOME" "$id" >&2
    return 1
  done
}

case "${1:-ready}" in
  --prepare) prepare_id="$(submit_stage "$common_dir/prepare_job.sh")" ;;
  --prepare-job) prepare_id="$2" ;;
esac
if [[ -n "${prepare_id:-}" ]]; then
  printf 'prepare\t%s\t%s\t%s\n' "$prepare_id" "$HOME/jobs/$prepare_id" "$(date -u +%FT%TZ)" >> "$run_dir/preparation.tsv"
  wait_for_success prepare "$prepare_id"
fi
require_file "$common_dir/data/segments_reviewed.json"
for variant in control dynamic_cls; do
  id="$(submit_stage "$script_dir/train_job.sh" "$run_name" "$variant")"
  wait_for_success "$variant" "$id"
done
for protocol in team single_image; do
  id="$(submit_stage "$paper_dir/eval_script/eval_job.sh" "$run_name" "$protocol")"
  wait_for_success "$protocol" "$id"
  result="$run_dir/evaluation/$protocol/comparison.csv"
  require_file "$result"
  printf 'Comparison saved to %s\n' "$result"
done
