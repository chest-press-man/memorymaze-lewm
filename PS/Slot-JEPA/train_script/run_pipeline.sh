#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
paper_dir="$(cd "$script_dir/.." && pwd -P)"
source "$paper_dir/../_common/cluster_env.sh"

usage="Usage: bash run_pipeline.sh RUN_NAME [--prepare-job JOB_ID | --skip-prepare]"
run_name="${1:?$usage}"
shift
validate_run_name "$run_name"
prepare_mode="${1:-submit}"
case "$prepare_mode:$#" in
  submit:0|--skip-prepare:1) ;;
  --prepare-job:2)
    [[ "$2" =~ ^[0-9]+$ ]] || { echo "$usage" >&2; exit 2; }
    prepare_id="$2"
    ;;
  *) echo "$usage" >&2; exit 2 ;;
esac

run_dir="$paper_dir/runs/$run_name"
mkdir -p "$run_dir"
exec 9>"$run_dir/.pipeline.lock"
flock -n 9 || { echo "A pipeline is already active for $run_name" >&2; exit 1; }
if [[ -e "$run_dir/training" || -s "$run_dir/jobs.tsv" ]]; then
  echo "This run already has training or evaluation activity. Check jobs.tsv and continue with the individual Job scripts." >&2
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
  local label="$1" job_id="$2" rows state exit_code elapsed previous=""
  while true; do
    rows="$(sacct -n -P -X -j "$job_id" -o JobIDRaw,State%40,ExitCode,Elapsed)"
    IFS='|' read -r state exit_code elapsed < <(
      awk -F'|' -v id="$job_id" '$1 == id {
        for (i=2; i<=4; i++) { sub(/^ +/, "", $i); sub(/ +$/, "", $i) }
        row=$2 "|" $3 "|" $4
      } END { print row }' <<< "$rows"
    )
    state="${state%% *}"
    if [[ "${state:-ACCOUNTING_PENDING}" != "$previous" ]]; then
      previous="${state:-ACCOUNTING_PENDING}"
      printf '%s Job %s %s\n' "$label" "$job_id" "$previous"
    fi
    case "$state" in
      COMPLETED)
        if [[ "$exit_code" == "0:0" ]]; then
          printf '%s Job %s elapsed %s\n' "$label" "$job_id" "$elapsed"
          return 0
        fi
        ;;
      ""|PENDING|RUNNING|CONFIGURING|COMPLETING|SUSPENDED|STOPPED|REQUEUED|REQUEUE_FED|REQUEUE_HOLD|RESIZING|SIGNALING|STAGE_OUT)
        sleep 30
        continue
        ;;
    esac
    printf '%s Job %s stopped the pipeline (%s, exit %s). Logs are under %s/jobs/%s/\n' \
      "$label" "$job_id" "$state" "$exit_code" "$HOME" "$job_id" >&2
    return 1
  done
}

case "$prepare_mode" in
  submit) prepare_id="$(submit_stage "$common_dir/prepare_job.sh")" ;;
  --skip-prepare) ;;
esac
if [[ -n "${prepare_id:-}" ]]; then
  wait_for_success prepare "$prepare_id"
fi
# Check evaluation inputs before submitting the long training Job.
require_file "$common_dir/data/segments_reviewed.json"
require_file "$common_dir/artifacts/baseline500_v2/inference.pt"
train_id="$(submit_stage "$script_dir/train_job.sh" "$run_name")"
wait_for_success train "$train_id"
eval_id="$(submit_stage "$paper_dir/eval_script/eval_job.sh" "$run_name")"
wait_for_success eval "$eval_id"
require_file "$run_dir/evaluation/comparison.csv"
printf 'Comparison saved to %s/evaluation/comparison.csv\n' "$run_dir"
