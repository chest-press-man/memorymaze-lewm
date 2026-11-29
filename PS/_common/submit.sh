# Sourced by the login-side job wrappers.
submit_and_record_job() {
  local receipt="$1" stage="$2" output job_id
  shift 2
  mkdir -p "$(dirname "$receipt")"
  # Open the receipt before submission so a local write failure cannot lose a Job ID.
  touch "$receipt"
  if output="$(jobsubmit "$@" 2>&1)"; then
    printf '%s\n' "$output"
  else
    printf '%s\n' "$output" >&2
    return 1
  fi
  job_id="$(awk '$1 == "Submitted" && $2 == "batch" && $3 == "job" && $4 ~ /^[0-9]+$/ { print $4; exit }' <<< "$output")"
  if [[ -z "$job_id" ]]; then
    printf 'Job ID could not be read. Check squeue or sacct before submitting again, then record the ID in %s.\n' "$receipt" >&2
    return 1
  fi
  printf '%s\t%s\t%s\t%s\n' "$stage" "$job_id" "$HOME/jobs/$job_id" "$(date -u +%FT%TZ)" >> "$receipt"
  printf 'Job %s recorded in %s\n' "$job_id" "$receipt"
}
