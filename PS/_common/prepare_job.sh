#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/cluster_env.sh"
source "$common_dir/submit.sh"
submit_and_record_job "$common_dir/data/jobs.tsv" prepare \
  -c 3 -m 8G -G 0 -t 0-04:00:00 \
  conda run --no-capture-output -p "$conda_prefix" bash "$common_dir/prepare.sh"
