#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/cluster_env.sh"
setup_job_environment

data_dir="$common_dir/data"
release_dir="$common_dir/releases"
release_url="https://github.com/chest-press-man/memorymaze-lewm/releases/download/baseline500-v2"
artifact_dir="$common_dir/artifacts/baseline500_v2"
mkdir -p "$release_dir" "$artifact_dir"

download_release() {
  local asset="$1" target="$release_dir/$1"
  if [[ ! -s "$target" ]]; then
    curl -fL --retry 3 "$release_url/$asset" -o "$target.part"
    mv "$target.part" "$target"
  fi
}

download_release memorymaze-baseline500-data-access-v2.zip
download_release memorymaze-baseline500-v2.zip
"$python_bin" - "$release_dir/memorymaze-baseline500-v2.zip" "$artifact_dir" <<'PY'
import sys
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile

destination = Path(sys.argv[2])
with ZipFile(sys.argv[1]) as archive, TemporaryDirectory(dir=destination) as staging:
    for name in ("inference.pt", "probe.npz"):
        member = archive.getinfo(f"baseline500_v2/{name}")
        if member.file_size == 0:
            raise ValueError(f"Empty release file: {member.filename}")
        target = destination / name
        if target.is_file() and target.stat().st_size == member.file_size:
            print(f"Reusing {target}", flush=True)
            continue
        temporary = Path(staging) / name
        with archive.open(member) as source, temporary.open("wb") as output:
            copyfileobj(source, output)
        temporary.replace(target)
        print(f"Extracted {target}", flush=True)
PY

"$python_bin" "$common_dir/prepare_raw.py" "$data_dir" "$baseline_dir/protocol/data_reference.json"
"$python_bin" -m memorymaze_lewm pretrained --out "$data_dir/pretrained/cube"
"$python_bin" "$common_dir/link_data.py" "$release_dir/memorymaze-baseline500-data-access-v2.zip"
