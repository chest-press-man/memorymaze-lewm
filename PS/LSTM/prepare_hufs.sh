#!/usr/bin/env bash
set -euo pipefail

study_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
common_dir="$(cd "${LEWM_COMMON_DIR:-$study_dir/../_common}" && pwd -P)"
inputs="$common_dir/artifacts/vjepa21_seen_v2"
repo="${LEWM_REPO:-$common_dir/memorymaze-lewm-seen}"
splits="${LEWM_SPLITS:-$common_dir/data/splits.json}"
python="${LEWM_PYTHON:-$common_dir/.conda/bin/python}"
mkdir -p "$inputs"

case "${1:-}" in
  release)
    expected='b888d3213e8b4bb4e093ed5455baf24989f1d34c076d316d89c64ffc028f3f00'
    if [[ -s "$inputs/inference.pt" ]]; then
      hash="$(sha256sum < "$inputs/inference.pt")"
      case "${hash%% *}" in
        "$expected"|f74efbefa5c142ee21d0e3eda2885cdb2c7141bf0b4e2e8236299c9d2110878b)
          printf 'Verified existing checkpoint: %s\n' "$inputs/inference.pt"
          exit 0 ;;
        *) echo "Unexpected existing checkpoint SHA256: $inputs/inference.pt ($hash)" >&2; exit 2 ;;
      esac
    fi
    asset='spatial_dense_fixed_budget_b-seed42-f74efbefa5c1.zip'
    if [[ ! -s "$inputs/$asset" ]]; then
      curl -fL --retry 2 -o "$inputs/$asset.part" \
        "https://github.com/chest-press-man/memorymaze-lewm/releases/download/team-models-20261201/$asset"
      mv "$inputs/$asset.part" "$inputs/$asset"
    fi
    printf '%s  %s\n' 'e76479201a100d4c9a3a5f10e44d98de77f4ed2962083f158e2000e4c3e167b6' "$inputs/$asset" | sha256sum --check
    "$python" - "$inputs/$asset" "$inputs" <<'PY'
import shutil
import sys
from pathlib import Path
from zipfile import ZipFile

output = Path(sys.argv[2])
with ZipFile(sys.argv[1]) as archive:
    for entry, target in (("inference.pt", "inference.pt.part"), ("manifest.json", "release_manifest.json")):
        with archive.open(entry) as source, (output / target).open("wb") as dest:
            shutil.copyfileobj(source, dest)
PY
    printf '%s  %s\n' "$expected" "$inputs/inference.pt.part" | sha256sum --check
    mv "$inputs/inference.pt.part" "$inputs/inference.pt"
    ;;
  manifest)
    if [[ -s "$inputs/seen_manifest_auto.json" ]]; then
      printf '%s\n' "$inputs/seen_manifest_auto.json"
      exit
    fi
    [[ -x "$python" && -s "$repo/memorymaze_lewm/seen_probe.py" && -s "$splits" ]]
    source "$study_dir/submit_job.sh"
    submit_and_record_job "$inputs/preparation_jobs.tsv" manifest \
      -c 3 -m 12G -t 0-02:00:00 \
      bash "$study_dir/prepare_hufs.sh" build-manifest "$repo" "$splits" "$python"
    ;;
  build-manifest)
    repo="$2" splits="$3" python="$4"
    export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
    export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
    export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
    cd "$inputs"
    exec 9>"$inputs/manifest-auto.lock"
    flock -n 9 || { echo 'An automatic manifest job is already running.' >&2; exit 2; }
    [[ ! -s seen_manifest_auto.json ]] || exit 0
    work="$(mktemp -d "$inputs/manifest-auto.XXXXXX")"
    if command -v git >/dev/null 2>&1; then
      git -C "$repo" rev-parse HEAD > "$work/team-revision.txt"
    else
      head="$(cat "$repo/.git/HEAD")"
      [[ "$head" =~ ^[0-9a-f]{40}$ ]] || { echo 'A detached checkout is required on a node without Git.' >&2; exit 2; }
      printf '%s\n' "$head" > "$work/team-revision.txt"
    fi
    printf '{}\n' > "$work/decisions.json"
    "$python" -m memorymaze_lewm.seen_probe candidates --splits "$splits" \
      --out "$work/candidates" --strict --sheet-fraction 0.1
    "$python" -m memorymaze_lewm.seen_probe review --candidates "$work/candidates/candidates.json" \
      --decisions "$work/decisions.json" --out "$work/seen_manifest.json" --auto
    "$python" - "$work/seen_manifest.json" "$splits" <<'PY'
import json
import sys
from collections import Counter
from pathlib import Path
from memorymaze_lewm import seen_probe

manifest, splits = (json.loads(Path(path).read_text()) for path in sys.argv[1:])
records = manifest["segments"]
seen_probe.validate_manifest(records, splits["splits"])
counts = Counter((record["split"], record["seen_label"]) for record in records)
for split in seen_probe.SPLITS:
    print(f"{split}: negative={counts[split, 0]}, positive={counts[split, 1]}")
    if min(counts[split, 0], counts[split, 1]) == 0:
        raise SystemExit(f"Both classes are required in {split}.")
PY
    ln "$work/seen_manifest.json" "$inputs/seen_manifest_auto.json"
    sha256sum "$inputs/seen_manifest_auto.json"
    ;;
  *) echo 'Usage: bash prepare_hufs.sh {release|manifest}' >&2; exit 2 ;;
esac
