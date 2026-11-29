"""Resolve the released split and review manifests against local raw NPZ files."""

import argparse
import json
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


def link_data(release, data_dir):
    with ZipFile(release) as archive:
        def read(name):
            return json.loads(archive.read(f"data_access_v2/{name}_portable.json"))

        splits = read("splits")
        segments = read("segments_reviewed")

    def local_path(path):
        source, name = PurePosixPath(path).parts[-2:]
        if source not in {"train", "eval"} or not name.endswith(".npz"):
            raise ValueError(f"Unexpected released episode path: {path}")
        resolved = (data_dir / "raw" / source / name).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(resolved)
        return str(resolved)

    expected = {"model_train": 500, "model_val": 100, "probe_train": 300, "probe_val": 100, "test": 200}
    if {split: len(paths) for split, paths in splits["splits"].items()} != expected:
        raise ValueError("Expected the fixed 1,200-episode baseline500-v2 split")
    approved = Counter(seg["split"] for seg in segments["segments"] if seg["review_status"] == "approved")
    if approved != {"probe_train": 208, "probe_val": 72, "test": 156}:
        raise ValueError(f"Unexpected number of approved segments: {approved}")

    splits["splits"] = {split: [local_path(path) for path in paths] for split, paths in splits["splits"].items()}
    splits["normalizer_train"] = [local_path(path) for path in splits["normalizer_train"]]
    members = {split: set(paths) for split, paths in splits["splits"].items()}
    for seg in segments["segments"]:
        seg["path"] = local_path(seg["path"])
        if seg["path"] not in members[seg["split"]]:
            raise ValueError(f"Segment outside the assigned split: {seg['segment_id']}")
    for item in segments["rejected"]:
        item["path"] = local_path(item["path"])

    for name, record in (("splits", splits), ("segments_reviewed", segments)):
        path = data_dir / f"{name}.json"
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != record:
                raise FileExistsError(f"Existing manifest differs: {path}")
        else:
            path.write_text(json.dumps(record, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
        print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    link_data(**vars(parser.parse_args()))
