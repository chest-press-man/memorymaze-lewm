"""Prepare the exact Memory Maze episodes required by baseline500-v2."""

import argparse
import tarfile
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from memorymaze_lewm.acquire import acquire
from memorymaze_lewm.io import read_json, sha256, write_json
from memorymaze_lewm.validation import validate_data


def matching_size(path, entry):
    return path.is_file() and path.stat().st_size == entry["bytes"]


def restore_member(source, staged, target, entry):
    with source, staged.open("wb") as output:
        copyfileobj(source, output)
    if sha256(staged) != entry["sha256"]:
        raise ValueError(f"Archive contains a different {target.name} (SHA256 mismatch)")
    staged.replace(target)


def restore_from_zip(archive_path, directory, missing):
    directory.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive_path) as archive, TemporaryDirectory(dir=directory) as staging:
        members = {PurePosixPath(item.filename).name: item for item in archive.infolist() if not item.is_dir()}
        for entry in missing:
            name = f"{entry['episode_id']}.npz"
            member = members.get(name)
            if member is None or member.file_size != entry["bytes"]:
                raise ValueError(f"{archive_path} does not contain the expected {name}")
            restore_member(archive.open(member), Path(staging) / name, directory / name, entry)
    print(f"Restored {len(missing)} episodes from {archive_path}", flush=True)


def restore_from_tar(archive_path, raw, pending):
    count = len(pending)
    with tarfile.open(archive_path, mode="r|*") as archive, TemporaryDirectory(dir=raw) as staging:
        for member in archive:
            name = PurePosixPath(member.name).name
            if not member.isfile() or name not in pending:
                continue
            target, entry = pending[name]
            if member.size != entry["bytes"]:
                raise ValueError(f"{archive_path} has the wrong size for {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            restore_member(archive.extractfile(member), Path(staging) / name, target, entry)
            del pending[name]
            if not pending:
                break
    if pending:
        examples = ", ".join(sorted(pending)[:3])
        raise ValueError(f"{archive_path} is missing {len(pending)} required NPZ files, including {examples}")
    print(f"Restored {count} episodes from {archive_path}", flush=True)


def prepare_raw(data_dir, reference):
    raw = data_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    entries = read_json(reference)["episodes"]
    expected = {"train": 1000, "eval": 200}
    archives = data_dir / "archives"
    shared_tar = archives / "memorymaze_data_shared.tar"
    tar_pending = {}
    missing_sources = set()
    records = []
    for split, count in expected.items():
        episodes = [entry for entry in entries if entry["source"] == split]
        if len(episodes) != count:
            raise ValueError(f"Expected {count} {split} entries in {reference}")
        paths = [raw / split / f"{entry['episode_id']}.npz" for entry in episodes]
        missing = [entry for path, entry in zip(paths, episodes) if not matching_size(path, entry)]
        print(f"{split}: {count - len(missing)}/{count} local NPZ files with expected size", flush=True)
        archive = archives / f"{split}.zip"
        if missing and archive.is_file():
            restore_from_zip(archive, raw / split, missing)
        elif missing and shared_tar.is_file():
            for entry in missing:
                name = f"{entry['episode_id']}.npz"
                tar_pending[name] = (raw / split / name, entry)
        elif missing:
            missing_sources.add(split)
        records.extend({**entry, "path": str(path.resolve())} for path, entry in zip(paths, episodes))

    if tar_pending:
        restore_from_tar(shared_tar, raw, tar_pending)

    if missing_sources:
        try:
            acquire(raw, train_count=1000 if "train" in missing_sources else 0,
                    eval_count=200 if "eval" in missing_sources else 0, eval_skip=40, workers=3)
        except ValueError as error:
            if "did not honor byte range" not in str(error):
                raise
            raise RuntimeError(
                "Google Drive did not serve the expected byte range. Retry when downloads are available "
                "or supply verified NPZ files under data/raw/{train,eval}, the official ZIPs under "
                "data/archives/{train,eval}.zip, or data/archives/memorymaze_data_shared.tar. "
                "Existing NPZ files are kept."
            ) from error

    write_json(raw / "acquisition.json", {"episodes": records, "reference": str(reference.resolve())})
    print(validate_data(raw, reference), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("reference", type=Path)
    prepare_raw(**vars(parser.parse_args()))
