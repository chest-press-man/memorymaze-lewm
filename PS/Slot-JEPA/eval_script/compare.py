"""Evaluate both checkpoints with the team's ridge Probe and pair the test rows."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from memorymaze_lewm.evaluate import episode_metrics, read_latents, run_probe
from memorymaze_lewm.io import write_json
from memorymaze_lewm.rollout import extract


def paired_test(baseline, improved, steps):
    def index(rows):
        keys = list(zip(rows["segment"], rows["horizon"]))
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate segment/step rows")
        return {key: i for i, key in enumerate(keys)}

    base_index, improved_index = index(baseline), index(improved)
    shared = sorted(base_index.keys() & improved_index.keys())
    if not shared:
        raise ValueError("The models have no common successful test segments")
    base_rows = [base_index[key] for key in shared]
    improved_rows = [improved_index[key] for key in shared]
    for key in ("episode", "source_step", "object_id", "target"):
        if not np.array_equal(baseline[key][base_rows], improved[key][improved_rows]):
            raise ValueError(f"Test rows differ on {key}")

    episodes = baseline["episode"][base_rows]
    horizons = baseline["horizon"][base_rows]
    base_errors = baseline["error"][base_rows]
    improved_errors = improved["error"][improved_rows]
    return {
        "baseline": episode_metrics(base_errors, episodes, horizons, steps),
        "object_memory": episode_metrics(improved_errors, episodes, horizons, steps),
        "object_memory_minus_baseline": episode_metrics(improved_errors - base_errors, episodes, horizons, steps),
        "shared_segments": len({segment for segment, _ in shared}),
        "baseline_only_segments": sorted({segment for segment, _ in base_index.keys() - improved_index.keys()}),
        "object_memory_only_segments": sorted({segment for segment, _ in improved_index.keys() - base_index.keys()}),
    }


def evaluate(checkpoint, baseline, segments, out, device="cuda"):
    for path in (checkpoint, baseline, segments):
        if not path.is_file():
            raise FileNotFoundError(path)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; request a GPU or pass --device cpu")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Use a new evaluation directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    predictions, metrics, coverage = {}, {}, {}
    for name, path, factory in (
        ("object_memory", checkpoint, "model.slot_jepa:build_adapter"),
        ("baseline", baseline, None),
    ):
        run = out / name
        provenance = extract(path, segments, run / "latents", device=device, factory=factory)
        coverage[name] = {
            "attempted_segments": provenance["attempted_segments"],
            "successful_segments": provenance["successful_segments"],
            "failures": provenance["failures"],
        }
        metrics[name] = run_probe(run / "latents", run / "probe")
        predictions[name] = read_latents(run / "probe/predictions.npz")

    steps = metrics["baseline"]["horizons"]
    if steps != metrics["object_memory"]["horizons"]:
        raise ValueError("The models were evaluated at different rollout steps")
    paired = paired_test(predictions["baseline"], predictions["object_memory"], steps)
    summary = {"coverage": coverage, "paired_test": paired, "coordinate_units": "Memory Maze grid cells"}
    write_json(out / "comparison.json", summary)
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "step", "baseline_paired_l2", "object_memory_paired_l2", "paired_delta_l2",
            "paired_segments", "baseline_all_l2", "object_memory_all_l2",
            "baseline_train_mean_l2", "baseline_step_mean_l2",
            "object_memory_train_mean_l2", "object_memory_step_mean_l2",
        ])
        for step in steps:
            h = str(step)
            base, improved = metrics["baseline"], metrics["object_memory"]
            writer.writerow([
                step,
                paired["baseline"][h]["mean_l2"],
                paired["object_memory"][h]["mean_l2"],
                paired["object_memory_minus_baseline"][h]["mean_l2"],
                paired["baseline"][h]["segments"],
                base["model"][h]["mean_l2"],
                improved["model"][h]["mean_l2"],
                base["constant_reference"][h]["mean_l2"],
                base["step_mean_reference"][h]["mean_l2"],
                improved["constant_reference"][h]["mean_l2"],
                improved["step_mean_reference"][h]["mean_l2"],
            ])
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("checkpoint", "baseline", "segments", "out"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    evaluate(**vars(parser.parse_args()))
