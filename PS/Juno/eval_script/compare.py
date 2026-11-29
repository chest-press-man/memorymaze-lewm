"""Run observation-blocked LeWM roll-outs, train ridge Probes and pair errors."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from memorymaze_lewm.evaluate import episode_metrics, read_latents, run_probe
from memorymaze_lewm.io import read_json, sha256, write_json
from memorymaze_lewm.rollout import extract


def paired_metrics(reference, dynamic, steps):
    def index(rows):
        keys = list(zip(rows["segment"], rows["horizon"]))
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate Probe prediction rows")
        return {key: i for i, key in enumerate(keys)}

    ref_index, dyn_index = index(reference), index(dynamic)
    shared = sorted(ref_index.keys() & dyn_index.keys())
    if not shared:
        raise ValueError("No shared successful test segments")
    a, b = [ref_index[key] for key in shared], [dyn_index[key] for key in shared]
    for key in ("episode", "source_step", "object_id", "target"):
        if not np.array_equal(reference[key][a], dynamic[key][b]):
            raise ValueError(f"Paired test rows differ in {key}")
    episodes, horizons = reference["episode"][a], reference["horizon"][a]
    ref_errors, dyn_errors = reference["error"][a], dynamic["error"][b]
    delta = dyn_errors - ref_errors
    step0 = {segment: d for (segment, step), d in zip(shared, delta) if step == 0}
    growth_delta = delta - np.array([step0[segment] for segment, _ in shared])
    return {
        "reference": episode_metrics(ref_errors, episodes, horizons, steps),
        "dynamic_cls": episode_metrics(dyn_errors, episodes, horizons, steps),
        "dynamic_minus_reference": episode_metrics(delta, episodes, horizons, steps),
        "difference_in_growth_from_step0": episode_metrics(growth_delta, episodes, horizons, steps),
        "reference_only_segments": sorted({key[0] for key in ref_index.keys() - dyn_index.keys()}),
        "dynamic_only_segments": sorted({key[0] for key in dyn_index.keys() - ref_index.keys()}),
    }


def selected_checkpoints(run, baseline):
    paths, configs, signatures = {}, {}, {}
    baseline_hash = sha256(baseline)
    for arm in ("control", "dynamic_cls"):
        root = run / arm / "training"
        summary = read_json(root / "training_summary.json")
        path = root / "checkpoints/best.pt"
        if not summary["completed"] or sha256(path) != summary["best_sha256"]:
            raise ValueError(f"Expected a completed training run and its selected checkpoint for {arm}")
        signature = summary["signature"]
        cfg = dict(signature["config"])
        variant, weight = cfg.pop("variant"), cfg.pop("dynamic_weight")
        if (variant != arm or signature["source_sha256"] != baseline_hash
                or (weight <= 0 if arm == "dynamic_cls" else weight != 0)):
            raise ValueError(f"Invalid warm-start source or Dynamic CLS setting for {arm}")
        paths[arm] = path
        configs[arm] = cfg
        signatures[arm] = signature["splits_sha256"]
    if configs["control"] != configs["dynamic_cls"] or signatures["control"] != signatures["dynamic_cls"]:
        raise ValueError("Training settings or split differ between the comparison arms")
    return {**paths, "deployed_baseline": baseline}


def evaluate(run, baseline, segments, out, protocol, device="cuda"):
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Request a GPU or use --device cpu for a pilot.")
    paths = selected_checkpoints(run, baseline)
    if not segments.is_file():
        raise FileNotFoundError(segments)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Use a new evaluation directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    factory = "model.single_image:build_adapter" if protocol == "single_image" else None
    predictions, metrics, coverage = {}, {}, {}
    for arm, path in paths.items():
        folder = out / arm
        latents = folder / "latents"
        provenance = extract(path, segments, latents, device=device, factory=factory)
        if factory:
            # The baseline extractor always hands over an initial window of 3.
            # The single-image adapter encodes only its last frame, at Step 0.
            provenance["input_policy"] = (
                "Only RGB at the approved origin (step 0) is encoded. "
                "Only recorded outgoing actions advance predicted latent history."
            )
            write_json(latents / "provenance.json", provenance)
        coverage[arm] = {key: provenance[key] for key in (
            "attempted_segments", "successful_segments", "failures",
        )}
        metrics[arm] = run_probe(latents, folder / "probe")
        predictions[arm] = read_latents(folder / "probe/predictions.npz")

    steps = metrics["control"]["horizons"]
    comparisons = {}
    for reference in ("control", "deployed_baseline"):
        comparisons[reference] = paired_metrics(predictions[reference], predictions["dynamic_cls"], steps)
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "step", "reference_arm", "matched_segments", "reference_paired_l2", "dynamic_paired_l2",
            "dynamic_minus_reference_l2", "difference_in_growth_from_step0",
            "reference_all_l2", "dynamic_all_l2", "reference_train_mean_l2", "dynamic_train_mean_l2",
            "reference_step_mean_l2", "dynamic_step_mean_l2",
        ])
        for reference, paired in comparisons.items():
            a, b = metrics[reference], metrics["dynamic_cls"]
            for step in steps:
                h = str(step)
                writer.writerow([
                    step, reference, paired["reference"][h]["segments"],
                    paired["reference"][h]["mean_l2"], paired["dynamic_cls"][h]["mean_l2"],
                    paired["dynamic_minus_reference"][h]["mean_l2"],
                    paired["difference_in_growth_from_step0"][h]["mean_l2"],
                    a["model"][h]["mean_l2"], b["model"][h]["mean_l2"],
                    a["constant_reference"][h]["mean_l2"], b["constant_reference"][h]["mean_l2"],
                    a["step_mean_reference"][h]["mean_l2"], b["step_mean_reference"][h]["mean_l2"],
                ])
    write_json(out / "comparison.json", {
        "protocol": protocol, "units": "Memory Maze grid cells", "coverage": coverage,
        "primary_reference": "control", "paired_test": comparisons,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("run", "baseline", "segments", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--protocol", required=True, choices=("team", "single_image"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    evaluate(**vars(parser.parse_args()))
