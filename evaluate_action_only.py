import json
from pathlib import Path

import numpy as np
import torch

from memorymaze_lewm.data import cached_episode, normalize_action
from memorymaze_lewm.io import read_json
from memorymaze_lewm.probe import (
    balanced_weights,
    fit_ridge,
    predict,
)
from memorymaze_lewm.evaluate import episode_metrics


REFERENCE = Path("runs/rlewm_belief_motion_10step_rollout")
SEGMENTS = Path("data/rlewm_probe_segments.json")
CHECKPOINT = Path(
    "runs/rlewm_belief_motion_10step/checkpoints/best.pt"
)
OUTPUT = Path("runs/action_only_probe_v1")

MAX_H = 50
PAST = 2
ACTION_DIM = 6
LAMBDAS = [0, 1e-4, 1e-3, 1e-2, 0.1, 1]


def load_reference(split):
    path = REFERENCE / f"{split}.npz"
    if not path.exists():
        raise FileNotFoundError(path)

    with np.load(path, allow_pickle=False) as data:
        return {k: data[k].copy() for k in data.files}


def build_features(reference, segment_map, stats):
    n = len(reference["horizon"])
    feature_dim = (PAST + MAX_H) * ACTION_DIM + 13

    x = np.zeros((n, feature_dim), dtype=np.float32)

    segment_values = reference["segment"]
    horizons = reference["horizon"]

    for sid in np.unique(segment_values):
        key = str(sid)

        if key not in segment_map:
            raise ValueError(f"Unknown segment: {key}")

        segment = segment_map[key]
        episode = cached_episode(segment["path"])
        t = int(segment["origin"])

        if t < PAST:
            raise ValueError(f"Insufficient past actions: {key}")

        rows = np.flatnonzero(segment_values == sid)
        actions = episode["action"]

        for i in rows:
            h = int(horizons[i])

            if not 0 <= h <= MAX_H:
                raise ValueError(f"Invalid horizon: {h}")

            expected_step = t + h
            actual_step = int(reference["source_step"][i])

            if expected_step != actual_step:
                raise ValueError(
                    f"Action/target misalignment: {key} H{h}"
                )

            # Only actions already executed by horizon h.
            # Two past actions plus h future rollout actions.
            raw = actions[t - PAST:t + h]

            if len(raw) != PAST + h:
                raise ValueError(
                    f"Action sequence too short: {key} H{h}"
                )

            normalized = np.asarray(
                normalize_action(raw, stats),
                dtype=np.float32,
            )

            if normalized.shape != (PAST + h, ACTION_DIM):
                raise ValueError("Unexpected action dimension")

            # Fixed-length ordered action history.
            # Zero padding contains no future-action values.
            flat = np.zeros(
                (PAST + MAX_H, ACTION_DIM),
                dtype=np.float32,
            )
            flat[:PAST + h] = normalized

            x[i, :flat.size] = flat.reshape(-1)

            offset = flat.size

            # Summary of executed actions only.
            x[i, offset:offset + 6] = normalized.sum(axis=0)
            x[i, offset + 6:offset + 12] = normalized.mean(axis=0)
            x[i, offset + 12] = h / MAX_H

    return x


def score_by_horizon(errors, episodes, horizons):
    return episode_metrics(
        errors, episodes, horizons,
        steps=list(range(MAX_H + 1)),
    )


def mean_validation_l2(metrics):
    return float(np.mean([
        metrics[str(h)]["mean_l2"]
        for h in range(MAX_H + 1)
    ]))


def main():
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise FileExistsError(
            f"Output already exists: {OUTPUT}"
        )

    torch.set_num_threads(3)

    checkpoint = torch.load(
        CHECKPOINT, map_location="cpu", weights_only=False
    )
    stats = checkpoint["action_stats"]

    segment_data = read_json(SEGMENTS)
    segment_map = {
        str(s["segment_id"]): s
        for s in segment_data["segments"]
    }

    data = {}

    for split in ["probe_train", "probe_val", "test"]:
        print(f"Building {split}...", flush=True)

        ref = load_reference(split)
        features = build_features(
            ref, segment_map, stats
        )

        target = np.asarray(
            ref["target"], dtype=np.float64
        )

        if not np.isfinite(features).all():
            raise ValueError("Nonfinite action features")

        if not np.isfinite(target).all():
            raise ValueError("Nonfinite targets")

        data[split] = {
            "x": features.astype(np.float64),
            "y": target,
            "episode": ref["episode"],
            "segment": ref["segment"],
            "horizon": ref["horizon"],
        }

        print(
            f"{split}: {len(target)} samples, "
            f"{features.shape[1]} features",
            flush=True,
        )

    # Prevent leakage between episode splits.
    episode_sets = [
        set(map(str, data[s]["episode"]))
        for s in ["probe_train", "probe_val", "test"]
    ]

    if (
        episode_sets[0] & episode_sets[1]
        or episode_sets[0] & episode_sets[2]
        or episode_sets[1] & episode_sets[2]
    ):
        raise ValueError("Episode split leakage")

    train = data["probe_train"]
    val = data["probe_val"]
    test = data["test"]

    weights = balanced_weights(
        train["episode"], train["horizon"]
    )

    trials = []
    best_lambda = None
    best_model = None
    best_score = float("inf")

    for lam in LAMBDAS:
        model = fit_ridge(
            train["x"], train["y"], weights, lam
        )

        val_prediction = predict(model, val["x"])

        val_error = np.linalg.norm(
            val_prediction - val["y"], axis=1
        )

        val_metrics = score_by_horizon(
            val_error,
            val["episode"],
            val["horizon"],
        )

        score = mean_validation_l2(val_metrics)

        trials.append({
            "lambda": lam,
            "validation_mean_l2": score,
        })

        print(
            f"lambda={lam}: validation L2={score:.6f}",
            flush=True,
        )

        if score < best_score:
            best_score = score
            best_lambda = lam
            best_model = model

    test_prediction = predict(
        best_model, test["x"]
    )

    test_error = np.linalg.norm(
        test_prediction - test["y"], axis=1
    )

    result = score_by_horizon(
        test_error, test["episode"], test["horizon"]
    )

    print("\n===== ACTION-ONLY TEST =====")
    print("Selected lambda:", best_lambda)

    ego_metrics = read_json(
        "runs/rlewm_belief_motion_10step_probe/metrics.json"
    )["model"]

    print(
        f"{'H':<8}{'Action-only':>14}"
        f"{'Ego-10':>14}{'Difference':>14}"
    )

    for h in [0, 1, 5, 10, 20, 30, 40, 50]:
        a = result[str(h)]["mean_l2"]
        e = ego_metrics[str(h)]["mean_l2"]

        print(
            f"H{h:<7}{a:>14.4f}"
            f"{e:>14.4f}{a-e:>+14.4f}"
        )

    OUTPUT.mkdir(parents=True, exist_ok=True)

    summary = {
        "experiment": "action_only_ridge_v1",
        "reference": str(REFERENCE),
        "input": (
            "Past two actions and executed actions "
            "through the current horizon; no RGB, "
            "latent, object position, or future actions"
        ),
        "selected_lambda": best_lambda,
        "validation_scores": trials,
        "model": result,
        "train_episodes": len(episode_sets[0]),
        "val_episodes": len(episode_sets[1]),
        "test_episodes": len(episode_sets[2]),
        "feature_dimension": train["x"].shape[1],
    }

    (OUTPUT / "metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )

    np.savez_compressed(
        OUTPUT / "predictions.npz",
        prediction=test_prediction,
        target=test["y"],
        error=test_error,
        episode=test["episode"],
        segment=test["segment"],
        horizon=test["horizon"],
    )

    np.savez_compressed(
        OUTPUT / "probe.npz",
        **best_model,
    )

    print("\nSaved:", OUTPUT, flush=True)


if __name__ == "__main__":
    main()
