import itertools
import json
from pathlib import Path

import numpy as np

from memorymaze_lewm.data import cached_episode
from memorymaze_lewm.io import read_json
from memorymaze_lewm.evaluate import episode_metrics

REFERENCE = Path("runs/rlewm_belief_motion_10step_rollout")
SEGMENTS = Path("data/rlewm_probe_segments.json")
EGO_METRICS = Path(
    "runs/rlewm_belief_motion_10step_probe/metrics.json"
)
OUT = Path("runs/mean_initial_ball_odometry_v1")

HORIZONS = [0, 1, 5, 10, 20, 30, 40, 50]


def load_reference(split):
    path = REFERENCE / f"{split}.npz"
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k].copy() for k in f.files}


def basis(direction, mode):
    d = np.asarray(direction, dtype=np.float64)
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)

    forward = d
    left = np.stack([-d[..., 1], d[..., 0]], axis=-1)

    order, sign_a, sign_b = mode
    vectors = [forward, left]

    return np.stack([
        sign_a * vectors[order[0]],
        sign_b * vectors[order[1]],
    ], axis=-1)


def transform(r0, pos0, dir0, pos_t, dir_t, mode):
    b0 = basis(dir0, mode)
    bt = basis(dir_t, mode)

    ball_world = pos0 + np.einsum("nij,nj->ni", b0, r0)

    return np.einsum(
        "...ji,...j->...i",
        bt,
        ball_world - pos_t,
    )


def build_geometry(data, segment_map):
    n = len(data["horizon"])

    initial_pos = np.empty((n, 2), dtype=np.float64)
    initial_dir = np.empty((n, 2), dtype=np.float64)
    current_pos = np.empty((n, 2), dtype=np.float64)
    current_dir = np.empty((n, 2), dtype=np.float64)
    initial_target = np.empty((n, 2), dtype=np.float64)

    for sid in np.unique(data["segment"]):
        seg = segment_map[str(sid)]
        episode = cached_episode(seg["path"])

        t = int(seg["origin"])
        pos = np.asarray(episode["agent_pos"], dtype=np.float64)
        direction = np.asarray(
            episode["agent_dir"], dtype=np.float64
        )

        indices = np.flatnonzero(data["segment"] == sid)
        h = data["horizon"][indices].astype(int)

        if not np.array_equal(
            data["source_step"][indices].astype(int),
            t + h,
        ):
            raise ValueError(f"Frame alignment mismatch: {sid}")

        zero = indices[h == 0]

        if len(zero) != 1:
            raise ValueError(f"Missing H0: {sid}")

        r0 = data["target"][zero[0]]

        if np.asarray(r0).shape != (2,):
            raise ValueError("Expected 2D ball-relative target")

        initial_target[indices] = r0
        initial_pos[indices] = pos[t, :2]
        initial_dir[indices] = direction[t, :2]
        current_pos[indices] = pos[t + h, :2]
        current_dir[indices] = direction[t + h, :2]

    return {
        "initial_pos": initial_pos,
        "initial_dir": initial_dir,
        "current_pos": current_pos,
        "current_dir": current_dir,
        "initial_target": initial_target,
    }


def move(r0, geometry, mode):
    return transform(
        r0,
        geometry["initial_pos"],
        geometry["initial_dir"],
        geometry["current_pos"],
        geometry["current_dir"],
        mode,
    )


def errors(pred, target):
    return np.linalg.norm(pred - target, axis=-1)


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(OUT)

    segments = read_json(SEGMENTS)["segments"]
    segment_map = {
        str(s["segment_id"]): s for s in segments
    }

    data = {}
    geometry = {}

    for split in ["probe_train", "probe_val", "test"]:
        data[split] = load_reference(split)
        geometry[split] = build_geometry(
            data[split], segment_map
        )

    # Estimate the initial ball-position prior using
    # exactly one H0 target per Probe Train segment.
    train = data["probe_train"]
    train_geo = geometry["probe_train"]

    h0 = train["horizon"] == 0
    r0_mean = np.mean(train["target"][h0], axis=0)

    print("Mean initial ball coordinate:", r0_mean)
    print("Probe Train initial samples:", int(h0.sum()))

    # Select coordinate basis exclusively on Probe Train.
    modes = list(itertools.product(
        [(0, 1), (1, 0)],
        [-1, 1],
        [-1, 1],
    ))

    mode_scores = []

    for mode in modes:
        # Diagnostic ONLY: use actual train r0 to check
        # whether rigid coordinate transport is valid.
        prediction = move(
            train_geo["initial_target"],
            train_geo,
            mode,
        )

        mask = train["horizon"] > 0
        mean_error = float(
            errors(
                prediction[mask],
                train["target"][mask],
            ).mean()
        )

        mode_scores.append((mean_error, mode))

    mode_scores.sort(key=lambda x: x[0])
    selected_error, selected_mode = mode_scores[0]

    print("Selected coordinate basis:", selected_mode)
    print("Train coordinate consistency L2:", selected_error)

    # Independent validation of the coordinate conversion.
    val = data["probe_val"]
    val_geo = geometry["probe_val"]

    val_oracle = move(
        val_geo["initial_target"],
        val_geo,
        selected_mode,
    )

    val_mask = val["horizon"] > 0
    val_consistency = float(
        errors(
            val_oracle[val_mask],
            val["target"][val_mask],
        ).mean()
    )

    print("Val coordinate consistency L2:", val_consistency)

    if not np.isfinite(val_consistency):
        raise ValueError("Invalid coordinate transform")

    if val_consistency > 0.5:
        raise RuntimeError(
            "Coordinate transform is not sufficiently "
            "consistent with the target definition. "
            "Inspect target coordinate conventions before "
            "interpreting this baseline."
        )

    test = data["test"]
    test_geo = geometry["test"]

    # Test actual r0 is NOT used for predictions.
    prior = np.broadcast_to(
        r0_mean, test_geo["initial_target"].shape
    ).copy()

    predictions = move(
        prior, test_geo, selected_mode
    )

    test_errors = errors(
        predictions, test["target"]
    )

    metrics = episode_metrics(
        test_errors,
        test["episode"],
        test["horizon"],
        steps=list(range(51)),
    )

    ego = read_json(EGO_METRICS)["model"]

    print("\n===== MEAN INITIAL BALL + ORACLE ODOMETRY =====")
    print(
        f"{'H':<8}"
        f"{'Baseline':>13}"
        f"{'Ego-10':>13}"
        f"{'Difference':>14}"
    )

    for h in HORIZONS:
        baseline = metrics[str(h)]["mean_l2"]
        ego_l2 = ego[str(h)]["mean_l2"]

        print(
            f"H{h:<7}"
            f"{baseline:>13.4f}"
            f"{ego_l2:>13.4f}"
            f"{baseline - ego_l2:>+14.4f}"
        )

    OUT.mkdir(parents=True, exist_ok=True)

    (OUT / "metrics.json").write_text(
        json.dumps({
            "experiment": "mean_initial_ball_oracle_odometry",
            "mean_initial_ball": r0_mean.tolist(),
            "coordinate_mode": str(selected_mode),
            "train_coordinate_consistency_l2": selected_error,
            "val_coordinate_consistency_l2": val_consistency,
            "test_metrics": metrics,
            "note": (
                "Uses GT agent pose/direction as oracle odometry. "
                "Does not use test initial ball target as input."
            ),
        }, indent=2) + "\n"
    )

    np.savez_compressed(
        OUT / "predictions.npz",
        prediction=predictions,
        target=test["target"],
        episode=test["episode"],
        segment=test["segment"],
        horizon=test["horizon"],
        error=test_errors,
    )

    print("\nSaved:", OUT)


if __name__ == "__main__":
    main()
