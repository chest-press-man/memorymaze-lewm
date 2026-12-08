import json
from pathlib import Path

import numpy as np
import torch

from memorymaze_lewm.data import (
    cached_episode,
    normalize_action,
    preprocess,
)
from memorymaze_lewm.io import read_json
from memorymaze_lewm.evaluate import episode_metrics
from rlewm_belief_10step.adapter import build_adapter
from rlewm_belief_10step.train_motion import MotionHead
from ego_visual_fixed_adapter import reference_images


CHECKPOINT = Path(
    "runs/rlewm_belief_motion_10step/checkpoints/best.pt"
)
REFERENCE = Path(
    "runs/rlewm_belief_motion_10step_rollout"
)
FIXED = Path("runs/ego10_visual_fixed_rollout_v1")
SEGMENTS = Path("data/rlewm_probe_segments.json")
OUT = Path("runs/gru_motion_prior_v1")

STEPS = 50
MODE = ((1, 0), -1, 1)


def load_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k].copy() for k in f.files}


def basis(direction):
    direction = np.asarray(direction, dtype=np.float64)
    direction = direction / np.linalg.norm(direction)

    left = np.array([-direction[1], direction[0]])
    vectors = [direction, left]

    order, s1, s2 = MODE
    return np.column_stack([
        s1 * vectors[order[0]],
        s2 * vectors[order[1]],
    ])


def predict_position(mean_r0, d0, motion):
    dxdy = motion[:2]
    sine, cosine = motion[2:]

    length = np.hypot(sine, cosine)
    if not np.isfinite(length) or length < 1e-8:
        raise ValueError("Invalid predicted heading")

    sine /= length
    cosine /= length

    left0 = np.array([-d0[1], d0[0]])
    current_direction = cosine * d0 + sine * left0

    relative_ball_world = basis(d0) @ mean_r0

    return basis(current_direction).T @ (
        relative_ball_world - dxdy
    )


@torch.inference_mode()
def rollout_motion(adapter, head, images, past, future):
    model = adapter.model
    device = adapter.device

    pixels = preprocess(
        images, adapter.config["image_size"]
    ).unsqueeze(0).to(device)

    observed = model.encode({"pixels": pixels})["emb"]

    raw = np.concatenate([past, future], axis=0)
    actions = torch.from_numpy(
        normalize_action(raw, adapter.stats)
    ).unsqueeze(0).to(device)

    action_emb = model.action_encoder(actions)

    hidden = model.initial_memory(
        1, observed.device, observed.dtype
    )

    for k in range(2):
        hidden = model.memory_step(
            observed[:, k], action_emb[:, k], hidden
        )

    current = observed[:, -1]
    motions = []
    latents = []

    for k in range(STEPS):
        current, hidden = model.predict_with_belief(
            current, action_emb[:, k + 2], hidden
        )

        motions.append(
            head(hidden)[0].detach().cpu().numpy()
        )
        latents.append(
            current[0].detach().cpu().numpy()
        )

    return np.asarray(motions), np.asarray(latents)


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(OUT)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    adapter = build_adapter(checkpoint, device)

    head = MotionHead(
        hidden_dim=int(
            checkpoint["model_config"].get(
                "_belief_hidden_dim", 1024
            )
        )
    ).to(device)

    head.load_state_dict(
        checkpoint["motion_head"], strict=True
    )
    head.eval()

    fixed_images = reference_images()

    train = load_npz(REFERENCE / "probe_train.npz")
    h0 = train["horizon"] == 0
    mean_r0 = train["target"][h0].mean(axis=0)

    print("Device:", device, flush=True)
    print("Mean initial ball:", mean_r0, flush=True)

    test = load_npz(REFERENCE / "test.npz")
    fixed_test = load_npz(FIXED / "test.npz")

    segment_map = {
        str(s["segment_id"]): s
        for s in read_json(SEGMENTS)["segments"]
    }

    n = len(test["horizon"])
    predictions = np.zeros((n, 2), dtype=np.float64)
    motions_all = np.full((n, 4), np.nan)
    latent_diff_max = 0.0

    for count, sid in enumerate(np.unique(test["segment"])):
        seg = segment_map[str(sid)]
        episode = cached_episode(seg["path"])
        t = int(seg["origin"])

        rows = np.flatnonzero(test["segment"] == sid)
        horizons = test["horizon"][rows].astype(int)

        if not np.array_equal(
            test["source_step"][rows], t + horizons
        ):
            raise ValueError("Source-step alignment error")

        if not np.array_equal(
            fixed_test["segment"][rows],
            test["segment"][rows],
        ) or not np.array_equal(
            fixed_test["horizon"][rows],
            test["horizon"][rows],
        ):
            raise ValueError("Fixed rollout ordering mismatch")

        actions = episode["action"]
        past = actions[t - 1:t + 1]
        future = actions[t + 1:t + STEPS + 1]

        if past.shape != (2, 6) or future.shape != (50, 6):
            raise ValueError("Unexpected Action window")

        motions, latents = rollout_motion(
            adapter, head, fixed_images, past, future
        )

        # Check reconstruction against the saved
        # Visual-fixed latent rollout.
        for j, h in zip(rows, horizons):
            if h > 0:
                diff = np.max(
                    np.abs(
                        latents[h - 1]
                        - fixed_test["latent"][j]
                    )
                )
                latent_diff_max = max(
                    latent_diff_max, float(diff)
                )

        d0 = np.asarray(
            episode["agent_dir"][t, :2],
            dtype=np.float64,
        )
        d0 /= np.linalg.norm(d0)

        for j, h in zip(rows, horizons):
            if h == 0:
                predictions[j] = mean_r0
            else:
                motion = motions[h - 1]
                predictions[j] = predict_position(
                    mean_r0, d0, motion
                )
                motions_all[j] = motion

        if (count + 1) % 20 == 0:
            print(
                f"Processed {count + 1} segments",
                flush=True,
            )

    print(
        "Max difference from fixed rollout:",
        latent_diff_max,
        flush=True,
    )

    if latent_diff_max > 1e-3:
        raise RuntimeError(
            "Reconstructed rollout does not match "
            "saved Visual-fixed latents. Check Action slicing."
        )

    if not np.isfinite(predictions).all():
        raise RuntimeError("Nonfinite predictions")

    target = np.asarray(test["target"], dtype=np.float64)
    errors = np.linalg.norm(
        predictions - target, axis=1
    )

    metrics = episode_metrics(
        errors,
        test["episode"],
        test["horizon"],
        steps=list(range(STEPS + 1)),
    )

    ego = read_json(
        "runs/rlewm_belief_motion_10step_probe/metrics.json"
    )["model"]

    fixed_metrics = read_json(
        "runs/ego10_visual_fixed_comparison_v1/metrics.json"
    )["model"]

    print("\n===== GRU MOTION + INITIAL POSITION PRIOR =====")
    print(
        f"{'H':<7}"
        f"{'GRU-motion':>13}"
        f"{'Ego':>11}"
        f"{'Visual-fixed':>15}"
    )

    for h in [0, 1, 5, 10, 20, 30, 40, 50]:
        a = metrics[str(h)]["mean_l2"]
        b = ego[str(h)]["mean_l2"]
        c = fixed_metrics[str(h)]["visual_fixed"]

        print(
            f"H{h:<6}"
            f"{a:>13.4f}"
            f"{b:>11.4f}"
            f"{c:>15.4f}"
        )

    OUT.mkdir(parents=True, exist_ok=True)

    (OUT / "metrics.json").write_text(
        json.dumps({
            "description": (
                "Fixed RGB, original actions, trained GRU "
                "and MotionHead, train-set initial-ball prior, "
                "oracle initial heading only"
            ),
            "max_fixed_latent_difference": latent_diff_max,
            "mean_initial_ball": mean_r0.tolist(),
            "model": metrics,
        }, indent=2) + "\n"
    )

    np.savez_compressed(
        OUT / "predictions.npz",
        prediction=predictions,
        target=target,
        error=errors,
        episode=test["episode"],
        segment=test["segment"],
        horizon=test["horizon"],
        motion=motions_all,
    )

    print("\nSaved:", OUT)


if __name__ == "__main__":
    main()
