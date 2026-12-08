import json
from pathlib import Path

import numpy as np

from memorymaze_lewm.probe import predict
from memorymaze_lewm.evaluate import episode_metrics


ORIGINAL = "runs/rlewm_belief_motion_10step_rollout/test.npz"
FIXED = "runs/ego10_visual_fixed_rollout_v1/test.npz"
PROBE = "runs/rlewm_belief_motion_10step_probe/probe.npz"
OUT = Path("runs/ego10_visual_fixed_comparison_v1")

HORIZONS = [0, 1, 5, 10, 20, 30, 40, 50]


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k].copy() for k in f.files}


def ordered(data):
    order = np.lexsort(
        (data["horizon"], data["segment"])
    )
    return {k: v[order] for k, v in data.items()}


def bootstrap(a, b, episodes, horizons, h):
    mask = horizons == h
    differences = []

    for episode in np.unique(episodes[mask]):
        selection = mask & (episodes == episode)
        differences.append(
            float((b[selection] - a[selection]).mean())
        )

    differences = np.asarray(differences)
    rng = np.random.default_rng(42 + h)

    samples = differences[
        rng.integers(
            len(differences),
            size=(5000, len(differences)),
        )
    ].mean(axis=1)

    return np.quantile(samples, [0.025, 0.975])


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(OUT)

    original = ordered(load(ORIGINAL))
    fixed = ordered(load(FIXED))
    probe = load(PROBE)

    for key in [
        "episode",
        "segment",
        "horizon",
        "source_step",
        "object_id",
    ]:
        if not np.array_equal(
            original[key], fixed[key]
        ):
            raise ValueError(f"Alignment error: {key}")

    if not np.allclose(
        original["target"], fixed["target"]
    ):
        raise ValueError("Ground-truth mismatch")

    pred_original = predict(
        probe, original["latent"]
    )

    pred_fixed = predict(
        probe, fixed["latent"]
    )

    target = original["target"]

    err_original = np.linalg.norm(
        pred_original - target, axis=1
    )
    err_fixed = np.linalg.norm(
        pred_fixed - target, axis=1
    )

    horizons = original["horizon"]
    episodes = original["episode"]

    m_original = episode_metrics(
        err_original, episodes, horizons
    )

    m_fixed = episode_metrics(
        err_fixed, episodes, horizons
    )

    print("\n===== EGO VISUAL-FIXED ABLATION =====")
    print(
        f"{'H':<7}"
        f"{'Original':>12}"
        f"{'Visual-fixed':>15}"
        f"{'Delta':>12}"
        f"{'95% CI':>26}"
    )

    result = {}

    for h in HORIZONS:
        a = m_original[str(h)]["mean_l2"]
        b = m_fixed[str(h)]["mean_l2"]
        lo, hi = bootstrap(
            err_original,
            err_fixed,
            episodes,
            horizons,
            h,
        )

        print(
            f"H{h:<6}"
            f"{a:>12.4f}"
            f"{b:>15.4f}"
            f"{b-a:>+12.4f}"
            f"  [{lo:+.4f}, {hi:+.4f}]"
        )

        result[str(h)] = {
            "original": a,
            "visual_fixed": b,
            "delta": b - a,
            "ci95": [float(lo), float(hi)],
        }

    # All segments should have the same visual input at H0.
    h0 = fixed["latent"][horizons == 0]

    max_h0_difference = float(
        np.max(
            np.linalg.norm(
                h0 - h0[:1],
                axis=1,
            )
        )
    )

    print(
        "\nVisual-fixed H0 max latent difference:",
        max_h0_difference,
    )

    if max_h0_difference > 1e-4:
        raise ValueError(
            "H0 visual inputs are not identical"
        )

    OUT.mkdir(parents=True, exist_ok=True)

    (OUT / "metrics.json").write_text(
        json.dumps({
            "description": (
                "Fixed identical reference RGB across "
                "all episodes, original actions, "
                "original Ego checkpoint and probe"
            ),
            "h0_max_latent_difference": max_h0_difference,
            "model": result,
        }, indent=2) + "\n"
    )

    np.savez_compressed(
        OUT / "predictions.npz",
        episode=episodes,
        segment=original["segment"],
        horizon=horizons,
        original_prediction=pred_original,
        fixed_prediction=pred_fixed,
        target=target,
        original_error=err_original,
        fixed_error=err_fixed,
    )

    print("\nSaved:", OUT)


if __name__ == "__main__":
    main()
