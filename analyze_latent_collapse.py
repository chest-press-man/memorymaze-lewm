import json
from pathlib import Path

import numpy as np


MODELS = {
    "LeWM": {
        "original": "runs/lewm_baseline_rollout/test.npz",
        "masked": "runs/lewm_ball_masked_v2/test.npz",
    },
    "Ego-10": {
        "original": "runs/rlewm_belief_motion_10step_rollout/test.npz",
        "masked": "runs/ego10_ball_masked_v2/test.npz",
    },
}

ACCEPTED = Path(
    "runs/ball_mask_review_v3/accepted_candidates.json"
)

OUTPUT = Path("runs/latent_collapse_analysis.json")
HORIZONS = [0, 1, 5, 10, 20, 30, 40, 50]


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k].copy() for k in f.files}


def select_and_sort(data, accepted):
    keep = np.isin(data["segment"], list(accepted))

    data = {
        k: v[keep]
        for k, v in data.items()
    }

    order = np.lexsort(
        (data["horizon"], data["segment"])
    )

    return {
        k: v[order]
        for k, v in data.items()
    }


def check_alignment(a, b):
    for key in [
        "episode",
        "segment",
        "horizon",
        "source_step",
        "object_id",
    ]:
        if not np.array_equal(a[key], b[key]):
            raise ValueError(f"Alignment mismatch: {key}")

    if not np.allclose(a["target"], b["target"]):
        raise ValueError("Ground truth differs")


def between_metrics(z):
    z = z.astype(np.float64)
    n = len(z)

    if n < 2:
        raise ValueError("Need at least 2 segments")

    # All unordered pairs of different segments.
    norms_sq = np.sum(z * z, axis=1)
    gram = z @ z.T

    dist_sq = np.maximum(
        norms_sq[:, None]
        + norms_sq[None, :]
        - 2 * gram,
        0,
    )

    i, j = np.triu_indices(n, k=1)
    distances = np.sqrt(dist_sq[i, j])

    norms = np.sqrt(norms_sq)
    denominator = norms[i] * norms[j]

    cosines = np.full(len(i), np.nan)
    valid = denominator > 1e-12
    cosines[valid] = np.clip(
        gram[i[valid], j[valid]]
        / denominator[valid],
        -1,
        1,
    )

    centered = z - z.mean(axis=0)

    return {
        "n_segments": int(n),
        "between_mean_l2": float(distances.mean()),
        "between_median_l2": float(
            np.median(distances)
        ),
        "between_mean_cosine": (
            float(np.nanmean(cosines))
            if np.any(valid) else None
        ),
        "latent_norm_mean": float(norms.mean()),
        "latent_norm_std": float(norms.std()),
        "centered_rms": float(
            np.sqrt(np.mean(
                np.sum(centered ** 2, axis=1)
            ))
        ),
        "near_zero_norm_fraction": float(
            np.mean(norms <= 1e-12)
        ),
    }


def paired_metrics(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)

    difference = np.linalg.norm(a - b, axis=1)

    norm_a = np.linalg.norm(a, axis=1)
    norm_b = np.linalg.norm(b, axis=1)

    denom = norm_a * norm_b

    cos = np.full(len(a), np.nan)
    valid = denom > 1e-12

    cos[valid] = np.clip(
        np.sum(a[valid] * b[valid], axis=1)
        / denom[valid],
        -1,
        1,
    )

    return {
        "paired_mean_l2": float(difference.mean()),
        "paired_median_l2": float(
            np.median(difference)
        ),
        "paired_mean_cosine": (
            float(np.nanmean(cos))
            if np.any(valid) else None
        ),
    }


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)

    accepted_list = json.loads(ACCEPTED.read_text())
    accepted = set(accepted_list)

    if len(accepted) != 129:
        raise ValueError(
            f"Expected 129 accepted segments, got {len(accepted)}"
        )

    results = {}
    references = {}

    for name, paths in MODELS.items():
        original = select_and_sort(
            load(paths["original"]), accepted
        )
        masked = select_and_sort(
            load(paths["masked"]), accepted
        )

        check_alignment(original, masked)

        if len(original["segment"]) != len(accepted) * 51:
            raise ValueError(
                f"{name}: unexpected sample count"
            )

        for seg in accepted:
            ix = original["segment"] == seg
            if sorted(
                original["horizon"][ix].tolist()
            ) != list(range(51)):
                raise ValueError(
                    f"{name}: incomplete horizon for {seg}"
                )

        references[name] = (original, masked)
        results[name] = {}

        print(f"\n===== {name} =====")
        print(
            f"{'H':<6}"
            f"{'Paired L2':>12}"
            f"{'Between L2':>14}"
            f"{'Between Cos':>14}"
            f"{'Norm':>12}"
            f"{'Ratio':>10}",
            flush=True,
        )

        for h in HORIZONS:
            idx = original["horizon"] == h

            a = original["latent"][idx]
            b = masked["latent"][idx]

            paired = paired_metrics(a, b)
            between = between_metrics(a)

            ratio = (
                paired["paired_mean_l2"]
                / between["between_mean_l2"]
                if between["between_mean_l2"] > 0
                else None
            )

            result = {
                **paired,
                **between,
                "paired_to_between_ratio": ratio,
            }

            results[name][str(h)] = result

            print(
                f"H{h:<5}"
                f"{paired['paired_mean_l2']:>12.4f}"
                f"{between['between_mean_l2']:>14.4f}"
                f"{between['between_mean_cosine']:>14.4f}"
                f"{between['latent_norm_mean']:>12.4f}"
                f"{ratio:>10.4f}",
                flush=True,
            )

    for condition_index, condition in [
        (0, "original"),
        (1, "masked"),
    ]:
        check_alignment(
            references["LeWM"][condition_index],
            references["Ego-10"][condition_index],
        )

    print("\n===== H50 SUMMARY =====")

    for name in MODELS:
        r = results[name]["50"]

        print(
            f"{name}: "
            f"paired={r['paired_mean_l2']:.6f}, "
            f"between={r['between_mean_l2']:.6f}, "
            f"ratio={r['paired_to_between_ratio']:.6f}",
            flush=True,
        )

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT.write_text(
        json.dumps({
            "experiment": "latent_diversity_original_masked",
            "segments": len(accepted),
            "between_definition": (
                "mean L2 over distinct test segments "
                "at the same horizon"
            ),
            "paired_definition": (
                "original vs masked latent L2 "
                "for the same segment"
            ),
            "results": results,
        }, indent=2) + "\n"
    )

    print("\nSaved:", OUTPUT, flush=True)


if __name__ == "__main__":
    main()
