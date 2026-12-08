import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HORIZONS = (0, 10, 20, 30, 50)


def main():
    parser = argparse.ArgumentParser(description='Compare H0-H50 latent distributions using matched test segments.')
    parser.add_argument('--source', default='runs/ego_clear_sighting_t30_v1/test_predictions.npz')
    parser.add_argument('--out', default='runs/ego_latent_across_horizons_v1')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with np.load(args.source) as data:
        needed = {'latent', 'horizon', 'episode', 'segment'}
        missing = needed - set(data.files)
        if missing:
            raise KeyError(f'Missing NPZ arrays: {sorted(missing)}')
        z = np.asarray(data['latent'], dtype=np.float64)
        h = np.asarray(data['horizon'], dtype=int)
        episode = data['episode'].astype(str)
        segment = data['segment'].astype(str)

    if z.ndim != 2 or len(z) != len(h) or not np.isfinite(z).all():
        raise ValueError('Latent array must be finite, 2D, and aligned with horizon array')

    # Match rows across horizons by a unique, explicit (episode, segment) key.
    keys_by_h = {}
    for horizon in HORIZONS:
        indices = np.flatnonzero(h == horizon)
        mapping = {}
        for idx in indices:
            key = (episode[idx], segment[idx])
            if key in mapping:
                raise ValueError(f'Duplicate segment key at H{horizon}: {key}')
            mapping[key] = idx
        keys_by_h[horizon] = mapping

    common = sorted(set.intersection(*(set(m) for m in keys_by_h.values())))
    if not common:
        raise ValueError('No matched segments across horizons')
    if any(len(keys_by_h[k]) != len(common) for k in HORIZONS):
        print('WARNING: not every segment is present at every horizon; comparing matched intersection only')

    matrices = {}
    for horizon in HORIZONS:
        matrices[horizon] = z[[keys_by_h[horizon][key] for key in common]]

    eps = np.asarray([key[0] for key in common])
    n = len(common)
    ii, jj = np.triu_indices(n, k=1)
    cross_episode_mask = eps[ii] != eps[jj]
    same_episode_mask = ~cross_episode_mask
    results = []
    dist_arrays = {}

    # Original scale matters: do not standardize each horizon separately.
    for horizon in HORIZONS:
        x = matrices[horizon]
        centered = x - x.mean(axis=0, keepdims=True)
        s = np.linalg.svd(centered, compute_uv=False)
        eigenvalues = s ** 2 / max(n - 1, 1)
        total_variance = float(np.sum(eigenvalues))
        ratios = eigenvalues / total_variance if total_variance > 0 else np.zeros_like(eigenvalues)
        norms = np.linalg.norm(x, axis=1)
        dists = np.linalg.norm(x[ii] - x[jj], axis=1)
        dist_arrays[horizon] = dists
        results.append({
            'horizon': horizon,
            'rows': n,
            'episodes': len(np.unique(eps)),
            'latent_dim': x.shape[1],
            'norm_mean': float(norms.mean()),
            'norm_std': float(norms.std()),
            'mean_dim_std': float(x.std(axis=0).mean()),
            'total_variance': total_variance,
            'pairwise_mean': float(dists.mean()),
            'different_episode_dist_mean': float(dists[cross_episode_mask].mean()),
            'same_episode_dist_mean': float(dists[same_episode_mask].mean()) if same_episode_mask.any() else float('nan'),
            'pca_top1': float(ratios[0]),
            'pca_top2': float(ratios[:2].sum()),
            'pca_top10': float(ratios[:10].sum()),
        })

    print(f'Source: {args.source}')
    print(f'Matched segments: {n}; Episodes: {len(np.unique(eps))}; Latent dim: {z.shape[1]}')
    print('All variance and distances are calculated on the RAW latent scale (no per-horizon normalization).')
    print('\nH  | norm_mean | total_var | diff_ep_dist | same_ep_dist | PCA2% | PCA10%')
    for r in results:
        print(f"{r['horizon']:>2} | {r['norm_mean']:>9.4f} | {r['total_variance']:>9.5f} | {r['different_episode_dist_mean']:>12.4f} | {r['same_episode_dist_mean']:>12.4f} | {100*r['pca_top2']:>5.1f} | {100*r['pca_top10']:>6.1f}")

    print('\nMatched segment cosine similarity vs H0 (higher = direction more similar):')
    for horizon in HORIZONS[1:]:
        a = matrices[0]
        b = matrices[horizon]
        denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        cosine = np.divide(np.sum(a * b, axis=1), denom, out=np.full(n, np.nan), where=denom > 0)
        print(f'H{horizon}: mean cosine {np.nanmean(cosine):.4f}, median cosine {np.nanmedian(cosine):.4f}')

    with (out / 'horizon_stats.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    horizons = [r['horizon'] for r in results]
    plots = [
        ('total_variance', 'Total latent variance (trace of covariance)', 'total_variance.png'),
        ('different_episode_dist_mean', 'Mean H-to-H latent distance between different episodes', 'cross_episode_distance.png'),
        ('norm_mean', 'Mean latent vector norm', 'latent_norm.png'),
        ('pca_top2', 'Top-2 PCA explained variance ratio', 'pca_top2.png'),
    ]
    for key, title, filename in plots:
        values = [r[key] for r in results]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(horizons, values, marker='o')
        ax.set_xlabel('Rollout horizon')
        ax.set_ylabel(key)
        ax.set_title(title)
        ax.set_xticks(horizons)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(out / filename, dpi=160)
        plt.close(fig)

    # Pooled PCA provides a COMMON coordinate system for all horizons.
    combined = np.concatenate([matrices[hh] for hh in HORIZONS], axis=0)
    mu = combined.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(combined - mu, full_matrices=False)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for horizon in HORIZONS:
        points = (matrices[horizon] - mu) @ vh[:2].T
        ax.scatter(points[:, 0], points[:, 1], s=8, alpha=0.28, label=f'H{horizon}')
        ax.scatter(points[:, 0].mean(), points[:, 1].mean(), marker='x', s=60)
    ax.set_xlabel('Pooled PC1')
    ax.set_ylabel('Pooled PC2')
    ax.set_title('All horizons in the SAME PCA coordinate system')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'pooled_pca_all_horizons.png', dpi=170)
    plt.close(fig)

    print('\nFiles saved in:', out)
    print('Interpretation note: rising distances = increasing spread; falling distances = convergence.')
    print('Neither result alone establishes presence/absence of ball memory. Compare matched Seen vs Masked next.')


if __name__ == '__main__':
    main()
