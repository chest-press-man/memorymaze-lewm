#!/usr/bin/env python3
"""Rebuild share-safe Position Loss evidence from completed cluster experiments.

This script NEVER trains a model and NEVER edits the original experiment directories.
It refuses unequal episode/target/horizon cohorts and mismatched saved metrics.
"""
from pathlib import Path
import csv
import json
import hashlib
import os
import re

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get('POSITION_RESULTS_ROOT', str(ROOT.parent / 'position-results'))).expanduser()
EXP = {
    '03_control_position': WORK / 'control-full-001',
    '04_dense_b_position': WORK / 'full-001',
}
EXPECTED_CHECKPOINTS = {
    '03_control_position': '4f1fc777e950cd30429fb25ea5fb9c445fdb9b9444d502ecdde3c623be7e40f2',
    '04_dense_b_position': '59559540b12dc949322169ca6701284fb86dc6567f9aa83bfb8941a0a42a2399',
}
VJEPA = ROOT / 'docs' / 'vjepa-seed42-paired-comparison.json'
RES = ROOT / 'results'
FIG = ROOT / 'figures'


def load_json(path):
    if not path.is_file():
        raise FileNotFoundError(f'Missing source: {path}')
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def redact_paths(obj):
    """Remove private machine paths in committed copies; original data stays untouched."""
    if isinstance(obj, dict):
        return {k: redact_paths(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact_paths(v) for v in obj]
    if isinstance(obj, str):
        if re.search(r'(?:/home/|/mnt/|/Users/|[A-Za-z]:\\Users\\)', obj):
            return '[local path omitted; original source stored outside repository]'
    return obj


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    names = list(EXP)
    source, arrays, raw_sources = {}, {}, {}
    for name, folder in EXP.items():
        paths = {
            'metrics': folder / 'probe' / 'metrics.json',
            'training': folder / 'train' / 'training_summary.json',
            'provenance': folder / 'latents' / 'provenance.json',
            'observed': folder / 'observed_diagnostic' / 'metrics.json',
        }
        source[name] = {kind: load_json(path) for kind, path in paths.items()}
        raw_sources[name] = {kind: sha(path) for kind, path in paths.items()}
        pred_path = folder / 'probe' / 'predictions.npz'
        if not pred_path.is_file():
            raise FileNotFoundError(f'Missing source: {pred_path}')
        raw_sources[name]['predictions'] = sha(pred_path)
        with np.load(pred_path, allow_pickle=False) as data:
            arrays[name] = {key: data[key] for key in data.files}
        if source[name]['provenance']['checkpoint_hash'] != EXPECTED_CHECKPOINTS[name]:
            raise ValueError(f'Unexpected inference checkpoint hash: {name}')
        summary = source[name]['training']
        if not summary['completed'] or summary['updates'] != 10000:
            raise ValueError(f'Full 10k training not complete: {name}')
        if len(source[name]['metrics']['model']) != 51:
            raise ValueError(f'Missing horizon metrics 0..50: {name}')

    a, b = [arrays[name] for name in names]
    for key in ('episode', 'segment', 'horizon', 'target', 'visibility',
                'source_step', 'review_status', 'object_id'):
        if not np.array_equal(a[key], b[key]):
            raise ValueError(f'Experiment 03/04 data mismatch: {key}')
    if source[names[0]]['provenance']['segments_hash'] != source[names[1]]['provenance']['segments_hash']:
        raise ValueError('Experiment data segment hash mismatch')
    for name, arr in arrays.items():
        err = np.linalg.norm(arr['prediction'] - arr['target'], axis=1)
        if not np.allclose(err, arr['error'], rtol=0, atol=1e-8):
            raise ValueError(f'Incorrect saved prediction error: {name}')
        for step in range(51):
            mask = arr['horizon'] == step
            if mask.sum() != 156:
                raise ValueError(f'Incorrect per-horizon test count for {name} at {step}: {mask.sum()}')
            actual = arr['error'][mask].mean()
            expected = source[name]['metrics']['model'][str(step)]['mean_l2']
            if not np.isclose(actual, expected, rtol=0, atol=1e-8):
                raise ValueError(f'Metric mismatch: {name}, horizon {step}')

    unique_episodes = np.unique(a['episode'])
    if len(unique_episodes) != 156:
        raise ValueError(f'Unexpected test episode count: {len(unique_episodes)}')
    diff = np.empty((156, 51), dtype=float)
    for i, ep in enumerate(unique_episodes):
        mask = a['episode'] == ep
        horizons = a['horizon'][mask].astype(int)
        if sorted(horizons.tolist()) != list(range(51)):
            raise ValueError(f'Incomplete horizons for episode {ep}')
        diff[i, horizons] = b['error'][mask] - a['error'][mask]

    vjepa = load_json(VJEPA)
    windows = [('future_1_50', 1, 50), ('late_20_50', 20, 50), ('step50', 50, 50)]
    methods = ['01_control', '02_dense_b', *names]
    means = {
        '01_control': [vjepa['b'][key]['control_l2'] for key, _, _ in windows],
        '02_dense_b': [vjepa['b'][key]['candidate_l2'] for key, _, _ in windows],
    }
    for name in names:
        means[name] = [float(np.mean([source[name]['metrics']['model'][str(t)]['mean_l2']
                                      for t in range(start, end + 1)]))
                       for _, start, end in windows]

    rng = np.random.default_rng(42)
    draws = rng.integers(0, 156, size=(20000, 156))
    paired = {
        'definition': '04 Dense B + Position minus 03 Control + Position (negative favors 04)',
        'warning': 'This comparison is the Dense B effect WITH Position Loss; it does not isolate Position Loss itself.',
        'unit': 'grid cells', 'bootstrap': 'paired by episode, percentile CI',
        'replicates': 20000, 'seed': 42, 'episodes': 156, 'windows': {},
    }
    for key, start, end in windows:
        d = diff[:, start:end + 1].mean(axis=1)
        ci = np.quantile(d[draws].mean(axis=1), [0.025, 0.975])
        paired['windows'][key] = {
            'mean_difference': float(d.mean()), 'bootstrap_95_ci': ci.tolist(),
            'episodes_04_better': int((d < 0).sum()),
            'episodes_03_better': int((d > 0).sum()),
        }

    # All validation above completes before share outputs are written.
    for folder in [RES / 'source', RES / 'comparison', FIG]:
        folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        for kind, value in source[name].items():
            write_json(RES / 'source' / f'{name}_{kind}.json', redact_paths(value))
    write_json(RES / 'source' / 'vjepa_original_comparison.json', redact_paths(vjepa))
    with (RES / 'comparison' / 'four_methods_summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['method', 'mean_1_50', 'mean_20_50', 'step_50', 'source'])
        for name in methods:
            writer.writerow([name, *means[name],
                             'teammate_seed42_aggregate' if name in methods[:2] else 'position_probe_metrics_verified'])
    with (RES / 'comparison' / 'position_horizon_curves.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['step', 'control_position', 'dense_b_position', 'dense_minus_control'])
        for step in range(51):
            x, y = [source[name]['metrics']['model'][str(step)]['mean_l2'] for name in names]
            writer.writerow([step, x, y, y - x])
    write_json(RES / 'comparison' / 'position_paired_bootstrap.json', paired)
    observed = {
        'note': 'Separately fitted observed-latent Ridge Probe; not directly comparable to open-loop Probe.',
        'methods': {name: {
            'test_mean_l2': source[name]['observed']['test_mean_l2'],
            'selected_lambda': source[name]['observed']['selected_lambda'],
        } for name in names},
    }
    write_json(RES / 'comparison' / 'observed_diagnostic_summary.json', observed)

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for name, style in zip(names, ['-', '--']):
        ax.plot(range(51), [source[name]['metrics']['model'][str(t)]['mean_l2']
                            for t in range(51)], style, linewidth=2, label=name)
    ax.set(xlabel='Open-loop horizon (step)', ylabel='Mean L2 error (grid cells)',
           title='Position prediction: Control+Position vs Dense B+Position',
           xlim=(0, 50), ylim=(0, None))
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / 'position_error_curve_03_04.png', dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    xs = np.arange(3)
    for i, name in enumerate(methods):
        ax.bar(xs + (i - 1.5) * 0.19, means[name], width=0.19, label=name)
    ax.set_xticks(xs, ['Mean steps 1–50', 'Mean steps 20–50', 'Step 50'])
    ax.set(ylabel='Mean L2 error (grid cells)', title='Four-method comparison', ylim=(0, 5))
    ax.grid(axis='y', alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / 'four_methods_comparison.png', dpi=180)
    plt.close(fig)

    manifest = {
        'input_groups': {name: {
            'experiment_folder': EXP[name].name,
            'inference_checkpoint_sha256': EXPECTED_CHECKPOINTS[name],
            'original_input_sha256': raw_sources[name],
        } for name in names},
        'prior_results': 'docs/vjepa-seed42-paired-comparison.json',
        'prior_results_sha256': sha(VJEPA),
        'notes': [
            '01/02 are teammate-reported aggregates, not recreated from episode predictions.',
            '03/04 were checked against 156 matched episodes, 51 horizons, original metrics and prediction errors.',
            'All committed result JSON files have local machine paths redacted.',
            'Actual original checkpoint weights and NPZ predictions are not distributed.',
            'Only 03 vs 04 has a recomputed paired CI in this output, not 01 vs 03 or 02 vs 04.',
        ],
        'generated_sha256': {},
    }
    for path in sorted(list(RES.rglob('*')) + list(FIG.rglob('*'))):
        if path.is_file() and path.name != 'SOURCE_MANIFEST.json':
            manifest['generated_sha256'][str(path.relative_to(ROOT))] = sha(path)
    write_json(RES / 'SOURCE_MANIFEST.json', manifest)
    print('RESULT_GENERATION_OK')
    print('Four-method mean L2 (1-50, 20-50, 50):', json.dumps(means))
    print('Paired 04-03:', json.dumps(paired['windows']))


if __name__ == '__main__':
    main()
