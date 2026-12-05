"""Seen-probe evaluation with the team's own code (memorymaze_lewm.seen_probe), unchanged.

For every arm: extract latents with the team's extract_latents -> fit the team's Linear probe on
probe_train (selection on probe_val) -> evaluate probe_val and test. Views (pred / mem / concat) are
column slices of one extraction, so every view sees exactly the same rollouts."""
from __future__ import annotations

import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .common import log, progress, read_json, setup_repo, sha256, write_json

SPLITS = ['probe_train', 'probe_val', 'test']


def extract_arm(settings, adapter, arm, meta):
    """Team extraction, written atomically. Returns the directory with {split}.npz files."""
    from memorymaze_lewm import seen_probe as sp
    final = settings.out / 'eval' / arm / 'raw_extraction'
    if (final / 'provenance.json').exists():
        return final
    tmp = settings.out / 'eval' / arm / 'raw_extraction_tmp'
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    sp.extract_latents(adapter, str(settings.manifest), str(settings.splits), tmp, meta=meta)
    tmp.rename(final)
    log(f'{arm}: latents extracted in {time.time() - started:.0f}s')
    return final


def write_view(full_dir, view_dir, columns):
    """Copy an extraction keeping only some latent columns (same rows, labels and ids)."""
    view_dir = Path(view_dir)
    if (view_dir / 'provenance.json').exists():
        return view_dir
    tmp = view_dir.with_name(view_dir.name + '_tmp')
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    for split in SPLITS:
        with np.load(Path(full_dir) / f'{split}.npz', allow_pickle=False) as f:
            data = {k: f[k] for k in f.files}
        data['latent'] = np.ascontiguousarray(data['latent'][:, columns[0]:columns[1]])
        np.savez_compressed(tmp / f'{split}.npz', **data)
    provenance = read_json(Path(full_dir) / 'provenance.json')
    provenance['view_columns'] = list(columns)
    write_json(tmp / 'provenance.json', provenance)
    tmp.rename(view_dir)
    return view_dir


def _summary(metrics):
    ci = metrics['bootstrap']['ci95']
    return {'auroc_h0': metrics['curve']['0']['auroc'],
            'auroc_h1_3': metrics['mean_h1_3']['auroc'], 'auroc_h1_3_ci': ci.get('auroc_mean_h1_3'),
            'auroc_long': metrics['mean_h20_30_40_50']['auroc'], 'auroc_long_ci': ci.get('auroc_mean_long'),
            'auroc_h1_50': metrics['mean_h1_50']['auroc'], 'auroc_h1_50_ci': ci.get('auroc_mean_h1_50'),
            'bacc_long': metrics['mean_h20_30_40_50']['balanced_accuracy'],
            'bacc_h1_50': metrics['mean_h1_50']['balanced_accuracy'],
            'auroc_by_horizon': {h: v['auroc'] for h, v in metrics['table'].items()},
            'auroc_curve': [metrics['curve'][str(h)]['auroc'] for h in range(len(metrics['curve']))],
            'segments': metrics['segments']}


def probe_job(repo, latents_dir, out_dir, n_boot, threads, eval_test):
    """Runs in a worker process: the team's `seen_probe train` + `evaluate` flows."""
    import sys
    sys.dont_write_bytecode = True
    import torch
    torch.set_num_threads(int(threads))
    setup_repo(repo)
    from memorymaze_lewm import seen_probe as sp
    latents_dir, out_dir = Path(latents_dir), Path(out_dir)
    if (out_dir / 'summary.json').exists():
        return read_json(out_dir / 'summary.json')
    tmp = out_dir.with_name(out_dir.name + '_tmp')
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / 'probe').mkdir(parents=True)
    train, val = sp.load_rows(latents_dir / 'probe_train.npz'), sp.load_rows(latents_dir / 'probe_val.npz')
    if set(train['source_episode_id']) & set(val['source_episode_id']):
        raise ValueError('train/val episode leakage')
    started = time.time()
    probe = sp.fit_probe(train, val)
    sp.save_probe(tmp / 'probe' / 'probe.pt', probe)
    again = sp.load_probe(tmp / 'probe' / 'probe.pt')
    if not np.array_equal(sp.scores(probe, val['latent']), sp.scores(again, val['latent'])):
        raise RuntimeError('Probe reload mismatch')
    write_json(tmp / 'probe' / 'probe_config.json',
               {'config': probe['config'], 'selected_lambda': probe['lambda'], 'selected_epoch': probe['epoch'],
                'val_bce': probe['val_bce'], 'search': probe['search'], 'parameter_count': probe['parameter_count'],
                'probe_hash': sha256(tmp / 'probe' / 'probe.pt'),
                'latent_hashes': {s: sha256(latents_dir / f'{s}.npz') for s in ['probe_train', 'probe_val']}})
    summary = {'latent_dim': int(train['latent'].shape[1]), 'probe_parameters': probe['parameter_count'],
               'selected_lambda': probe['lambda'], 'selected_epoch': probe['epoch'], 'val_bce': probe['val_bce'],
               'val': _summary(sp.evaluate_split(val, again, 'probe_val', tmp / 'probe', n_boot))}
    if eval_test:
        (tmp / 'eval_test').mkdir()
        test = sp.load_rows(latents_dir / 'test.npz')
        summary['test'] = _summary(sp.evaluate_split(test, again, 'test', tmp / 'eval_test', n_boot))
    summary['seconds'] = time.time() - started
    write_json(tmp / 'summary.json', summary)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.rename(out_dir)
    return summary


def run_probes(settings, jobs):
    """jobs: list of (key, latents_dir, out_dir). Runs the CPU probe fits in parallel processes."""
    cfg = settings.cfg['eval']
    pending = [j for j in jobs if not (Path(j[2]) / 'summary.json').exists()]
    results = {j[0]: read_json(Path(j[2]) / 'summary.json') for j in jobs if j not in pending}
    workers = max(1, min(int(cfg['probe_workers']), len(pending)))
    args = (str(settings.repo),)
    tail = (int(cfg['n_boot']), int(cfg['threads_per_worker']), bool(cfg['eval_test']))
    if pending:
        log(f'probe: {len(pending)} fits with {workers} worker process(es)')
    if workers <= 1:
        for key, latents, out in pending:
            results[key] = probe_job(*args, str(latents), str(out), *tail)
            log(f'probe done: {key}')
    else:
        import multiprocessing
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = {pool.submit(probe_job, *args, str(latents), str(out), *tail): key for key, latents, out in pending}
            for n, future in enumerate(as_completed(futures), 1):
                key = futures[future]
                results[key] = future.result()
                log(f'probe done: {key} ({n}/{len(pending)})')
                progress(settings, f'probe {n}/{len(pending)}')
    return results


def evaluate_arms(settings, arms):
    """arms: list of dicts {name, adapter (callable -> adapter), views: {view: (col_begin, col_end)}, meta}."""
    jobs = []
    for arm in arms:
        views = arm['views']
        root = settings.out / 'eval' / arm['name']
        needed = [v for v in views if not (root / v / 'summary.json').exists()
                  and not (root / f'latents_{v}' / 'provenance.json').exists()]
        if needed:
            full = extract_arm(settings, arm['adapter'](), arm['name'], arm.get('meta', {}))
            for view in needed:
                write_view(full, root / f'latents_{view}', views[view])
            shutil.rmtree(full)  # the view folders hold everything; avoid keeping a second copy
        for view in views:
            jobs.append((f'{arm["name"]}/{view}', settings.out / 'eval' / arm['name'] / f'latents_{view}',
                         settings.out / 'eval' / arm['name'] / view))
    results = run_probes(settings, jobs)
    collect(settings)
    return results


def collect(settings):
    table = {}
    for path in sorted((settings.out / 'eval').glob('*/*/summary.json')):
        table[f'{path.parent.parent.name}/{path.parent.name}'] = read_json(path)
    write_json(settings.out / 'results' / 'arms.json', table)
    return table
