"""Checks everything the stages depend on before any long job starts."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np

from .common import load_baseline, log, read_json, resolve_device, setup_repo, write_json


def run(settings):
    import torch
    report = {'python': sys.version.split()[0], 'torch': torch.__version__}
    problems = []
    device = resolve_device(settings.device)
    if device.startswith('cuda'):
        index = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(index)
        report['gpu'] = {'name': props.name, 'memory_gb': round(props.total_memory / 2 ** 30, 1)}
    for label, path in [('LEWM_REPO', settings.repo), ('LEWM_SPLITS', settings.splits),
                        ('LEWM_MANIFEST', settings.manifest), ('LEWM_BASELINE_CKPT', settings.baseline)]:
        if not Path(path).exists():
            problems.append(f'{label} 경로가 없습니다: {path}')
    if problems:
        raise SystemExit('\n'.join(problems))
    setup_repo(settings.repo)
    try:
        from memorymaze_lewm import seen_probe as sp
    except ImportError as exc:
        raise SystemExit('현재 레포 checkout 에 memorymaze_lewm/seen_probe.py 가 없습니다. '
                         f'seen-probe 가 들어 있는 브랜치(main)를 checkout 하세요. ({exc})')
    for attr in ['extract_latents', 'fit_probe', 'evaluate_split', 'load_rows', 'save_probe', 'load_probe',
                 'scores', 'validate_manifest', 'window_ok']:
        if not hasattr(sp, attr):
            problems.append(f'seen_probe.{attr} 가 없습니다 (레포 버전이 다름).')
    from memorymaze_lewm.data import load_episode
    from memorymaze_lewm.model import LeWMAdapter

    splits = read_json(settings.splits)['splits']
    need = ['model_train', 'model_val', 'probe_train', 'probe_val', 'test']
    missing_split = [s for s in need if s not in splits or not splits[s]]
    if missing_split:
        problems.append(f'splits.json 에 다음 split 이 없습니다: {missing_split}')
    else:
        absent = [p for s in need for p in splits[s] if not Path(p).exists()]
        if absent:
            problems.append(f'splits.json 의 에피소드 파일 {len(absent)}개가 없습니다 (예: {absent[0]}). '
                            '서버를 옮겼다면 `python -m memorymaze_lewm prepare` 로 splits.json 을 다시 만드세요.')
        report['episodes'] = {s: len(splits[s]) for s in need}
    if problems:
        raise SystemExit('\n'.join(problems))

    records = read_json(settings.manifest)['segments']
    sp.validate_manifest(records, splits)
    counts = {}
    for r in records:
        counts.setdefault(r['split'], [0, 0])[int(r['seen_label'])] += 1
    report['manifest_segments'] = {k: {'negative': v[0], 'positive': v[1]} for k, v in counts.items()}
    for split in sp.SPLITS:
        if min(counts.get(split, [0, 0])) == 0:
            problems.append(f'manifest 의 {split} 에 양성 또는 음성 구간이 없습니다.')

    horizon = max(int(settings.cfg['horizon']), int(settings.cfg['stage3a']['horizon']), int(settings.cfg['stage3b']['horizon']))
    first = load_episode(splits['model_train'][0])
    for key in ('reset', 'terminal'):
        if key not in first:
            problems.append(f'에피소드에 {key} 배열이 없습니다.')
    report['episode_frames'] = int(len(first['image']))
    if len(first['image']) < 3 + horizon:
        problems.append(f'에피소드 길이({len(first["image"])})가 3+horizon({3 + horizon})보다 짧습니다.')
    if problems:
        raise SystemExit('\n'.join(problems))

    base, run_cfg, stats, model_config, info = load_baseline(settings.baseline, device)
    report['baseline'] = {**info, 'image_size': run_cfg['image_size'],
                          'parameters': sum(p.numel() for p in base.parameters()),
                          'factory': model_config.get('_model_factory', 'memorymaze_lewm.model:create_model')}

    # our rollout (no memory) must reproduce the team's adapter exactly
    from .adapter import MemoryAdapter
    from .memory import MemoryWorldModel
    paths = {Path(p).name: p for s in sp.SPLITS for p in splits[s]}
    seg = records[0]
    d = load_episode(paths[seg['episode_file']])
    o = seg['origin']
    images = d['image'][o - 2:o + 1]
    past = d['action'][o - 1:o + 1].astype(np.float32)
    future = d['action'][o + 1:o + 51].astype(np.float32)
    theirs = LeWMAdapter(base, run_cfg, stats)
    ours = MemoryAdapter(MemoryWorldModel(base, None, False), run_cfg, stats, device, 'pred')
    gap = max(float(np.abs(theirs.initial_latent(images) - ours.initial_latent(images)).max()),
              float(np.abs(theirs.rollout(images, past, future) - ours.rollout(images, past, future)).max()))
    report['rollout_equivalence_max_abs_diff'] = gap
    report['latent_dim'] = int(theirs.initial_latent(images).shape[0])
    if not gap < 1e-4:
        raise SystemExit(f'우리 rollout 이 팀 adapter 와 다릅니다 (max abs diff {gap}). 레포 버전을 확인하세요.')

    frames = sum(report['episodes'][s] for s in ['model_train', 'model_val']) * report['episode_frames']
    cache_gb = frames * report['latent_dim'] * 4 / 2 ** 30
    free_gb = shutil.disk_usage(settings.out).free / 2 ** 30
    report['disk'] = {'free_gb': round(free_gb, 1), 'cache_estimate_gb': round(cache_gb, 2),
                      'total_estimate_gb': round(cache_gb + 12, 1)}
    if free_gb < cache_gb + 12:
        log(f'WARNING: LEWM_OUT 의 여유 공간이 {free_gb:.1f}GB 입니다 (예상 필요량 약 {cache_gb + 12:.0f}GB).')
    write_json(settings.out / 'status' / 'preflight.json', report)
    log('preflight OK:', report)
    return base, run_cfg, stats, model_config, report
