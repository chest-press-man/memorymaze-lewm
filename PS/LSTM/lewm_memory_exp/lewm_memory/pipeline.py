"""Stage runner.  python -m lewm_memory.pipeline --stage {preflight,0,1,2,3a,3b,all,report}

Every step writes a done-marker, so re-running a stage continues where it stopped."""
from __future__ import annotations

import argparse
import os
import signal
import sys
import traceback

import numpy as np

from .common import Settings, Steps, load_baseline, log, read_json, set_status, setup_repo, sha256, write_json

STAGES = ['0', '1', '2', '3a', '3b', '3c', '3d']
S1_MAIN, S2_MAIN = 's1_lstm_rev', 's2_lstm_inj_ms_rev'


class GateStop(Exception):
    pass


class Stopped(BaseException):
    """Raised by the SIGTERM handler (bash stop.sh) so that the status file records the stop."""


# ----------------------------------------------------------------------------- arms
def model_arm(settings, name, views, models_dir=None):
    """views: subset of ('pred','mem','concat'); the checkpoint decides the column layout."""
    import torch
    from .adapter import MemoryAdapter, unpack_checkpoint
    path = (models_dir or settings.out / 'models') / f'{name}.pt'
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    dim = len(ckpt['latent_norm']['mean'])
    has_memory = ckpt['memory']['kind'] != 'none'
    layout = {'pred': (0, dim), 'mem': (dim, None), 'concat': (0, None)} if has_memory else {'pred': (0, None)}

    def make():
        wm, config, stats = unpack_checkpoint(ckpt, settings.device)
        return MemoryAdapter(wm, config, stats, settings.device, 'concat')

    return {'name': name, 'adapter': make, 'views': {v: layout[v] for v in views if v in layout},
            'meta': {'checkpoint': str(path), 'model': name, 'memory': ckpt['memory']['kind'],
                     'memory_cfg': ckpt['memory']['cfg'], 'inject': ckpt['memory']['inject'],
                     'initial_feature': ckpt['memory'].get('initial_feature', 'cls'),
                     'parameters': ckpt['meta'].get('parameters')}}


def gate_file(settings):
    return settings.out / 'results' / 'gates.json'


def save_gate(settings, key, value):
    path = gate_file(settings)
    gates = read_json(path) if path.exists() else {}
    gates[key] = value
    write_json(path, gates)
    log(f'gate {key}:', value)
    return value


def arm_metric(settings, key, split='val', field='auroc_long'):
    table = read_json(settings.out / 'results' / 'arms.json')
    return table[key][split][field]


def require(steps, name, hint):
    if not steps.done(name):
        raise SystemExit(f'{hint} 이(가) 아직 끝나지 않았습니다. 먼저 그 단계를 실행하세요.')


# ----------------------------------------------------------------------------- stage 0
def baseline_arms(settings, base, run_cfg, stats):
    from .adapter import ConstantAdapter
    from memorymaze_lewm.model import LeWMAdapter
    device = settings.device
    arms = [{'name': 's0_baseline', 'adapter': lambda: LeWMAdapter(base, run_cfg, stats), 'views': {'pred': (0, None)},
             'meta': {'model': 'baseline', 'checkpoint': str(settings.baseline)}}]
    for feature in ['copy3', 'patchmean', 'patchmax']:
        arms.append({'name': f's0_{feature}', 'views': {'full': (0, None)}, 'meta': {'model': f'reference:{feature}'},
                     'adapter': (lambda f=feature: ConstantAdapter(base, run_cfg, stats, device, f))})
    return arms


def stage0(settings, steps):
    from . import preflight
    from .cache import build_cache
    from .evaluate import evaluate_arms
    from .train import baseline_rollout_metrics
    base, run_cfg, stats, _, _ = preflight.run(settings)
    if not steps.done('s0_cache'):
        meta = build_cache(settings, base, run_cfg)
        steps.mark('s0_cache', {'train_frames': meta['train_frames']})
    horizons = sorted({int(settings.cfg['horizon']), int(settings.cfg['stage3a']['horizon'])})
    rollout = baseline_rollout_metrics(settings, horizons)
    evaluate_arms(settings, baseline_arms(settings, base, run_cfg, stats))
    ref = {k: arm_metric(settings, f's0_{k}') for k in ['baseline/pred', 'copy3/full', 'patchmean/full', 'patchmax/full']}
    notes = []
    if ref['copy3/full'] < 0.6:
        notes.append('관측 latent 3장을 그대로 복사해도 장기 AUROC 가 0.6 미만입니다. latent 기반 기억의 상한이 낮으므로 '
                     'patch 특징을 기억 입력으로 쓰는 방안을 검토하세요.')
    if max(ref['patchmean/full'], ref['patchmax/full']) > ref['copy3/full'] + 0.03:
        notes.append('patch token 풀링 특징이 CLS latent 보다 잘 읽힙니다. 기억 입력을 patch 기반으로 바꾸면 상한이 올라갈 수 있습니다.')
    save_gate(settings, 'gate0', {'pass': True, 'val_auroc_long': ref, 'baseline_h0_val': arm_metric(settings, 's0_baseline/pred', 'val', 'auroc_h0'),
                                  'ceiling_for_latent_memory(copy3)': ref['copy3/full'],
                                  'baseline_val_rollout_mse': {h: v['ms'] for h, v in rollout.items()}, 'notes': notes})
    steps.mark('stage0')


# ----------------------------------------------------------------------------- stage 1
def stage1(settings, steps):
    from .evaluate import evaluate_arms
    from .train import train_latent
    require(steps, 'stage0', '0단계')
    cfg = settings.cfg
    mem_cfg = {'mem_dim': cfg['mem_dim'], 'rev_hidden': cfg['rev_hidden']}
    names = []
    train_latent(settings, S1_MAIN, 'stage1', 'lstm', mem_cfg, None, train_base=False, inject=False,
                 weights={'w_rev': cfg['stage1']['w_rev']}, default_view='concat',
                 note='LSTM memory + reverse (retention) loss; encoder and predictor frozen')
    names.append(S1_MAIN)
    train_latent(settings, 's1_lstm_untrained', 'stage1', 'lstm', mem_cfg, None, train_base=False, inject=False,
                 weights={}, default_view='concat', train=False, note='ablation: randomly initialised LSTM, no loss')
    names.append('s1_lstm_untrained')
    for alpha in cfg['ema_alphas']:
        name = 's1_ema' + f'{alpha:.2f}'.replace('.', '')
        train_latent(settings, name, 'stage1', 'ema', {'alpha': alpha}, None, train_base=False, inject=False,
                     weights={}, default_view='concat', train=False, note=f'ablation: fixed-rate slow state, alpha={alpha}')
        names.append(name)
    evaluate_arms(settings, [model_arm(settings, n, ['mem', 'concat']) for n in names])
    gain = arm_metric(settings, f'{S1_MAIN}/mem') - arm_metric(settings, 's0_baseline/pred')
    need = float(cfg['gates']['gate1_min_gain'])
    gate = save_gate(settings, 'gate1', {
        'pass': bool(gain >= need), 'criterion': f'val AUROC(h20/30/40/50) of {S1_MAIN}/mem - baseline >= {need}',
        'gain': gain, 'main_val_auroc_long': arm_metric(settings, f'{S1_MAIN}/mem'),
        'baseline_val_auroc_long': arm_metric(settings, 's0_baseline/pred'),
        'copy3_val_auroc_long': arm_metric(settings, 's0_copy3/full'),
        'ablations_val_auroc_long': {n: arm_metric(settings, f'{n}/mem') for n in names}})
    steps.mark('stage1')
    return gate


# ----------------------------------------------------------------------------- stage 2
def stage2(settings, steps):
    from .evaluate import evaluate_arms
    from .train import train_latent
    require(steps, 'stage1', '1단계')
    cfg = settings.cfg
    s2 = cfg['stage2']
    mem_cfg = {'mem_dim': cfg['mem_dim'], 'rev_hidden': cfg['rev_hidden']}
    first = settings.out / 'models' / f'{S1_MAIN}.pt'
    train_latent(settings, S2_MAIN, 'stage2', 'lstm', mem_cfg, first, train_base=True, inject=True,
                 weights={'w_ms': s2['w_ms'], 'w_rev': s2['w_rev'], 'w_tf': s2['w_tf']}, default_view='concat',
                 note='memory injected into the predictor + multi-step blind rollout loss + reverse loss')
    train_latent(settings, 's2_lstm_inj_ms_norev', 'stage2', 'lstm', mem_cfg, None, train_base=True, inject=True,
                 weights={'w_ms': s2['w_ms'], 'w_tf': s2['w_tf']}, default_view='concat',
                 note='ablation: same as main but without the reverse loss (LSTM trained from scratch)')
    train_latent(settings, 's2_ms_only', 'stage2', 'none', {}, None, train_base=True, inject=False,
                 weights={'w_ms': s2['w_ms'], 'w_tf': s2['w_tf']}, default_view='pred',
                 note='ablation: multi-step loss only, no memory')
    evaluate_arms(settings, [model_arm(settings, S2_MAIN, ['pred', 'mem', 'concat']),
                             model_arm(settings, 's2_lstm_inj_ms_norev', ['pred', 'mem', 'concat']),
                             model_arm(settings, 's2_ms_only', ['pred'])])
    horizon = str(int(cfg['horizon']))
    base_mse = read_json(settings.out / 'results' / 'baseline_rollout.json')[horizon]['ms']
    mse = read_json(settings.out / 'train' / S2_MAIN / 'final_metrics.json')['val']['ms']
    now, before = arm_metric(settings, f'{S2_MAIN}/mem'), arm_metric(settings, f'{S1_MAIN}/mem')
    tol, ratio = float(cfg['gates']['gate2_auroc_tolerance']), float(cfg['gates']['gate2_mse_ratio'])
    ok = bool(now >= before - tol and mse <= base_mse * ratio)
    gate = save_gate(settings, 'gate2', {
        'pass': ok, 'criterion': f'mem-view val AUROC(long) >= stage1 - {tol} AND val rollout MSE <= baseline x {ratio}',
        'stage2_val_auroc_long': now, 'stage1_val_auroc_long': before, 'stage2_val_rollout_mse': mse,
        'baseline_val_rollout_mse': base_mse, 'carry_forward': S2_MAIN if ok else S1_MAIN,
        'pred_view_val_auroc_long': arm_metric(settings, f'{S2_MAIN}/pred')})
    steps.mark('stage2')
    return gate


def carry(settings):
    gates = read_json(gate_file(settings))
    if 'gate2' in gates:
        return gates['gate2']['carry_forward']
    return S1_MAIN


# ----------------------------------------------------------------------------- stage 3
def stage3a(settings, steps):
    from .evaluate import evaluate_arms
    from .train import train_latent
    require(steps, 'stage1', '1단계')
    cfg = settings.cfg
    s3 = cfg['stage3a']
    source = carry(settings)
    mem_cfg = {'mem_dim': cfg['mem_dim'], 'rev_hidden': cfg['rev_hidden']}
    full = source == S2_MAIN
    weights = {'w_ms': s3['w_ms'], 'w_rev': s3['w_rev'], 'w_tf': s3['w_tf']} if full else {'w_rev': s3['w_rev']}
    train_latent(settings, 's3a_long', 'stage3a', 'lstm', mem_cfg, settings.out / 'models' / f'{source}.pt',
                 train_base=full, inject=full, weights=weights, default_view='concat', horizon=int(s3['horizon']),
                 note=f'longer training sequences (horizon {s3["horizon"]}) starting from {source}')
    evaluate_arms(settings, [model_arm(settings, 's3a_long', ['pred', 'mem', 'concat'] if full else ['mem', 'concat'])])
    metrics = read_json(settings.out / 'train' / 's3a_long' / 'final_metrics.json')
    r2 = metrics['val_per_horizon'].get('r2_h')
    save_gate(settings, 'stage3a', {'source': source, 'val_auroc_long_mem': arm_metric(settings, 's3a_long/mem'),
                                    'source_val_auroc_long_mem': arm_metric(settings, f'{source}/mem'),
                                    'retention_r2_at': ({str(h): r2[h] for h in [0, 10, 25, 50, len(r2) - 1] if h < len(r2)} if r2 else None)})
    steps.mark('stage3a')


def stage3b(settings, steps):
    import torch
    from .adapter import ConstantAdapter, unpack_checkpoint
    from .evaluate import evaluate_arms
    from .train import train_pixels
    require(steps, 'stage1', '1단계')
    source = carry(settings)
    try:
        train_pixels(settings, 's3b_unfreeze', settings.out / 'models' / f'{source}.pt', 'concat',
                     note=f'encoder unfrozen (joint training) starting from {source}')
    except (RuntimeError, FloatingPointError) as exc:
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            raise SystemExit('3b 단계 GPU 메모리 부족: configs 의 stage3b.batch 를 줄이거나 amp 를 켜세요.') from exc
        save_gate(settings, 'stage3b', {'completed': False, 'reason': repr(exc)})
        steps.mark('stage3b', {'completed': False})
        log('stage 3b did not produce a usable model:', repr(exc))
        return
    ckpt = torch.load(settings.out / 'models' / 's3b_unfreeze.pt', map_location='cpu', weights_only=False)

    def copy3():
        wm, config, stats = unpack_checkpoint(ckpt, settings.device)
        return ConstantAdapter(wm.base, config, stats, settings.device, 'copy3')

    arms = [model_arm(settings, 's3b_unfreeze', ['pred', 'mem', 'concat']),
            {'name': 's3b_copy3', 'adapter': copy3, 'views': {'full': (0, None)}, 'meta': {'model': 'reference:copy3 of the stage-3b encoder'}}]
    evaluate_arms(settings, arms)
    metrics = read_json(settings.out / 'train' / 's3b_unfreeze' / 'final_metrics.json')
    save_gate(settings, 'stage3b', {'completed': True, 'source': source, 'stopped_early': metrics.get('stopped_early'),
                                    'latent_std': metrics['latent_std'], 'initial_latent_std': metrics['initial_latent_std'],
                                    'val_auroc_long_mem': arm_metric(settings, 's3b_unfreeze/mem'),
                                    'source_val_auroc_long_mem': arm_metric(settings, f'{source}/mem'),
                                    'copy3_val_auroc_long_new_encoder': arm_metric(settings, 's3b_copy3/full'),
                                    'copy3_val_auroc_long_baseline_encoder': arm_metric(settings, 's0_copy3/full')})
    steps.mark('stage3b', {'completed': True})


def stage3_comparison(settings, steps, stage):
    from .cache import build_patch_cache
    from .evaluate import evaluate_arms
    from .train import train_latent

    require(steps, 'stage2', '2단계')
    source = carry(settings)
    init_from = settings.out / 'models' / f'{source}.pt'
    cfg = settings.cfg['stage3cd']
    if int(cfg['horizon']) != 50:
        raise ValueError('3c and 3d use a shared 50-step training horizon.')
    mem_cfg = {k: settings.cfg[k] for k in ('mem_dim', 'rev_hidden')}
    weights = {k: cfg[k] for k in ('w_ms', 'w_rev', 'w_tf')}
    comparison = {'source': source, 'checkpoint_sha256': sha256(init_from), 'config': cfg,
                  'seed': settings.cfg['seed'], 'memory_config': mem_cfg}
    comparison_path = settings.out / 'results' / 'stage3cd_config.json'
    if comparison_path.exists() and read_json(comparison_path) != comparison:
        raise SystemExit('3c/3d configuration changed. Use a new run to keep the matched control valid.')
    write_json(comparison_path, comparison)
    control = 's3cd_cls_dense'
    train_latent(settings, control, 'stage3cd', 'lstm', mem_cfg, init_from, train_base=True,
                 inject=True, weights=weights, default_view='concat',
                 note='Matched control: CLS initialization and every-step open-loop supervision')

    if stage == '3c':
        name = 's3c_patchmax'
        patch_cache = build_patch_cache(settings, init_from)
        stride = 1
        note = 'Patchmax memory input on the three observed frames; CLS predictor and reverse target'
    else:
        name = 's3d_stride10'
        patch_cache = None
        stride = 10
        note = 'Recursive open-loop rollout with direct prediction loss at h10,20,30,40,50'

    train_latent(settings, name, 'stage3cd', 'lstm', mem_cfg, init_from, train_base=True, inject=True,
                 weights=weights, default_view='concat', patch_cache=patch_cache, loss_stride=stride, note=note)
    views = ['pred', 'mem', 'concat']
    evaluate_arms(settings, [model_arm(settings, n, views) for n in (control, name)])
    table = read_json(settings.out / 'results' / 'arms.json')
    val_metrics = {}
    for arm in (control, name):
        training = read_json(settings.out / 'train' / arm / 'final_metrics.json')
        val_metrics[arm] = {'mse_h50': training['val_per_horizon']['ms_h'][49],
                            'training_loss_horizons': training['training_loss_horizons']}
    write_json(settings.out / 'results' / f'stage{stage}.json', {
        'source': source, 'control': control, 'treatment': name, 'validation': val_metrics,
        'auroc_long_delta': {
            split: {
                view: table[f'{name}/{view}'][split]['auroc_long'] - table[f'{control}/{view}'][split]['auroc_long']
                for view in views
            }
            for split in ('val', 'test') if table[f'{name}/pred'].get(split) and table[f'{control}/pred'].get(split)
        },
    })
    steps.mark(f'stage{stage}')


# ----------------------------------------------------------------------------- report
def fmt(value, ci=None):
    if value is None:
        return '-'
    text = f'{value:.3f}'
    return text + (f' [{ci[0]:.2f}, {ci[1]:.2f}]' if ci else '')


def report(settings, steps=None):
    from .evaluate import collect
    table = collect(settings)
    if not table:
        log('report: no evaluated arms yet')
        return
    lines = ['# Seen-probe 결과 요약 (팀 Linear probe)', '',
             f'- 평가 manifest: `{settings.manifest}`',
             '- AUROC, 장기 = h20/30/40/50 평균, [ ] 는 episode bootstrap 95% CI',
             '- view: pred = 예측 latent(기존 정의), mem = 기억 상태, concat = 둘을 이어 붙임, full = 참조용 고정 특징',
             '- 게이트 판단은 val 만 사용. test 는 보고용', '',
             '| arm / view | dim | val h0 | val h1-3 | val 장기 | test h1-3 | test 장기 | test h1-50 |',
             '|---|---:|---:|---:|---|---:|---|---:|']
    rows = []
    for key, s in table.items():
        v, t = s['val'], s.get('test')
        lines.append(f'| {key} | {s["latent_dim"]} | {fmt(v["auroc_h0"])} | {fmt(v["auroc_h1_3"])} | {fmt(v["auroc_long"], v["auroc_long_ci"])} | '
                     f'{fmt(t["auroc_h1_3"]) if t else "-"} | {fmt(t["auroc_long"], t["auroc_long_ci"]) if t else "-"} | {fmt(t["auroc_h1_50"]) if t else "-"} |')
        rows.append([key, s['latent_dim'], v['auroc_h0'], v['auroc_h1_3'], v['auroc_long'], t['auroc_h1_3'] if t else '', t['auroc_long'] if t else '', t['auroc_h1_50'] if t else ''])
    path = gate_file(settings)
    if path.exists():
        lines += ['', '## 게이트', '', '```json', __import__('json').dumps(read_json(path), ensure_ascii=False, indent=2), '```']
    for stage in ('3c', '3d'):
        path = settings.out / 'results' / f'stage{stage}.json'
        if path.exists():
            result = read_json(path)
            lines += ['', f'## {stage} 대조 실험', '',
                      f'- 시작 모델 `{result["source"]}`, 대조군 `{result["control"]}`, 실험군 `{result["treatment"]}`.',
                      f'- 장기 AUROC 차이(실험군 − 대조군)와 h50 latent MSE는 `stage{stage}.json` 참조.']
    train_rows = []
    for metrics_path in sorted((settings.out / 'train').glob('*/final_metrics.json')):
        m = read_json(metrics_path)
        ms, r2 = m['val_per_horizon'].get('ms_h'), m['val_per_horizon'].get('r2_h')
        pick = lambda a, h: (f'{a[h]:.4f}' if a and h < len(a) else '-')  # noqa: E731
        train_rows.append(f'| {m["name"]} | {m["horizon"]} | {pick(ms, 0)} | {pick(ms, 9)} | {pick(ms, 49)} | {pick(r2, 0)} | {pick(r2, 10)} | {pick(r2, 50)} | {pick(r2, 100)} |')
    if train_rows:
        lines += ['', '## 내부 지표 (model_val, 라벨 미사용)', '',
                  '- rollout MSE: 예측 latent 와 실제 latent 의 차이. retention R2: 기억 상태에서 초기 관측 latent 를 복원한 정도(1 에 가까울수록 보존)', '',
                  '| model | horizon | MSE h1 | MSE h10 | MSE h50 | R2 h0 | R2 h10 | R2 h50 | R2 h100 |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|'] + train_rows
    (settings.out / 'results').mkdir(exist_ok=True)
    (settings.out / 'results' / 'summary.md').write_text('\n'.join(lines) + '\n')
    with (settings.out / 'results' / 'summary.csv').open('w') as f:
        f.write('arm_view,dim,val_auroc_h0,val_auroc_h1_3,val_auroc_long,test_auroc_h1_3,test_auroc_long,test_auroc_h1_50\n')
        for r in rows:
            f.write(','.join(str(x) for x in r) + '\n')
    try:
        plot_curves(settings, table)
    except Exception as exc:  # plotting must never fail a finished run
        log('report: plot skipped:', repr(exc))
    log('report written:', settings.out / 'results' / 'summary.md')


# key arms only: (arm/view, label, colour, line style, width). Colours are the Okabe-Ito set.
KEY_ARMS = [
    ('s0_baseline/pred', 'baseline (predicted latent)', '#000000', '-', 2.2),
    ('s0_copy3/full', 'copy of 3 observed latents (ceiling)', '#7f7f7f', '--', 1.4),
    ('s1_lstm_untrained/mem', 'stage 1: untrained LSTM', '#0072B2', ':', 1.4),
    ('s1_ema099/mem', 'stage 1: fixed-rate slow state (0.99)', '#56B4E9', '--', 1.4),
    ('s1_lstm_rev/mem', 'stage 1: LSTM + reverse loss (memory)', '#0072B2', '-', 2.0),
    ('s2_lstm_inj_ms_rev/mem', 'stage 2: + injection, multi-step (memory)', '#D55E00', '-', 2.0),
    ('s2_lstm_inj_ms_rev/pred', 'stage 2: same model, predicted latent', '#D55E00', '--', 1.4),
    ('s3a_long/mem', 'stage 3a: longer sequences (memory)', '#009E73', '-', 1.8),
    ('s3b_unfreeze/mem', 'stage 3b: encoder unfrozen (memory)', '#CC79A7', '-', 1.8),
]


def plot_curves(settings, table):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for split in ['val', 'test']:
        present = [a for a in KEY_ARMS if a[0] in table and table[a[0]].get(split)]
        if not present:
            continue
        fig, ax = plt.subplots(figsize=(11, 5))
        for key, label, colour, style, width in present:
            curve = table[key][split]['auroc_curve']
            ax.plot(range(1, len(curve)), curve[1:], label=label, color=colour, ls=style, lw=width)
        ax.axhline(.5, color='#bbbbbb', lw=.8)
        ax.axvline(4, color='#bbbbbb', lw=.8, ls='-.')
        ax.text(4.4, 0.22, 'from step 4 the predictor sees only its own predictions', fontsize=8, color='#666666')
        ax.set(xlabel='blind rollout step (horizon)', ylabel='seen-probe AUROC', ylim=(0.2, 1.02), xlim=(1, None),
               title=f'Seen-probe AUROC by horizon ({split}); all arms are in summary.md')
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.legend(fontsize=8, frameon=False, loc='center left', bbox_to_anchor=(1.01, 0.5))
        fig.tight_layout()
        fig.savefig(settings.out / 'results' / f'curves_{split}.png', dpi=150)
        plt.close(fig)


RUNNERS = {'0': stage0, '1': stage1, '2': stage2, '3a': stage3a, '3b': stage3b,
           '3c': lambda settings, steps: stage3_comparison(settings, steps, '3c'),
           '3d': lambda settings, steps: stage3_comparison(settings, steps, '3d')}


def run_stage(settings, steps, stage):
    set_status(settings, stage, 'RUNNING')
    log(f'===== stage {stage} start =====')
    try:
        result = RUNNERS[stage](settings, steps)
        report(settings)
    except GateStop as exc:
        set_status(settings, stage, 'GATE_STOP', str(exc))
        raise
    except Stopped:
        set_status(settings, stage, 'STOPPED', '중지 요청으로 멈춤. 같은 명령으로 다시 실행하면 이어서 진행')
        raise
    except BaseException as exc:
        set_status(settings, stage, 'FAILED', ''.join(traceback.format_exception_only(type(exc), exc)).strip())
        raise
    set_status(settings, stage, 'DONE')
    log(f'===== stage {stage} done =====')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', required=True, choices=['preflight', 'report', 'all'] + STAGES)
    args = parser.parse_args()
    settings = Settings()
    setup_repo(settings.repo)
    steps = Steps(settings)
    force = os.environ.get('LEWM_FORCE') == '1'

    def on_term(signum, frame):
        raise Stopped()

    signal.signal(signal.SIGTERM, on_term)
    log('settings:', {'repo': str(settings.repo), 'out': str(settings.out), 'device': settings.device, 'stage': args.stage})
    if args.stage not in ('preflight', 'report'):
        (settings.out / 'status').mkdir(exist_ok=True)
        (settings.out / 'status' / 'run.pid').write_text(str(os.getpid()))
    if args.stage == 'preflight':
        from . import preflight
        preflight.run(settings)
        return
    if args.stage == 'report':
        report(settings)
        return
    try:
        if args.stage != 'all':
            run_stage(settings, steps, args.stage)
            return
        set_status(settings, 'all', 'RUNNING')
        run_stage(settings, steps, '0')
        gate1 = run_stage(settings, steps, '1')
        if not gate1['pass'] and not force:
            message = ('게이트 1 미통과: 기억 상태의 장기 AUROC 가 기준만큼 오르지 않았습니다. results/gates.json 과 '
                       'results/summary.md 를 확인하세요. 그래도 진행하려면 LEWM_FORCE=1 로 다시 실행하세요.')
            set_status(settings, 'all', 'GATE_STOP', message)
            log(message)
            sys.exit(3)
        run_stage(settings, steps, '2')
        run_stage(settings, steps, '3a')
        run_stage(settings, steps, '3b')
        report(settings)
        set_status(settings, 'all', 'DONE')
        log('===== all stages done =====')
    except SystemExit as exc:
        if args.stage == 'all' and exc.code not in (0, None, 3):
            set_status(settings, 'all', 'FAILED', str(exc.code))
        raise
    except Stopped:
        if args.stage == 'all':
            set_status(settings, 'all', 'STOPPED', '중지 요청으로 멈춤')
        log('stopped by request')
        sys.exit(143)
    except BaseException:
        log(traceback.format_exc())
        if args.stage == 'all':
            set_status(settings, 'all', 'FAILED', 'see the log')
        sys.exit(1)


if __name__ == '__main__':
    main()
