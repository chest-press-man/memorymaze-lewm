"""Controlled, read-only Baseline/HERA evaluation for the fixed MemoryMaze 500 protocol.

This module *uses* the unchanged public LeWM rollout/probe implementations.
It adds preflight, full-coverage, initialization and comparison safeguards.
No training output/checkpoint or baseline file is modified.

Run `python -m hera_model.evaluate_controlled --help` for subcommands.
"""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from memorymaze_lewm.io import read_json, sha256, write_json

SPLITS = ('probe_train', 'probe_val', 'test')
EXPECTED = {'probe_train': 208, 'probe_val': 72, 'test': 156}
STEPS = list(range(51))
FACTORY = 'hera_model.hera:build_model'
PUBLIC_SHA = '2839a907362f403f9136383016e91774373a295d958ae75121791f22a9fddf89'
SEGMENT_FIELDS = ('episode_id', 'segment_id', 'origin', 'object_id', 'split',
                  'visibility', 'review_status', 'horizons')


def require_new_directory(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f'Output directory is not empty; use a NEW directory: {path}')


def _key(record):
    return tuple(json.dumps(record[field], sort_keys=True, ensure_ascii=False)
                 for field in SEGMENT_FIELDS)


def reviewed_set(segments, protocol):
    """Verify selected segments match the *published* baseline protocol.

    Published segments and locally regenerated segments may contain different
    absolute acquisition paths/JSON formatting; compare semantic identities
    and approval decisions, never the raw JSON SHA of the two formats.
    """
    local = read_json(segments)['segments']
    official = read_json(protocol)
    reference = official['segments']
    for label, records in [('local', local), ('baseline protocol', reference)]:
        ids = [seg['segment_id'] for seg in records]
        if len(ids) != len(set(ids)):
            raise ValueError(f'Duplicate segment_id in {label}')
        if len(records) != 582:
            raise ValueError(f'{label} must contain all 582 reviewed candidates, got {len(records)}')
        for seg in records:
            if seg['review_status'] not in ('approved', 'rejected'):
                raise ValueError(f'{label} has a pending/unreviewed segment')
            if seg['horizons'] != STEPS or len(seg['visibility']) != len(STEPS):
                raise ValueError(f'{label} segment has wrong 0..50 step/visibility grid')
    if {_key(s) for s in local} != {_key(s) for s in reference}:
        raise ValueError('Approved/rejected segment membership or metadata differs from Baseline protocol')
    selected = {s['segment_id']: s for s in local if s['review_status'] == 'approved'}
    counts = Counter(s['split'] for s in selected.values())
    if dict(counts) != EXPECTED:
        raise ValueError(f'Approved segment counts differ from Baseline: {dict(counts)}')
    if official.get('approved') != [EXPECTED[s] for s in SPLITS] or official.get('steps') != STEPS:
        raise ValueError('Baseline protocol declares different approval counts or steps')
    episode_sets = {k: {s['episode_id'] for s in selected.values() if s['split'] == k}
                    for k in SPLITS}
    if any(episode_sets[a] & episode_sets[b]
           for i, a in enumerate(SPLITS) for b in SPLITS[i+1:]):
        raise ValueError('Probe/Test episode overlap')
    return selected


def check_published_metrics(path):
    report = read_json(path)
    provenance = report['provenance']
    if (report.get('horizons') != STEPS or provenance.get('horizons') != STEPS
            or provenance.get('max_step') != 50):
        raise ValueError(f'Reference metrics use a different rollout horizon: {path}')
    if (provenance.get('attempted_segments') != 436
            or provenance.get('successful_segments') != 436
            or provenance.get('failures')):
        raise ValueError('Published Baseline metrics lack full 436-segment coverage')
    for split, field in [('probe_train','probe_train_episodes'),
                         ('probe_val','probe_val_episodes'), ('test','test_episodes')]:
        if report.get(field) != EXPECTED[split]:
            raise ValueError(f'Unexpected Baseline {split} episode count')
    if set(report['model']) != set(map(str, STEPS)):
        raise ValueError('Published Baseline per-step score grid differs')
    return report


def preflight(segments, protocol, baseline_metrics):
    selected = reviewed_set(segments, protocol)
    check_published_metrics(baseline_metrics)
    return {'status': 'PASS', 'approved_segments': len(selected),
            'split_counts': EXPECTED, 'steps': [0, 50],
            'baseline_reference': str(baseline_metrics),
            'segment_semantic_match': True,
            'interpretation': 'Evaluation manifest verification only; no model evaluated'}


def check_complete_training(training_run):
    """Block accidentally evaluating the in-progress training/2-step smoke run."""
    run = Path(training_run)
    summary = read_json(run/'training_summary.json')
    meta = read_json(run/'config.json')
    if not summary.get('completed') or summary.get('updates') != 10000 or summary.get('configured_updates') != 10000:
        raise ValueError('HERA training must finish all 10,000 updates before evaluation')
    if (meta.get('pretrained_weights_hash') != PUBLIC_SHA
            or meta.get('signature', {}).get('model_factory') != FACTORY):
        raise ValueError('HERA run did not use the audited public initialization/factory')
    if meta.get('initialization', {}).get('source_checkpoint'):
        raise ValueError('Warm-started Baseline checkpoint is not permitted in controlled comparison')
    checkpoint = run/'checkpoints'/'best.pt'
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Missing best checkpoint: {checkpoint}')
    return checkpoint


def check_checkpoint(checkpoint):
    """Check selected HERA model really embeds the matching factory and init."""
    import torch
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if state['model_config'].get('_model_factory') != FACTORY:
        raise ValueError('Selected checkpoint is not a HERA factory checkpoint')
    if state['config']['updates'] != 10000 or not 1 <= state['update'] <= 10000:
        raise ValueError('Selected HERA checkpoint has wrong training budget/update')
    if state.get('initialization', {}).get('source_checkpoint'):
        raise ValueError('Selected checkpoint was warm-started from trained Baseline')
    if not any(k.startswith('anchor_reader.') for k in state['model']):
        raise ValueError('Selected checkpoint is missing Anchor Reader parameters')
    if not all(k in state['model'] for k in ['memory_register','workspace_register']):
        raise ValueError('Selected checkpoint is missing HERA registers')
    return {'selected_update': int(state['update']), 'checkpoint_hash': sha256(checkpoint)}


def check_rollout_outputs(latent_dir, selected, segments, require_provenance=True):
    root = Path(latent_dir)
    provenance = read_json(root/'provenance.json') if require_provenance else {}
    if require_provenance:
        if (provenance.get('attempted_segments') != 436
                or provenance.get('successful_segments') != 436
                or provenance.get('failures')):
            raise ValueError('Not all 436 segments succeeded: probe/compare BLOCKED')
        if provenance.get('segments_hash') != sha256(segments):
            raise ValueError('Rollout used a different reviewed segment file')
        if (provenance.get('max_step') != 50 or provenance.get('horizons') != STEPS
                or provenance.get('input_policy') != 'initial RGB 3 frames only; no future RGB/GT passed to adapter'):
            raise ValueError('Rollout provenance violates the common blind rollout protocol')
    episode_sets = []
    for split in SPLITS:
        with np.load(root/f'{split}.npz', allow_pickle=False) as z:
            needed = ('episode', 'segment', 'horizon', 'review_status', 'latent_source')
            if not all(k in z.files for k in needed):
                raise ValueError(f'{split} rollout lacks required provenance fields')
            seg_ids = z['segment'].astype(str)
            horizons = z['horizon'].astype(int)
            episodes = z['episode'].astype(str)
            status = z['review_status'].astype(str)
            origins = z['latent_source'].astype(str)
        expected_ids = {sid for sid, seg in selected.items() if seg['split'] == split}
        if set(seg_ids) != expected_ids or len(seg_ids) != len(expected_ids)*51:
            raise ValueError(f'{split} missing/extra segments, or wrong sample count')
        for sid in expected_ids:
            m = seg_ids == sid
            if sorted(horizons[m].tolist()) != STEPS:
                raise ValueError(f'{split} segment {sid} has missing/duplicate steps')
            if not np.all(episodes[m] == selected[sid]['episode_id']):
                raise ValueError(f'{split} episode identity mismatch')
            if not np.all(status[m] == 'approved'):
                raise ValueError(f'{split} has unreviewed rows')
            if origins[m & (horizons == 0)].tolist() != ['observed'] or not np.all(origins[m & (horizons > 0)] == 'predicted'):
                raise ValueError(f'{split} has incorrect observed/predicted split')
        episode_sets.append(set(episodes))
    if any(episode_sets[i] & episode_sets[j] for i in range(3) for j in range(i)):
        raise ValueError('Rollout NPZ Episode leakage')
    return provenance


def rollout(training_run, segments, protocol, baseline_metrics, out, device, threads):
    if device != 'cuda':
        raise ValueError('Research rollout requires cuda; do not run heavy model evaluation on login node')
    preflight(segments, protocol, baseline_metrics)
    require_new_directory(out)
    checkpoint = check_complete_training(training_run)
    checkpoint_info = check_checkpoint(checkpoint)
    # The upstream checkpoint embeds _model_factory; its existing adapter
    # automatically constructs HeraLeWM, and retains first-frame Anchor Memory.
    from memorymaze_lewm.rollout import extract
    provenance = extract(checkpoint, segments, out, device='cuda', threads=threads, max_step=50)
    check_rollout_outputs(out, reviewed_set(segments,protocol), segments)
    return {'status':'PASS', **checkpoint_info, 'attempted':provenance['attempted_segments'],
            'successful':provenance['successful_segments'], 'output':str(out)}


def probe(latents, out, segments, protocol, baseline_metrics):
    preflight(segments, protocol, baseline_metrics)
    require_new_directory(out)
    provenance = check_rollout_outputs(latents, reviewed_set(segments,protocol), segments)
    from memorymaze_lewm.evaluate import run_probe
    report = run_probe(latents,out)
    if any(report.get(field) != EXPECTED[split] for split,field in
           [('probe_train','probe_train_episodes'),('probe_val','probe_val_episodes'),('test','test_episodes')]):
        raise ValueError('Probe report has wrong episode counts')
    return {'status':'PASS','selected_lambda':report['selected_lambda'],
            'test_step50_mean_l2':report['model']['50']['mean_l2'],
            'selected_model_hash':provenance['checkpoint_hash'],'output':str(out)}


def compare(hera_metrics, baseline_metrics, segments, protocol, out):
    preflight(segments, protocol, baseline_metrics)
    require_new_directory(out)
    hera = read_json(hera_metrics)
    baseline = check_published_metrics(baseline_metrics)
    provenance = check_rollout_outputs(Path(hera_metrics).parent.parent/'latents',
                                      reviewed_set(segments,protocol),segments)
    if hera.get('provenance',{}).get('checkpoint_hash') != provenance.get('checkpoint_hash'):
        raise ValueError('HERA probe metrics do not refer to the audited rollout checkpoint')
    if hera.get('horizons') != STEPS or set(hera.get('model',{})) != set(map(str,STEPS)):
        raise ValueError('HERA per-step metrics do not cover 0..50')
    if any(hera.get(field) != EXPECTED[split] for split,field in
           [('probe_train','probe_train_episodes'),('probe_val','probe_val_episodes'),('test','test_episodes')]):
        raise ValueError('HERA probe split counts mismatch Baseline')
    rows=[]
    for h in STEPS:
        a=hera['model'][str(h)];b=baseline['model'][str(h)]
        if a['episodes'] != 156 or b['episodes'] != 156 or a['segments'] != 156 or b['segments'] != 156:
            raise ValueError(f'Step {h} lacks full shared test coverage')
        ha=float(a['mean_l2']);ba=float(b['mean_l2'])
        if not (math.isfinite(ha) and math.isfinite(ba)):
            raise ValueError('Nonfinite position error')
        rows.append({'step':h,'baseline_mean_l2':ba,'hera_mean_l2':ha,
                     'hera_minus_baseline':ha-ba,'improvement_percent':(ba-ha)/ba*100 if ba>0 else None})
    result={'status':'PASS','comparison':'HERA minus Baseline; negative means lower HERA position error',
            'unit':'Memory Maze grid-cell coordinates, ego-relative',
            'same_approved_segments':True,'probe_train':208,'probe_val':72,'test':156,
            'rollout_steps':[0,50],'step0':'observed initial latent, not a prediction',
            'steps_1_to_50_mean_l2':{
                'baseline':float(np.mean([r['baseline_mean_l2'] for r in rows[1:]])),
                'hera':float(np.mean([r['hera_mean_l2'] for r in rows[1:]])),
            },
            'reference':'released Baseline 500-v2 metrics and protocol manifest',
            'statistical_limit':'Aggregate published Baseline scores: no paired episode-level CI or significance test. Re-evaluate Baseline to obtain paired predictions if inferential statistics are needed.',
            'model_init_limit':'Common public LeWM weights; HERA has additional parameters; identical optimizer updates are not identical compute cost.',
            'steps': rows,'hera_checkpoint_hash':provenance['checkpoint_hash']}
    output=Path(out);output.mkdir(parents=True,exist_ok=True)
    write_json(output/'comparison.json', result)
    with (output/'comparison.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,5))
    ax.plot(STEPS,[r['baseline_mean_l2'] for r in rows],label='Baseline LeWM')
    ax.plot(STEPS,[r['hera_mean_l2'] for r in rows],label='HERA LeWM')
    ax.axvline(.5,color='gray',alpha=.4)
    ax.set(xlabel='Blind rollout step (0 = observed)',ylabel='Mean position L2 error (grid cells)',
           title='Memory Maze: Baseline vs HERA (same approved Test)')
    ax.grid(alpha=.25);ax.legend();fig.tight_layout()
    fig.savefig(output/'comparison.png',dpi=160);plt.close(fig)
    return {'status':'PASS','output':str(out),'step50':rows[50],
            'mean_steps_1_to_50':result['steps_1_to_50_mean_l2']}


def main():
    parser=argparse.ArgumentParser(description='Controlled evaluation of trained HERA against released Baseline 500-v2')
    common=argparse.ArgumentParser(add_help=False)
    common.add_argument('--segments',type=Path,default=Path('data/segments_reviewed.json'))
    common.add_argument('--protocol',type=Path,default=Path('artifacts/baseline500_v2/protocol_manifest.json'))
    common.add_argument('--baseline-metrics',type=Path,default=Path('artifacts/baseline500_v2/metrics.json'))
    sub=parser.add_subparsers(dest='stage',required=True)
    sub.add_parser('preflight',parents=[common])
    r=sub.add_parser('rollout',parents=[common]);r.add_argument('--training-run',type=Path,required=True)
    r.add_argument('--out',type=Path,required=True);r.add_argument('--device',default='cuda',choices=['cuda'])
    r.add_argument('--threads',type=int,default=3)
    p=sub.add_parser('probe',parents=[common]);p.add_argument('--latents',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    c=sub.add_parser('compare',parents=[common]);c.add_argument('--hera-metrics',type=Path,required=True)
    c.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.stage=='preflight':result=preflight(args.segments,args.protocol,args.baseline_metrics)
    elif args.stage=='rollout':result=rollout(args.training_run,args.segments,args.protocol,args.baseline_metrics,args.out,args.device,args.threads)
    elif args.stage=='probe':result=probe(args.latents,args.out,args.segments,args.protocol,args.baseline_metrics)
    else:result=compare(args.hera_metrics,args.baseline_metrics,args.segments,args.protocol,args.out)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
