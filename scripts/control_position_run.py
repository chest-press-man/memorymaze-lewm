"""Job-submitted plain LeWM Control + position experiment. Shared inputs are read-only."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np

from memorymaze_lewm.io import sha256

BASELINE_SHA256='55ccdf3d4d4530a3eca1eea4df2a98bd001e3824c0cc37d5154a0a735b0ef907'
FACTORY='memorymaze_lewm.control_position:build_control_position'


def preflight(checkpoint,splits_path,segments_path,config_path):
    import torch
    from memorymaze_lewm.data import cached_episode, validate_splits, make_window
    from memorymaze_lewm.segments import red_id
    from memorymaze_lewm.io import read_json
    project=Path(__file__).resolve().parents[1]
    for name,path in [('checkpoint',checkpoint),('splits',splits_path),('segments',segments_path),('config',config_path)]:
        if not path.is_file(): raise FileNotFoundError(f'{name} does not exist: {path}')
    checkpoint_hash=sha256(checkpoint)
    if checkpoint_hash!=BASELINE_SHA256:
        raise ValueError('Shared initial baseline checkpoint SHA256 differs from team-proven baseline500-v2. '
                         f'Actual {checkpoint_hash}. Refusing to change the starting point implicitly.')
    ckpt=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if not isinstance(ckpt,dict) or not {'model','model_config','config','action_stats'}<=set(ckpt):
        raise ValueError('Expected the published inference.pt checkpoint format')
    if ckpt['model_config'].get('_model_factory') or ckpt['model_config']['encoder']['size']!='tiny':
        raise ValueError('Initial checkpoint is not the published plain ViT-Tiny baseline')
    record=read_json(splits_path);splits=record['splits']
    expected_counts={'model_train':500,'model_val':100,'probe_train':300,'probe_val':100,'test':200}
    if {k:len(v) for k,v in splits.items()}!=expected_counts:
        raise ValueError(f'Expected original 500/100/300/100/200 split, got '
                         f'{ {k:len(v) for k,v in splits.items()} }')
    validate_splits(splits)
    expected=read_json(project/'protocol/expected_membership.json')['500']
    if {k:[Path(p).name for p in v] for k,v in splits.items()}!=expected:
        raise ValueError('Episode split membership differs from team baseline 500-protocol')
    all_paths={Path(p).resolve() for role in splits.values() for p in role}
    missing=[str(p) for p in all_paths if not p.is_file()]
    if missing:raise FileNotFoundError(f'{len(missing)} original episode files missing (first {missing[0]}). '
                                       'Split manifest paths must be valid in THIS cluster; no download is attempted.')
    normalizer_paths=record.get('normalizer_train',splits['model_train'])
    if not set(normalizer_paths)<=set(splits['model_train']):
        raise ValueError('Normalizer includes episodes outside model train')
    segments=read_json(segments_path)['segments'];approved=[s for s in segments if s['review_status']=='approved']
    approvals={k:sum(s['split']==k for s in approved) for k in ['probe_train','probe_val','test']}
    if approvals!={'probe_train':208,'probe_val':72,'test':156}:
        raise ValueError(f'Unexpected approved evaluation cohort: {approvals}')
    for s in approved:
        if Path(s['path']).resolve() not in all_paths:raise ValueError('Reviewed segment references episode outside split')
        if not Path(s['path']).is_file():raise FileNotFoundError(s['path'])
        if s['object_id']!=0:raise ValueError('Reviewed segment red object ID is not baseline ID 0')
    cfg=read_json(config_path);reference=read_json(project/'configs/spatial_control.json')
    for key,v in reference.items():
        if cfg.get(key)!=v and key!='purpose':raise ValueError(f'Config {key} differs from teammate Control')
    if cfg['position_aux']!={'weight':0.01,'scale':10.0}:
        raise ValueError('Position auxiliary weights differ from preregistered design')
    # Sample actual NPZ labels and shifted-window alignments rather than infer from ZIP structure.
    sample_checks=[]
    for role in ['model_train','model_val']:
        for p in [splits[role][0],splits[role][-1]]:
            d=cached_episode(p);oid=red_id(d)
            starts=range(min(40,len(d['image'])-3))
            start=next((t for t in starts if _valid_window(d,t,make_window)),None)
            if start is None:raise ValueError('No valid small sample window in '+p)
            positions=np.asarray(d['targets_vec'][start:start+4,oid])
            if positions.shape!=(4,2) or not np.isfinite(positions).all():
                raise ValueError('Unexpected red ball coordinate labels in '+p)
            sample_checks.append({'role':role,'episode':Path(p).name,'start':start,
                                  'positions_shape':list(positions.shape),'object_id':oid})
    return {'checkpoint':str(checkpoint),'checkpoint_sha256':checkpoint_hash,
            'splits':str(splits_path),'splits_sha256':sha256(splits_path),
            'segments':str(segments_path),'segments_sha256':sha256(segments_path),
            'counts':expected_counts,'approved':approvals,'sample_checks':sample_checks,
            'position_labels':'targets_vec[t+1:t+4, red_id=0], ego-relative grid units',
            'source_supervision':'only model_train; evaluation labels never passed to model'}


def _valid_window(d,t,make_window):
    try:make_window(d,t);return True
    except ValueError:return False


def export_inference(best_checkpoint,out):
    """Export the trained model to strict-loadable plain LeWM, without changing shared inputs."""
    import torch
    from memorymaze_lewm.model import create_model, load_adapter
    from memorymaze_lewm.train import save_checkpoint
    record=torch.load(best_checkpoint,map_location='cpu',weights_only=False)
    if record['model_config'].get('_model_factory')!=FACTORY:raise ValueError('Unexpected training model factory')
    model=create_model(record['model_config'])
    model.load_state_dict(record['model'],strict=True)
    state,model_config=model.inference_state(record['model_config'])
    fields=['model','model_config','config','action_stats','initialization','update']
    saved={k:record[k] for k in fields if k not in ['model','model_config']}
    saved.update(model=state,model_config=model_config)
    for k in ['source_code','signature']:
        if k in record:saved[k]=record[k]
    save_checkpoint(out,saved)
    # Strictly reload exported artifact, do not merely trust saved object shape.
    adapter=load_adapter(out,device='cpu')
    if any(k.startswith(('teacher.','patch_predictor.','position_head.','spatial_fusion.')) for k in adapter.model.state_dict()):
        raise RuntimeError('Training-only modules leaked into inference checkpoint')
    return adapter


def model_contract(checkpoint,config_path):
    """Fail before training if source weights, factory, export cannot strictly agree."""
    import torch
    from memorymaze_lewm.model import create_model
    from memorymaze_lewm.io import read_json
    source=torch.load(checkpoint,map_location='cpu',weights_only=False)
    model_cfg=dict(source['model_config'],_model_factory=FACTORY)
    model=create_model(model_cfg)
    model.configure_position_auxiliary(read_json(config_path)['position_aux'])
    current=model.state_dict()
    shared={k:v for k,v in source['model'].items() if k in current and current[k].shape==v.shape}
    if len(shared)!=len(source['model']):
        unmatched=sorted(set(source['model'])-set(shared))
        raise ValueError(f'Not all shared Baseline weights transfer to Control + Position: {unmatched[:5]}')
    result=model.load_state_dict(shared,strict=False)
    if set(result.missing_keys)!={'position_head.weight','position_head.bias'} or result.unexpected_keys:
        raise ValueError('Unexpected warm-start missing/unexpected keys: '+str(result))
    for key,value in shared.items():
        if not torch.equal(model.state_dict()[key],value):
            raise RuntimeError('Transferred baseline parameter differs: '+key)
    if any(k.startswith(('teacher.', 'patch_predictor.', 'spatial_fusion.')) for k in model.state_dict()):
        raise RuntimeError('Control model unexpectedly contains Dense/Teacher/spatial modules')
    state,config=model.inference_state(model_cfg)
    clean=create_model(config)
    clean.load_state_dict(state,strict=True)
    if 'position_head.weight' in state or any(k.startswith(('teacher.','patch_predictor.','spatial_fusion.')) for k in state):
        raise ValueError('Auxiliary training weights remained in inference model')
    return {'baseline_weights_transferred':len(shared),
            'position_head_shape':list(model.position_head.weight.shape),
            'export_model_factory':config.get('_model_factory','plain LeWM'),
            'strict_inference_reload':'passed',
            'control_has_dense_modules':False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['check','smoke','full'],required=True)
    p.add_argument('--checkpoint',type=Path,required=True,help='Existing shared baseline inference.pt (read-only)')
    p.add_argument('--splits',type=Path,required=True,help='Existing splits.json with valid cluster paths (read-only)')
    p.add_argument('--segments',type=Path,required=True,help='Existing reviewed segments JSON (read-only)')
    p.add_argument('--out',type=Path,required=True,help='New, nonexistent result directory')
    p.add_argument('--reference-predictions',type=Path,help='Optional teammate Control probe/predictions.npz for paired comparison')
    args=p.parse_args()
    inp={k:getattr(args,k).expanduser().resolve() for k in ['checkpoint','splits','segments']}
    out=args.out.expanduser().resolve()
    if out.exists():raise FileExistsError(f'Refusing to write into existing path: {out}')
    project=Path(__file__).resolve().parents[1]
    config=project/'configs/position_control.json'
    report=preflight(**dict(checkpoint=inp['checkpoint'],splits_path=inp['splits'],
                            segments_path=inp['segments'],config_path=config))
    report['model_contract']=model_contract(inp['checkpoint'],config)
    print('CONTROL_POSITION_PREFLIGHT_OK\n'+json.dumps(report,indent=2,ensure_ascii=False),flush=True)
    if args.mode=='check':return
    if args.mode=='smoke':
        import subprocess,sys
        subprocess.run([sys.executable,'-m','pytest','-q',
                        'tests/test_control_position.py'],
                       cwd=project,check=True)
    out.mkdir(parents=True)
    (out/'preflight.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    import torch
    if not torch.cuda.is_available():raise RuntimeError('This experiment requires allocated GPU Job with CUDA')
    from memorymaze_lewm.train import train
    train(config,inp['splits'],out/'train',init_checkpoint=inp['checkpoint'],
          model_factory=FACTORY,stop_after=10 if args.mode=='smoke' else None)
    best=out/'train/checkpoints/best.pt'
    if not best.is_file():raise RuntimeError('No eligible best checkpoint; inspect validation metrics')
    adapter=export_inference(best,out/'inference.pt')
    if args.mode=='smoke':
        from memorymaze_lewm.data import cached_episode
        approved=next(s for s in json.loads(inp['segments'].read_text())['segments'] if s['review_status']=='approved')
        d=cached_episode(approved['path']);t=approved['origin']
        # The same inference contract as the teammate's smoke job.
        adapter.model.to('cuda');adapter.device=torch.device('cuda')
        with torch.inference_mode():
            z=adapter.rollout(d['image'][t-2:t+1],d['action'][t-1:t+1].astype(np.float32),
                              d['action'][t+1:t+6].astype(np.float32))
        if z.shape!=(5,192) or not np.isfinite(z).all():raise ValueError('Smoke 5-step rollout failed')
        print('CONTROL_POSITION_SMOKE_OK: 10 updates, checkpoint export/reload, 5-step rollout',flush=True)
        return
    from memorymaze_lewm.rollout import extract
    from memorymaze_lewm.evaluate import run_probe
    from memorymaze_lewm.diagnose import diagnose
    from memorymaze_lewm.io import write_json
    provenance=extract(out/'inference.pt',inp['segments'],out/'latents',device='cuda',max_step=50,threads=3)
    if provenance['failures']:raise RuntimeError('Rollout failures; do not compare unequal cohorts')
    run_probe(out/'latents',out/'probe')
    diagnose(out/'inference.pt',inp['segments'],out/'observed_diagnostic',device='cuda')
    summary=json.loads((out/'train/training_summary.json').read_text())
    if not summary['completed'] or summary['updates']!=10000:raise RuntimeError('Full training incomplete')
    if args.reference_predictions:
        from scripts.paired_compare import paired_summary
        path=args.reference_predictions.expanduser().resolve()
        if not path.is_file():raise FileNotFoundError(path)
        def load(p):
            with np.load(p,allow_pickle=False) as data:return {k:data[k] for k in data.files}
        comparison=paired_summary(load(path),load(out/'probe/predictions.npz'))
        write_json(out/'paired_with_control.json',comparison)
        print('PAIRED_CONTROL_COMPARISON_OK',flush=True)
    print('CONTROL_POSITION_FULL_COMPLETE: training, inference, approved 50-step rollout, position Probe, diagnostics',flush=True)


if __name__=='__main__':main()
