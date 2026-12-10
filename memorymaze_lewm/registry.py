"""Immutable local model capsules. Large artifacts never enter ordinary Git."""
import errno
import hashlib
import json
import os
import pickle
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from datetime import datetime,timezone

from .io import read_json,sha256,write_json


def store_root(root=None):
    return Path(root or os.environ.get('LEWM_MODEL_STORE','artifacts/models')).resolve()


def source_state():
    root=Path(__file__).resolve().parents[1]
    def git(*args):
        return subprocess.run(['git','-C',str(root),*args],capture_output=True,text=True,check=True).stdout.strip()
    try:return {'commit':git('rev-parse','HEAD'),'branch':git('branch','--show-current'),
                'dirty':bool(git('status','--porcelain')),
                'tracked_diff_hash':hashlib.sha256(git('diff','HEAD','--binary').encode()).hexdigest()}
    except (OSError,subprocess.CalledProcessError):return {'commit':None,'branch':None,'dirty':None}


def resumed_source(previous,current):
    if previous==current:return current
    history=previous.get('history',[previous]) if previous else [None]
    return {'commit':None,'branch':None,'dirty':True,'history':history+[current]}


def verify_bundle(path):
    manifest=read_json(path/'manifest.json')
    for name,digest in manifest['files'].items():
        # Manifests generated here use plain filenames only.
        if Path(name).name!=name or name in ['.','..']:raise ValueError('Invalid artifact filename')
        file=path/name
        if not file.is_file() or sha256(file)!=digest:raise ValueError(f'Artifact checksum mismatch: {file}')
    return manifest


def _publish(directory,build):
    directory.parent.mkdir(parents=True,exist_ok=True)
    if directory.exists():return verify_bundle(directory)
    staging=Path(tempfile.mkdtemp(prefix='.staging-',dir=directory.parent))
    try:
        build(staging)
        verify_bundle(staging)
        try:staging.rename(directory)
        except OSError as exc:
            if exc.errno not in [errno.EEXIST,errno.ENOTEMPTY]:raise
        return verify_bundle(directory)
    finally:
        if staging.exists():shutil.rmtree(staging)


def _copy(source,destination,digest):
    shutil.copyfile(source,destination)
    if sha256(destination)!=digest:raise ValueError('Source changed while archiving')


def archive_model(checkpoint,root=None,model_id=None,probe=None,metrics=None):
    import torch
    checkpoint=Path(checkpoint).resolve()
    if bool(probe)!=bool(metrics):raise ValueError('Provide both probe and metrics')
    weight_hash=sha256(checkpoint)
    evaluation=None
    if probe:
        probe=Path(probe).resolve();metrics=Path(metrics).resolve();evaluation=read_json(metrics)
        if evaluation.get('provenance',{}).get('checkpoint_hash')!=weight_hash:
            raise ValueError('Probe checkpoint hash does not match provided checkpoint')
        if evaluation.get('probe_sha256') and evaluation['probe_sha256']!=sha256(probe):
            raise ValueError('Probe file does not match metrics hash')
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    model_config=state['model_config'];train_config=state.get('config',{})
    if model_id is None:
        model_id=train_config.get('model_id')
        if model_id is None:
            factory=model_config.get('_model_factory','lewm')
            label=train_config.get('purpose') or factory
            model_id=re.sub(r'[^a-zA-Z0-9._-]+','-',label).strip('.-')
            if not model_id:model_id='model'
            if len(model_id)>128:model_id=model_id[:110]+'-'+hashlib.sha256(label.encode()).hexdigest()[:12]
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}',model_id):raise ValueError('Invalid model_id')
    bundle=store_root(root)/model_id/weight_hash
    source=state.get('source_code',{'commit':None,'branch':None,'dirty':None})
    def build(stage):
        _copy(checkpoint,stage/'inference.pt',weight_hash)
        write_json(stage/'model_config.json',model_config);write_json(stage/'train_config.json',train_config)
        files={name:sha256(stage/name) for name in ['inference.pt','model_config.json','train_config.json']}
        commit=source.get('commit')
        # A clean recorded commit can be bundled without guessing which source
        # tree produced an old or dirty checkpoint.
        if source.get('dirty') is False and isinstance(commit,str) and re.fullmatch(r'[0-9a-f]{40,64}',commit):
            target=stage/'source.zip'
            result=subprocess.run(['git','-C',str(Path(__file__).resolve().parents[1]),'archive','--format=zip',f'--output={target}',commit],capture_output=True)
            if result.returncode==0:files['source.zip']=sha256(target)
            elif target.exists():target.unlink()
        write_json(stage/'manifest.json',{'schema_version':1,'model_id':model_id,'version':weight_hash,
            'created_utc':datetime.now(timezone.utc).isoformat(),'seed':train_config.get('seed'),
            'update':state.get('update'),'model_factory':model_config.get('_model_factory','memorymaze_lewm.model:create_model'),
            'architecture_hash':hashlib.sha256(json.dumps(model_config,sort_keys=True).encode()).hexdigest(),
            'source_code':source,'source_archive_available':'source.zip' in files,
            'split_hash':state.get('signature',{}).get('split_hash'),'files':files})
    manifest=_publish(bundle,build)
    if manifest['version']!=weight_hash:raise ValueError('Existing archive identity mismatch')
    if probe:
        p_hash=sha256(probe);m_hash=sha256(metrics)
        identity=hashlib.sha256((p_hash+m_hash).encode()).hexdigest()
        evaluation_dir=bundle/'evaluations'/identity
        def build_evaluation(stage):
            probe_name='probe'+probe.suffix
            _copy(probe,stage/probe_name,p_hash);_copy(metrics,stage/'metrics.json',m_hash)
            write_json(stage/'manifest.json',{'schema_version':1,'checkpoint_hash':weight_hash,
                'segments_hash':evaluation.get('provenance',{}).get('segments_hash'),
                'probe_binding':'verified' if evaluation.get('probe_sha256') else 'legacy-unverified',
                'files':{probe_name:p_hash,'metrics.json':m_hash}})
        _publish(evaluation_dir,build_evaluation)
    return bundle


def list_models(root=None,verify=False):
    rows=[]
    for path in sorted(store_root(root).glob('*/*/manifest.json')):
        if path.parent.name.startswith('.'):continue
        record=verify_bundle(path.parent) if verify else read_json(path)
        evaluations=[p for p in (path.parent/'evaluations').glob('*/manifest.json') if not p.parent.name.startswith('.')]
        if verify:
            for evaluation in evaluations:verify_bundle(evaluation.parent)
        rows.append({**record,'path':str(path.parent),'evaluations':len(evaluations)})
    return rows


def scan_runs(runs,root=None):
    result={'archived':[],'skipped':[]}
    for metrics in sorted(Path(runs).rglob('metrics.json')):
        probe=metrics.with_name('probe.npz')
        if not probe.exists():continue
        try:
            record=read_json(metrics);checkpoint=record.get('provenance',{}).get('checkpoint')
            if not checkpoint or not Path(checkpoint).is_file():raise ValueError('Original checkpoint unavailable')
            result['archived'].append(str(archive_model(checkpoint,root,probe=probe,metrics=metrics)))
        except (OSError,ValueError,KeyError,EOFError,pickle.UnpicklingError,RuntimeError) as exc:
            result['skipped'].append({'metrics':str(metrics),'reason':str(exc)})
    return result


def archive_probe(probe_dir):
    probe_dir=Path(probe_dir);record=read_json(probe_dir/'metrics.json')
    checkpoint=record.get('provenance',{}).get('checkpoint')
    if not checkpoint or not Path(checkpoint).is_file():
        import warnings
        result={'status':'skipped','reason':'Original checkpoint unavailable; run model-archive where the checkpoint exists'}
        warnings.warn(result['reason'],RuntimeWarning)
    else:
        bundle=archive_model(checkpoint,probe=probe_dir/'probe.npz',metrics=probe_dir/'metrics.json')
        result={'status':'archived','path':str(bundle)}
    write_json(probe_dir/'archive.json',result)
    return result
