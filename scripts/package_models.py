"""Build portable, verified model ZIPs for GitHub Releases (no raw episodes)."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

import numpy as np
import torch

from memorymaze_lewm.io import read_json,write_json,sha256
from memorymaze_lewm.model import load_adapter
from memorymaze_lewm.probe import predict
from memorymaze_lewm.registry import list_models,source_state


def public_metadata(value):
    if isinstance(value,dict):return {k:public_metadata(v) for k,v in value.items()}
    if isinstance(value,list):return [public_metadata(v) for v in value]
    if isinstance(value,str) and (value.startswith(('/', '\\\\')) or (len(value)>2 and value[1]==':' and value[2] in '/\\')):
        return value.replace('\\','/').rstrip('/').rsplit('/',1)[-1]
    return value


def package_models(store,out,code_ref,snapshot=None):
    out=Path(out)
    if out.exists():raise FileExistsError('Release output must be new')
    rows=list_models(store,verify=True)
    if not rows:raise ValueError('No archived models')
    out.mkdir(parents=True);torch.set_num_threads(3)
    entries=[]
    for row in rows:
        bundle=Path(row['path']);original=bundle/'inference.pt'
        with tempfile.TemporaryDirectory(dir=out,prefix='.package-') as work:
            work=Path(work);state=torch.load(original,map_location='cpu',weights_only=False)
            keys=['model','model_config','config','action_stats','initialization','update','source_code']
            payload={k:(state[k] if k=='model' else public_metadata(state[k])) for k in keys if k in state}
            exported=work/'inference.pt';torch.save(payload,exported)
            public_hash=sha256(exported)
            check=torch.load(exported,map_location='cpu',weights_only=False)
            assert state['model'].keys()==check['model'].keys()
            for key in state['model']:torch.testing.assert_close(state['model'][key],check['model'][key],rtol=0,atol=0)
            write_json(work/'model_config.json',payload['model_config']);write_json(work/'train_config.json',payload.get('config',{}))
            a=load_adapter(original,'cpu');b=load_adapter(exported,'cpu')
            images=np.zeros((3,64,64,3),np.uint8);past=np.eye(6,dtype=np.float32)[:2];future=np.eye(6,dtype=np.float32)[2:5]
            za=a.rollout(images,past,future);zb=b.rollout(images,past,future)
            np.testing.assert_array_equal(za,zb)
            evaluations=[]
            for ep in sorted((bundle/'evaluations').glob('*/manifest.json')):
                if ep.parent.name.startswith('.'):continue
                e=read_json(ep);probe_name=next(k for k in e['files'] if k.startswith('probe.'))
                dest=work/'evaluations'/ep.parent.name;dest.mkdir(parents=True)
                shutil.copyfile(ep.parent/probe_name,dest/probe_name)
                metrics=public_metadata(read_json(ep.parent/'metrics.json'))
                metrics.setdefault('provenance',{}).update(checkpoint='inference.pt',checkpoint_hash=public_hash,
                    original_checkpoint_hash=row['version'])
                metrics['probe_sha256']=sha256(dest/probe_name)
                write_json(dest/'metrics.json',metrics)
                kind=metrics.get('evaluation_kind','relative_position' if probe_name=='probe.npz' else 'unspecified')
                runtime='hash_verified'
                if kind=='relative_position' and probe_name=='probe.npz':
                    with np.load(dest/probe_name,allow_pickle=False) as f:probe={k:f[k] for k in f.files}
                    q=predict(probe,zb)
                    assert q.shape==(3,2) and np.isfinite(q).all();runtime='position_probe_output_verified'
                if kind=='unspecified':raise ValueError('Evaluation kind is required for non-position probes')
                evaluations.append({'directory':str(dest.relative_to(work)),'kind':kind,'probe':probe_name,
                    'original_binding':e.get('probe_binding','legacy-unverified'),'runtime_check':runtime})
            if len(evaluations)==1 and evaluations[0]['kind']=='relative_position':
                ep=work/evaluations[0]['directory']
                shutil.copyfile(ep/'probe.npz',work/'probe.npz');shutil.copyfile(ep/'metrics.json',work/'metrics.json')
            files={str(p.relative_to(work)):sha256(p) for p in work.rglob('*') if p.is_file()}
            manifest={'model_id':row['model_id'],'seed':row['seed'],'checkpoint_update':row['update'],
                'original_checkpoint_sha256':row['version'],'distributed_checkpoint_sha256':public_hash,
                'runtime_code_commit':code_ref,'training_source':public_metadata(row['source_code']),
                'metadata_policy':'optimizer/RNG removed; private filesystem paths reduced to basenames; model tensors unchanged',
                'runtime_validation':'original/distributed 3-step rollout exactly equal',
                'evaluations':evaluations,'files':files}
            write_json(work/'manifest.json',manifest)
            (work/'README.md').write_text(f'''# {row['model_id']} / seed {row['seed']}

학습된 모델입니다. 사용을 위해 재학습할 필요 없습니다.

- 복원 코드 commit: {code_ref}
- 원본 체크포인트 hash: {row['version']}
- 배포 체크포인트 hash: {public_hash}
- 추론용으로 optimizer/RNG를 제외하고 개인 경로를 정리했습니다. 모델 tensor는 동일하고 원본/배포본 3-step 예측 일치를 검증했습니다.
- 완료된 Probe는 evaluations 하위에 있습니다. 포함된 평가 종류: {', '.join(e['kind'] for e in evaluations) or '없음'}. 단일 위치 평가이면 최상위 probe.npz도 제공합니다.
- 학습 당시 코드 출처는 manifest.training_source를 확인하세요. 모르는 출처를 현재 commit으로 소급 확정하지 않았습니다.
- ZIP을 푼 뒤 배포 코드의 load_adapter('inference.pt', device)와 probe.predict를 사용하세요. 조건에 맞는 초기 RGB3장/실행 action2개/미래 action을 전달합니다.
- 데이터가 필요하면 기존 baseline500-v2 Release의 data-access 안내를 따르세요. 원본 NPZ는 포함하지 않았습니다.
''')
            name=f"{row['model_id']}-seed{row['seed']}-{row['version'][:12]}.zip"
            with zipfile.ZipFile(out/name,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as archive:
                for file in sorted(work.rglob('*')):
                    if file.is_file():archive.write(file,str(file.relative_to(work)))
            entries.append({'model_id':row['model_id'],'seed':row['seed'],'asset':name,
                'sha256':sha256(out/name),'bytes':(out/name).stat().st_size,
                'original_checkpoint_sha256':row['version'],'distributed_checkpoint_sha256':public_hash,'evaluation_kinds':[e['kind'] for e in evaluations]})
            print('PACKAGED',name,flush=True)
            del a,b,state,payload,check;gc.collect()
    seen_included=any('seen_red_experience' in e['evaluation_kinds'] for e in entries)
    result={'runtime_code_commit':code_ref,'models':entries,'seen_probe_status':'included' if seen_included else 'not_included'}
    if snapshot:write_json(out/'SOURCE_SNAPSHOT.json',snapshot)
    write_json(out/'MODEL_INDEX.json',result)
    lines=['# 팀 공유 모델 다운로드 안내','',f'총 {len(entries)}개 버전. 복원 코드 commit: `{code_ref}`.','',
           '각 ZIP은 학습된 가중치·모델/학습 설정·완료된 위치 Probe·평가 결과·파일 hash를 포함합니다. 새 경험 Probe는 포함하지 않습니다.','',
           '| 모델 ID | seed | 다운로드 파일 |','|---|---:|---|']
    for e in entries:lines.append(f"| {e['model_id']} | {e['seed']} | {e['asset']} |")
    lines+=['','1. 이 Release의 코드 버전을 받습니다.','2. 원하는 모델 ZIP을 내려받아 풉니다.','3. SHA256SUMS.txt로 ZIP hash를 확인합니다.','4. inference.pt와 같은 묶음의 probe.npz를 사용합니다. 모델마다 Probe가 다릅니다.','',
            '상세 API: memorymaze_lewm.model.load_adapter 및 memorymaze_lewm.probe.predict. 추가 학습 없이 추론할 수 있습니다.','',
            '원본 데이터 획득 안내: https://github.com/chest-press-man/memorymaze-lewm/releases/tag/baseline500-v2',
            '학습 source가 미확인인 legacy 모델은 그대로 표시했습니다. runtime code commit은 이 배포에서 복원 검증한 코드이며 학습 당시 코드라는 뜻이 아닙니다.']
    (out/'README_KO.md').write_text('\n'.join(lines)+'\n')
    (out/'SHA256SUMS.txt').write_text(''.join(f"{sha256(p)}  {p.name}\n" for p in sorted(out.iterdir()) if p.is_file() and p.name!='SHA256SUMS.txt'))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--store',required=True,type=Path);parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--source-snapshot',type=Path)
    args=parser.parse_args()
    snapshot=None
    if args.source_snapshot:
        from scripts.source_snapshot import verify_snapshot
        snapshot=read_json(args.source_snapshot)
        commit=verify_snapshot(Path(__file__).resolve().parents[1],snapshot)
    else:
        source=source_state()
        if not source['commit'] or source['dirty']:raise RuntimeError('Clean Git source or a verified --source-snapshot is required')
        commit=source['commit']
    package_models(args.store,args.out,commit,snapshot)


if __name__=='__main__':main()
