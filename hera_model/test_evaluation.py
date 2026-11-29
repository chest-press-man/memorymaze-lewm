"""CPU-only tests for HERA 5-D guard rails. No pretrained weights/data required."""
import copy
import json

import numpy as np
import pytest

from hera_model import evaluate_controlled as ev


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')
    return path


@pytest.fixture
def fixtures(tmp_path):
    records=[]
    for split in ev.SPLITS:
        count=ev.EXPECTED[split]
        extra={'probe_train':82, 'probe_val':26, 'test':38}[split]
        for i in range(count+extra):
            ident=f'{split}_{i:04}'
            records.append({'segment_id':f'{ident}:10','episode_id':ident,'origin':10,
                            'object_id':0,'split':split,'horizons':ev.STEPS,
                            'visibility':['visible']*51,
                            'review_status':'approved' if i<count else 'rejected'})
    proto=write(tmp_path/'protocol.json',{'segments':records,
                                         'approved':[208,72,156],'steps':ev.STEPS})
    local=copy.deepcopy(records)
    for seg in local:seg['path']=f'/different/machine/data/{seg["episode_id"]}.npz'
    segments=write(tmp_path/'segments.json',{'segments':local})
    baseline=write(tmp_path/'baseline.json',{
        'horizons':ev.STEPS,
        'model':{str(k):{'mean_l2':2+k*.02,'episodes':156,'segments':156} for k in ev.STEPS},
        'provenance':{'horizons':ev.STEPS,'max_step':50,'attempted_segments':436,
                      'successful_segments':436,'failures':[]},
        'probe_train_episodes':208,'probe_val_episodes':72,'test_episodes':156})
    return tmp_path, segments, proto, baseline


def test_preflight_matches_baseline_despite_different_acquisition_paths(fixtures):
    _,segments,proto,baseline=fixtures
    result=ev.preflight(segments,proto,baseline)
    assert result['status']=='PASS' and result['approved_segments']==436


def test_preflight_blocks_modified_review_decisions(fixtures):
    _,segments,proto,baseline=fixtures
    d=json.loads(segments.read_text())
    d['segments'][0]['review_status']='rejected'
    write(segments,d)
    with pytest.raises(ValueError,match='differs'):
        ev.preflight(segments,proto,baseline)


def test_preflight_blocks_modified_visibility(fixtures):
    _,segments,proto,baseline=fixtures
    d=json.loads(segments.read_text())
    d['segments'][0]['visibility'][22]='hidden'
    write(segments,d)
    with pytest.raises(ValueError,match='differs'):
        ev.preflight(segments,proto,baseline)


def test_preflight_blocks_duplicates(fixtures):
    _,segments,proto,baseline=fixtures
    d=json.loads(segments.read_text())
    d['segments'][1]['segment_id']=d['segments'][0]['segment_id']
    write(segments,d)
    with pytest.raises(ValueError,match='Duplicate segment_id'):
        ev.preflight(segments,proto,baseline)


def test_preflight_blocks_incomplete_baseline_reference(fixtures):
    _,segments,proto,baseline=fixtures
    d=json.loads(baseline.read_text())
    d['provenance']['successful_segments']=435
    write(baseline,d)
    with pytest.raises(ValueError,match='full 436'):
        ev.preflight(segments,proto,baseline)


def test_training_preflight_rejects_incomplete_run(fixtures):
    tmp, *_ = fixtures
    run=tmp/'hera_run'
    write(run/'training_summary.json',{'completed':False,'updates':250,'configured_updates':10000})
    write(run/'config.json',{})
    with pytest.raises(ValueError,match='finish all 10,000'):
        ev.check_complete_training(run)


def create_rollout(tmp, segments, num_drop=0):
    approved=[s for s in json.loads(segments.read_text())['segments'] if s['review_status']=='approved']
    root=tmp/'evaluation'/'latents';root.mkdir(parents=True)
    provenance={'attempted_segments':436, 'successful_segments':436-num_drop,
                'failures':[] if not num_drop else [{'segment_id':'failed'}],
                'segments_hash':ev.sha256(segments), 'max_step':50,'horizons':ev.STEPS,
                'input_policy':'initial RGB 3 frames only; no future RGB/GT passed to adapter',
                'checkpoint_hash':'fake_hera_checkpoint'}
    write(root/'provenance.json',provenance)
    for split in ev.SPLITS:
        rows=[]
        for s in approved:
            if s['split'] != split:continue
            rows.extend((s['segment_id'],s['episode_id'],h) for h in ev.STEPS)
        if num_drop and split == 'test':rows=rows[:-51]
        np.savez_compressed(root/f'{split}.npz',
                            episode=np.array([a[1] for a in rows]),
                            segment=np.array([a[0] for a in rows]),
                            horizon=np.array([a[2] for a in rows]),
                            review_status=np.array(['approved']*len(rows)),
                            latent_source=np.array(['observed' if a[2]==0 else 'predicted' for a in rows]))
    return root


def test_rollout_coverage_blocks_435_successful_segments(fixtures):
    tmp,segments,proto,_=fixtures
    path=create_rollout(tmp,segments,num_drop=1)
    with pytest.raises(ValueError,match='Not all 436'):
        ev.check_rollout_outputs(path,ev.reviewed_set(segments,proto),segments)


def test_rollout_coverage_checks_all_51_steps(fixtures):
    tmp,segments,proto,_=fixtures
    path=create_rollout(tmp,segments)
    result=ev.check_rollout_outputs(path,ev.reviewed_set(segments,proto),segments)
    assert result['successful_segments']==436
    with np.load(path/'test.npz') as f:d={k:f[k] for k in f.files}
    d['horizon'][-1]=49
    np.savez_compressed(path/'test.npz',**d)
    with pytest.raises(ValueError,match='missing/duplicate steps'):
        ev.check_rollout_outputs(path,ev.reviewed_set(segments,proto),segments)


def test_compare_produces_step0_separated_json_csv_plot(fixtures):
    tmp,segments,proto,baseline=fixtures
    path=create_rollout(tmp,segments)
    hera_report={
        'horizons':ev.STEPS,
        'model':{str(k):{'mean_l2':1+k*.01,'episodes':156,'segments':156} for k in ev.STEPS},
        'provenance':json.loads((path/'provenance.json').read_text()),
        'probe_train_episodes':208,'probe_val_episodes':72,'test_episodes':156}
    p=write(tmp/'evaluation'/'probe'/'metrics.json',hera_report)
    result=ev.compare(p,baseline,segments,proto,tmp/'evaluation'/'comparison')
    assert result['status']=='PASS'
    assert result['step50']['hera_minus_baseline'] < 0
    assert (tmp/'evaluation'/'comparison'/'comparison.png').is_file()
    assert (tmp/'evaluation'/'comparison'/'comparison.csv').is_file()
    assert len(json.loads((tmp/'evaluation'/'comparison'/'comparison.json').read_text())['steps'])==51


def test_compare_refuses_overwrite(fixtures):
    tmp,segments,proto,baseline=fixtures
    path=create_rollout(tmp,segments)
    hera={'horizons':ev.STEPS,'model':{},'provenance':{'checkpoint_hash':'fake_hera_checkpoint'}}
    metrics=write(tmp/'evaluation'/'probe'/'metrics.json',hera)
    out=tmp/'evaluation'/'comparison';out.mkdir()
    (out/'important.txt').write_text('do not overwrite')
    with pytest.raises(FileExistsError):
        ev.compare(metrics,baseline,segments,proto,out)
