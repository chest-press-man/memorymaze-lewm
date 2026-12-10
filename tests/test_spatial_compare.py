import numpy as np
import pytest
from scripts.spatial_compare import paired_summary


def data(offset=0):
    return dict(episode=np.array(['a','a','b','b']),segment=np.array(['a','a','b','b']),
                horizon=np.array([1,50,1,50]),source_step=np.array([11,60,21,70]),object_id=np.array([0,0,1,1]),
                target=np.zeros((4,2)),error=np.array([1.,3.,2.,4.])+offset)


def test_paired_summary_means_difference_and_bootstrap():
    x=paired_summary(data(),data(-.5))
    assert x['future_1_50']['control_l2']==2.5
    assert x['future_1_50']['candidate_l2']==2.
    assert x['future_1_50']['candidate_minus_control']==-.5
    assert x['future_1_50']['bootstrap_95_ci']==[-.5,-.5]


def test_comparison_refuses_different_cohort_or_targets():
    a=data();b=data();b['target'][0,0]=1
    with pytest.raises(ValueError):paired_summary(a,b)
    b=data();b['source_step'][0]+=1
    with pytest.raises(ValueError):paired_summary(a,b)


def test_preflight_detects_replaced_segment_manifest(tmp_path):
    import json
    import hashlib
    from scripts.spatial_preflight import verify_manifest_hashes
    (tmp_path/'data').mkdir();run=tmp_path/'runs/baseline500_001';(run/'latents').mkdir(parents=True)
    for name in ['splits.json','segments_reviewed.json']:(tmp_path/'data'/name).write_text('{}')
    digest=hashlib.sha256(b'{}').hexdigest()
    (run/'config.json').write_text(json.dumps({'signature':{'split_hash':digest}}))
    (run/'latents/provenance.json').write_text(json.dumps({'segments_hash':digest}))
    verify_manifest_hashes(tmp_path)
    (tmp_path/'data/segments_reviewed.json').write_text('{"replacement":true}')
    with pytest.raises(ValueError):verify_manifest_hashes(tmp_path)


def test_batch_rejects_existing_root_before_work_or_log_overwrite(tmp_path):
    import subprocess
    from pathlib import Path
    import shutil
    scripts=tmp_path/'scripts';scripts.mkdir()
    shutil.copy(Path(__file__).parents[1]/'scripts/spatial_batch.sh',scripts)
    (scripts/'cluster_run.sh').write_text('touch unexpected_work; exit 97\n')
    out=tmp_path/'existing';out.mkdir();log=out/'control.log';log.write_text('preserve')
    result=subprocess.run(['bash',str(scripts/'spatial_batch.sh'),'smoke','unused',str(out)],capture_output=True)
    assert result.returncode==2
    assert log.read_text()=='preserve'
    assert not (tmp_path/'unexpected_work').exists()


def test_final_report_refuses_incomplete_training(tmp_path):
    import json
    from scripts.spatial_compare import write_report
    for arm in ['control','a','b','c']:
        train=tmp_path/arm/'train';train.mkdir(parents=True)
        (train/'training_summary.json').write_text(json.dumps({'completed':False,'updates':10}))
    with pytest.raises(ValueError,match='10,000'):write_report(tmp_path,{})


def test_final_report_contains_method_results_and_plot(tmp_path):
    import json
    from scripts.spatial_compare import write_report
    for arm in ['control','a','b','c']:
        for sub in ['train','probe','observed_diagnostic']:(tmp_path/arm/sub).mkdir(parents=True)
        train=tmp_path/arm/'train'
        (train/'training_summary.json').write_text(json.dumps({'completed':True,'updates':10000,
            'eligible_std_floor':.1,'elapsed_seconds':20.,'peak_gpu_allocated_bytes':1024**3}))
        (train/'training.jsonl').write_text(json.dumps({'update':10000,'validation_mse':.1,'validation_latent_std':1.})+'\n')
        (tmp_path/arm/'probe/metrics.json').write_text(json.dumps({'model':{str(i):{'mean_l2':1.} for i in range(51)}}))
        (tmp_path/arm/'observed_diagnostic/metrics.json').write_text(json.dumps({'test_mean_l2':.5}))
    c={a:paired_summary(data(),data(-.5)) for a in ['a','b','c']}
    write_report(tmp_path,c)
    text=(tmp_path/'report.md').read_text()
    assert all(f'## {i}.' in text for i in range(6))
    assert '1.0000' in text and 'image[22]' in text
    assert '네 군 10,000 추가 update·Probe·고정 평가 완료' in text
    assert '10,000-update 비교 결과는 아직 없음' not in text
    assert (tmp_path/'comparison.png').stat().st_size>1000
