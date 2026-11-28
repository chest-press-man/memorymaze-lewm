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
