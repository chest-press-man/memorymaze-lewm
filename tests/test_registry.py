import json
from pathlib import Path
import pytest
import torch
from memorymaze_lewm.io import sha256
from memorymaze_lewm.registry import archive_model,list_models,scan_runs


def assets(tmp_path):
    source=tmp_path/'source';source.mkdir()
    checkpoint=source/'inference.pt'
    torch.save({'model':{'x':torch.tensor([1.])},'model_config':{'_model_factory':'team.rlewm:build'},
                'config':{'seed':42,'model_id':'r-lewm'},'update':10000},checkpoint)
    probe=source/'probe.npz';probe.write_bytes(b'probe1')
    metrics=source/'metrics.json';metrics.write_text(json.dumps({'provenance':{'checkpoint':str(checkpoint),'checkpoint_hash':sha256(checkpoint),'segments_hash':'abc'},'probe_sha256':sha256(probe)}))
    return checkpoint,probe,metrics


def test_archives_weights_and_multiple_evaluations_without_overwriting(tmp_path):
    c,p,m=assets(tmp_path);store=tmp_path/'models'
    bundle=archive_model(c,store,probe=p,metrics=m)
    original=(bundle/'manifest.json').read_bytes()
    assert (bundle/'inference.pt').read_bytes()==c.read_bytes()
    assert archive_model(c,store,probe=p,metrics=m)==bundle
    p.write_bytes(b'probe2');d=json.loads(m.read_text());d['probe_sha256']=sha256(p);m.write_text(json.dumps(d));archive_model(c,store,probe=p,metrics=m)
    assert (bundle/'manifest.json').read_bytes()==original
    assert len(list((bundle/'evaluations').glob('*/manifest.json')))==2
    rows=list_models(store,verify=True)
    assert len(rows)==1 and rows[0]['model_id']=='r-lewm' and rows[0]['evaluations']==2
    assert rows[0]['source_code']['commit'] is None


def test_rejects_wrong_probe_model_and_unsafe_names(tmp_path):
    c,p,m=assets(tmp_path)
    d=json.loads(m.read_text());d['provenance']['checkpoint_hash']='wrong';m.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='checkpoint'):archive_model(c,tmp_path/'models',probe=p,metrics=m)
    with pytest.raises(ValueError):archive_model(c,tmp_path/'models',model_id='../escape')
    with pytest.raises(ValueError):archive_model(c,tmp_path/'models',probe=p)


def test_tampering_is_detected_and_never_overwritten(tmp_path):
    c,p,m=assets(tmp_path);store=tmp_path/'models';bundle=archive_model(c,store)
    (bundle/'inference.pt').write_bytes(b'corrupt')
    with pytest.raises(ValueError):list_models(store,verify=True)
    with pytest.raises(ValueError):archive_model(c,store)
    assert (bundle/'inference.pt').read_bytes()==b'corrupt'


def test_scans_legacy_runs_and_reports_missing_checkpoint(tmp_path):
    c,p,m=assets(tmp_path);root=tmp_path/'runs';run=root/'one/probe';run.mkdir(parents=True)
    (run/'probe.npz').write_bytes(p.read_bytes());(run/'metrics.json').write_bytes(m.read_bytes())
    result=scan_runs(root,tmp_path/'models');assert len(result['archived'])==1
    c.unlink();result=scan_runs(root,tmp_path/'other');assert result['skipped'] and not result['archived']


def test_export_automatically_archives_and_preserves_source(tmp_path,monkeypatch):
    import sys
    from memorymaze_lewm.__main__ import main
    c,p,m=assets(tmp_path);state=torch.load(c,weights_only=False)
    state.update(action_stats={},initialization={},source_code={'commit':'abc','dirty':True})
    torch.save(state,c);store=tmp_path/'store';monkeypatch.setenv('LEWM_MODEL_STORE',str(store))
    output=tmp_path/'export.pt';monkeypatch.setattr(sys,'argv',['lewm','export','--checkpoint',str(c),'--out',str(output)])
    main()
    rows=list_models(store,verify=True)
    assert len(rows)==1 and rows[0]['source_code']['commit']=='abc'
    assert rows[0]['evaluations']==0


def test_probe_automatically_links_archive(tmp_path,monkeypatch):
    import numpy as np
    from memorymaze_lewm.evaluate import run_probe
    from memorymaze_lewm.io import write_json
    c,p,m=assets(tmp_path);latents=tmp_path/'latents';latents.mkdir()
    write_json(latents/'provenance.json',json.loads(m.read_text())['provenance'])
    rng=np.random.default_rng(42)
    for split in ['probe_train','probe_val','test']:
        z=rng.normal(size=(12,2));h=np.tile(np.arange(6),2)
        np.savez(latents/f'{split}.npz',latent=z,target=z*.3,
            episode=np.repeat([split+'a',split+'b'],6),segment=np.repeat([split+'a',split+'b'],6),
            horizon=h,source_step=h,object_id=np.zeros(12,int),visibility=np.repeat('hidden',12),review_status=np.repeat('approved',12))
    store=tmp_path/'store';monkeypatch.setenv('LEWM_MODEL_STORE',str(store))
    out=tmp_path/'probe';run_probe(latents,out)
    assert list_models(store,verify=True)[0]['evaluations']==1
    assert json.loads((out/'archive.json').read_text())['status']=='archived'


def test_rejects_probe_different_from_metrics_hash(tmp_path):
    c,p,m=assets(tmp_path);p.write_bytes(b'wrong-probe')
    with pytest.raises(ValueError,match='Probe file'):archive_model(c,tmp_path/'models',probe=p,metrics=m)


def test_changed_resume_source_never_claims_original_clean_commit():
    from memorymaze_lewm.registry import resumed_source
    old={'commit':'a'*40,'dirty':False};new={'commit':'b'*40,'dirty':False}
    changed=resumed_source(old,new)
    assert changed['commit'] is None and changed['history']==[old,new]
    assert resumed_source(old,old)==old
    assert resumed_source(None,new)['commit'] is None


def test_catalog_ignores_unpublished_evaluation_staging(tmp_path):
    c,p,m=assets(tmp_path);store=tmp_path/'models';bundle=archive_model(c,store)
    staging=bundle/'evaluations/.staging-test';staging.mkdir(parents=True)
    (staging/'manifest.json').write_text('{}')
    assert list_models(store,verify=True)[0]['evaluations']==0


def test_legacy_purpose_separates_different_methods(tmp_path):
    c,p,m=assets(tmp_path);state=torch.load(c,weights_only=False)
    state['config']={'seed':42,'purpose':'dense-only'};torch.save(state,c)
    first=archive_model(c,tmp_path/'models')
    state['config']['purpose']='pooling-only';torch.save(state,c)
    second=archive_model(c,tmp_path/'models')
    assert first.parent.name=='dense-only' and second.parent.name=='pooling-only'
