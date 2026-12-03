import json
from pathlib import Path
import zipfile
import numpy as np
import torch
import pytest
from memorymaze_lewm.model import create_model
from memorymaze_lewm.registry import archive_model
from memorymaze_lewm.io import sha256
from scripts.package_models import package_models


def test_portable_release_preserves_model_and_probe_without_private_paths(tmp_path):
    cfg={'_model_factory':'tests.model_factories:build'};model=create_model(cfg)
    c=tmp_path/'source.pt'
    torch.save({'model':model.state_dict(),'model_config':cfg,
                'config':{'model_id':'demo','seed':42,'history':3,'image_size':224},
                'action_stats':{'mean':[0]*6,'std':[1]*6},'initialization':{'source':'/home/private/weights.pt'},
                'optimizer':{'not_for_inference':True},'update':10},c)
    p=tmp_path/'probe.npz';np.savez(p,mean=np.zeros(1),std=np.ones(1),coef=np.ones((1,2)),bias=np.zeros(2))
    m=tmp_path/'metrics.json';m.write_text(json.dumps({'provenance':{'checkpoint':str(c),'checkpoint_hash':sha256(c),'segments_path':'/home/private/data/segments.json'},'probe_sha256':sha256(p)}))
    archive_model(c,tmp_path/'store',probe=p,metrics=m)
    result=package_models(tmp_path/'store',tmp_path/'release','a'*40)
    assert len(result['models'])==1
    entry=result['models'][0];target=tmp_path/'unpacked'
    with zipfile.ZipFile(tmp_path/'release'/entry['asset']) as z:z.extractall(target)
    state=torch.load(target/'inference.pt',weights_only=False)
    assert 'optimizer' not in state and state['initialization']['source']=='weights.pt'
    torch.testing.assert_close(state['model']['offset'],model.state_dict()['offset'])
    metadata=(target/'metrics.json').read_text()
    assert '/home/private' not in metadata and str(c) not in metadata
    assert json.loads(metadata)['provenance']['checkpoint_hash']==sha256(target/'inference.pt')
    assert (target/'probe.npz').read_bytes()==p.read_bytes()
    with pytest.raises(FileExistsError):package_models(tmp_path/'store',tmp_path/'release','a'*40)


def test_empty_store_does_not_publish_fake_release(tmp_path):
    with pytest.raises(ValueError):package_models(tmp_path/'empty',tmp_path/'release','a'*40)
