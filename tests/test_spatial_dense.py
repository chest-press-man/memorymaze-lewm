import copy
import torch
import pytest
from memorymaze_lewm.model import create_model
from memorymaze_lewm.spatial_dense import build_model, pool_regions, block_masks
from memorymaze_lewm.io import read_json
from pathlib import Path


def config():
    c=read_json(Path(__file__).parents[1]/'memorymaze_lewm/default_model.json')
    c['action_encoder']['input_dim']=6
    return c


def test_regions_use_original_grid():
    x=torch.arange(256.).view(1,256,1)
    r=pool_regions(x)
    grid=x.view(16,16)
    assert torch.equal(r[0,:,0],torch.stack([grid[:8,:8].mean(),grid[:8,8:].mean(),grid[8:,:8].mean(),grid[8:,8:].mean()]))
    with pytest.raises(ValueError):pool_regions(x[:,:255])


def test_fusion_preserves_baseline_and_inference_contract():
    torch.set_num_threads(2)
    c=config();base=create_model(c).eval()
    c['spatial_dense']={'pooling':True,'dense':False}
    new=build_model(c).eval();new.load_state_dict(base.state_dict(),strict=False)
    pixels=torch.randn(1,3,3,224,224);actions=torch.randn(1,3,6)
    with torch.no_grad():
        a=base.encode({'pixels':pixels,'action':actions})
        b=new.encode({'pixels':pixels,'action':actions})
        torch.testing.assert_close(a['emb'],b['emb'],rtol=0,atol=0)
        torch.testing.assert_close(base.predict(a['emb'],a['act_emb']),new.predict(b['emb'],b['act_emb']),rtol=0,atol=0)


def test_official_image_blocks_reproducible_disjoint_nonempty():
    a=block_masks(4,16,torch.Generator().manual_seed(42))
    b=block_masks(4,16,torch.Generator().manual_seed(42))
    for x,y in zip(a,b):assert torch.equal(x,y)
    enc,pred=a
    assert enc.shape[0]==pred.shape[0]==4
    assert enc.shape[1]>0 and pred.shape[1]>0
    for e,p in zip(enc,pred):assert not set(e.tolist())&set(p.tolist())


def test_dense_teacher_gradient_ema_rng_and_export():
    torch.set_num_threads(2)
    c=config();c['spatial_dense']={'pooling':True,'dense':True}
    model=build_model(c);model.sync_teacher_from_student();model.train()
    assert not model.teacher.training
    assert all(not p.requires_grad for p in model.teacher.parameters())
    state=torch.get_rng_state().clone()
    value,logs=model.auxiliary_loss(torch.randn(2,4,3,224,224),update=250)
    # Input generation above consumes RNG; isolate the auxiliary call itself.
    pixels=torch.randn(2,4,3,224,224);state=torch.get_rng_state().clone()
    value,logs=model.auxiliary_loss(pixels,update=250)
    assert torch.equal(state,torch.get_rng_state())
    value.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.encoder.parameters())
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.patch_predictor.parameters())
    assert all(p.grad is None for p in model.teacher.parameters())
    teacher=next(model.teacher.parameters());student=next(model.encoder.parameters())
    before=teacher.detach().clone()
    with torch.no_grad():student.add_(1.)
    model.after_optimizer_step()
    torch.testing.assert_close(teacher,before*.996+student.detach()*.004)
    model.eval();state=model.state_dict();restored=build_model(c);restored.load_state_dict(state)
    model.train();restored.train()
    torch.testing.assert_close(model.auxiliary_loss(pixels,251)[0],restored.auxiliary_loss(pixels,251)[0],rtol=0,atol=0)
    model.eval();export_state,export_config=model.inference_state(c)
    assert not any(k.startswith(('teacher.','patch_predictor.')) for k in export_state)
    inference=build_model(export_config).eval();inference.load_state_dict(export_state,strict=True)
    with torch.no_grad():
        torch.testing.assert_close(model.encode({'pixels':pixels[:,:3]})['emb'],inference.encode({'pixels':pixels[:,:3]})['emb'],rtol=0,atol=0)


def test_dense_training_resume_and_export(tmp_path):
    import numpy as np
    from memorymaze_lewm.io import write_json
    from memorymaze_lewm.train import train
    from memorymaze_lewm.model import load_adapter
    c=config();c['encoder'].update(image_size=32,patch_size=8)
    c['predictor'].update(depth=1,heads=3,dim_head=64,mlp_dim=192,dropout=0.)
    c['projector']['hidden_dim']=192;c['pred_proj']['hidden_dim']=192
    torch.manual_seed(42);base=create_model(c)
    initial=tmp_path/'initial.pt';torch.save({'model_config':c,'model':base.state_dict()},initial)
    paths=[]
    for i in range(2):
        p=tmp_path/f'episode{i}.npz';paths.append(str(p))
        rng=__import__('numpy').random.default_rng(i)
        np.savez(p,image=rng.integers(0,256,(8,64,64,3),dtype=np.uint8),
                 action=np.concatenate([np.zeros((1,6)),np.eye(6)[np.arange(7)%6]]),
                 targets_vec=np.zeros((8,3,2)),targets_pos=np.zeros((8,3,2)),
                 reset=np.zeros(8,bool),terminal=np.zeros(8,bool))
    split=tmp_path/'splits.json';write_json(split,{'splits':{'model_train':paths[:1],'model_val':paths[1:]}})
    cfg=__import__('json').loads((Path(__file__).parents[1]/'configs/baseline500.json').read_text())
    cfg.update(updates=2,batch_size=2,image_size=32,threads=2,device='cpu',validate_every=1,sigreg_projections=8)
    cp=tmp_path/'config.json';write_json(cp,cfg)
    factory='memorymaze_lewm.spatial_dense:build_c'
    run=tmp_path/'splitrun';train(cp,split,run,init_checkpoint=initial,model_factory=factory,stop_after=1)
    import json
    row=json.loads((run/'training.jsonl').read_text().splitlines()[0])
    assert row['aux_weighted_loss']>0
    train(cp,split,run,resume=True,model_factory=factory)
    continuous=tmp_path/'continuous';train(cp,split,continuous,init_checkpoint=initial,model_factory=factory)
    a=torch.load(run/'checkpoints/last.pt',weights_only=False)
    b=torch.load(continuous/'checkpoints/last.pt',weights_only=False)
    for k in a['model']:torch.testing.assert_close(a['model'][k],b['model'][k],rtol=0,atol=0)
    model=create_model(a['model_config']);model.load_state_dict(a['model'])
    assert not torch.equal(model.teacher.embeddings.cls_token,model.encoder.embeddings.cls_token)


def test_dense_export_is_automatically_archived_without_teacher(tmp_path,monkeypatch):
    import sys
    from memorymaze_lewm.__main__ import main
    from memorymaze_lewm.registry import list_models
    from memorymaze_lewm.io import sha256
    c=config();c['_model_factory']='memorymaze_lewm.spatial_dense:build_c'
    model=create_model(c)
    source=tmp_path/'source.pt'
    torch.save({'model':model.state_dict(),'model_config':c,'config':{'model_id':'test-dense'},
                'action_stats':{},'initialization':{},'update':1},source)
    store=tmp_path/'store';monkeypatch.setenv('LEWM_MODEL_STORE',str(store))
    output=tmp_path/'inference.pt'
    monkeypatch.setattr(sys,'argv',['lewm','export','--checkpoint',str(source),'--out',str(output)])
    main()
    exported=torch.load(output,weights_only=False)
    assert exported['model_config']['spatial_dense']=={'pooling':True,'dense':False}
    assert not any(k.startswith(('teacher.','patch_predictor.')) for k in exported['model'])
    restored=create_model(exported['model_config']);restored.load_state_dict(exported['model'],strict=True)
    rows=list_models(store,verify=True)
    assert len(rows)==1 and rows[0]['version']==sha256(output)


def test_owner_model_card_keeps_unfinished_seen_probe_separate():
    from memorymaze_lewm.io import read_json
    root=Path(__file__).parents[1]
    card=read_json(root/'models/lewm-dense.json')
    cfg=read_json(root/card['config'])
    assert card['model_id']==cfg['purpose']
    assert card['model_factory']=='memorymaze_lewm.spatial_dense:build_b'
    assert card['evaluations']['relative_position']['status']=='available'
    seen=card['evaluations']['seen_red_experience']
    assert seen['status']=='in_progress' and seen['artifact'] is None and seen['metrics'] is None
