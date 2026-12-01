import json

import numpy as np
import pytest

from memorymaze_lewm import seen_probe as sp


def episode(n=80,red_frames=(),resets=()):
    img=np.zeros((n,64,64,3),np.uint8)
    for t in red_frames:img[t,28:34,28:34,0]=200
    vec=np.zeros((n,3,2));vec[:,0]=[0,-2]
    for t in red_frames:vec[t,0]=[0,2]  # ball in front exactly when it is drawn
    reset=np.zeros(n,bool);reset[0]=True
    for t in resets:reset[t]=True
    action=np.zeros((n,6),np.float32);action[np.arange(1,n),np.arange(1,n)%6]=1
    return {'image':img,'action':action,'reset':reset,'terminal':np.zeros(n,bool),'targets_vec':vec,
            'agent_pos':np.full((n,2),4.5),'targets_pos':np.full((n,3,2),[4.5,6.5]),'maze_layout':np.ones((n,9,9))}


def test_label_is_or_of_initial_inputs():
    assert sp.seen_label([0,1,0])==1
    assert sp.seen_label([0,0,0])==0
    assert sp.seen_label([0,-1,0]) is None
    assert sp.seen_label([1,-1,0])==1


def rec(cls,vis,future,split='probe_train',ep='e1',o=10):
    return {'source_episode_id':ep,'eval_segment_id':f'{ep}:{o}:{cls}','origin':o,'candidate_class':cls,'split':split,
            'episode_file':f'{ep}.npz','initial_visibility':vis,'seen_label':None if vis is None else sp.seen_label(vis),'review_status':'approved',
            'last_initial_visible':bool(vis and vis[2]==1),'positive_subtype':None,'future_red_pixels':future}


def test_future_frames_never_change_label(tmp_path,monkeypatch):
    # positive hidden in all future frames stays 1; negative with ball in future stays 0
    adapter=SpyAdapter();d=episode(red_frames=range(13,40))
    splits={s:[str(tmp_path/f'{s}.npz')] for s in sp.SPLITS};recs=[]
    for i,s in enumerate(sp.SPLITS):
        recs.append(dict(rec(1,[0,1,0],[0]*50,s,s,10),episode_file=f'{s}.npz'))
        recs.append(dict(rec(0,[0,0,0],[50]*50,s,s,11),episode_file=f'{s}.npz'))
    out=run_extract(tmp_path,adapter,recs,splits,d,monkeypatch)
    rows=sp.load_rows(out/'probe_train.npz')
    for seg,label in [('probe_train:10:1',1),('probe_train:11:0',0)]:
        assert set(rows['seen_label'][rows['eval_segment_id']==seg])=={label}


def test_prefix_and_reset_do_not_leak():
    # Ball visible only before the window: negative candidate; window over a reset is never offered.
    d=episode(n=120,red_frames=range(0,20))
    cand=sp.episode_candidates(d,'e',0)
    neg=[c for c in cand if c['candidate_class']==0][0]
    assert neg['initial_red_pixels']==[0,0,0]
    d2=episode(n=60,resets=[30])
    assert not any(sp.window_ok(d2,o) for o in range(2,10))
    assert sp.episode_candidates(d2,'e',0)==[]


def test_early_only_positive_selected():
    d=episode(n=200,red_frames=[i for i in range(200) if i%7 in (0,)])
    pos=[c for c in sp.episode_candidates(d,'e',1) if c['candidate_class']==1][0]
    assert pos['positive_subtype']=='early_only' and pos['initial_red_pixels'][2]==0 and max(pos['initial_red_pixels'][:2])>=12


def test_red_wall_without_ball_geometry_is_not_positive():
    d=episode(n=120);d['image'][:,10:20,10:20,0]=200  # red wall everywhere, ball always behind
    assert [c['candidate_class'] for c in sp.episode_candidates(d,'e',0)]==[0]


def test_border_only_ball_is_invisible_to_candidates():
    d=episode();d['image'][10:13,0:2,30:34,0]=255
    assert sp.red_pixels(d['image'][10:13]).tolist()==[0,0,0]


def test_review_excludes_unknown_and_mismatch(tmp_path):
    cands={'segments':[rec(1,None,[0]*50,ep='a'),rec(0,None,[0]*50,ep='b'),rec(0,None,[0]*50,ep='c')]}
    for c in cands['segments']:c.pop('seen_label');c['review_status']='pending'
    (tmp_path/'c.json').write_text(json.dumps(cands))
    dec={'a:10:1':{'initial_visibility':[1,0,0]},'b:10:0':{'initial_visibility':[0,-1,0]},'c:10:0':{'initial_visibility':[0,1,0]}}
    (tmp_path/'d.json').write_text(json.dumps(dec))
    r=sp.apply_review(tmp_path/'c.json',tmp_path/'d.json',tmp_path/'m.json')
    assert [x['eval_segment_id'] for x in r['segments']]==['a:10:1']
    assert {x['eval_segment_id']:x['review_status'] for x in r['excluded']}=={'b:10:0':'unknown','c:10:0':'rejected'}
    dec.pop('a:10:1');(tmp_path/'d.json').write_text(json.dumps(dec))
    with pytest.raises(ValueError):sp.apply_review(tmp_path/'c.json',tmp_path/'d.json',tmp_path/'m2.json')


def test_manifest_validation():
    splits={'probe_train':['x/e1.npz'],'probe_val':['x/e2.npz'],'test':['x/e3.npz']}
    ok=[rec(1,[0,1,0],[]),rec(0,[0,0,0],[],o=20)]
    assert sp.validate_manifest(ok,splits)
    with pytest.raises(ValueError,match='not in'):sp.validate_manifest(ok+[rec(1,[1,1,1],[],'probe_val',o=30)],splits)
    with pytest.raises(ValueError,match='crosses'):sp.validate_manifest(ok+[dict(rec(1,[1,1,1],[],'probe_val',o=30),episode_file='e2.npz')],splits)
    with pytest.raises(ValueError,match='Duplicate'):sp.validate_manifest(ok+[ok[0]],splits)
    with pytest.raises(ValueError,match='per class'):sp.validate_manifest(ok+[rec(1,[1,0,0],[],o=40)],splits)
    bad=rec(1,[0,0,0],[]);bad['seen_label']=1
    with pytest.raises(ValueError,match='Label'):sp.validate_manifest([bad],splits)


def rows(n_seg=4,H=51,D=3):
    seg=np.repeat([f's{i}' for i in range(n_seg)],H);h=np.tile(np.arange(H),n_seg)
    return {'eval_segment_id':seg,'horizon':h,'seen_label':np.repeat(np.arange(n_seg)%2,H),
            'source_episode_id':np.repeat([f'e{i}' for i in range(n_seg)],H),'latent':np.zeros((n_seg*H,D))}


def test_row_checks():
    sp.check_rows(rows())
    r=rows();r['horizon'][5]=4
    with pytest.raises(ValueError):sp.check_rows(r)
    r=rows();r['seen_label'][3]=1-r['seen_label'][3]
    with pytest.raises(ValueError,match='changes'):sp.check_rows(r)
    r=rows();r={k:v[:-1] for k,v in r.items()}
    with pytest.raises(ValueError,match='Missing'):sp.check_rows(r)


def test_h4_context_is_all_predicted():
    pytest.importorskip('transformers')
    from memorymaze_lewm.model import LeWMAdapter
    from tests.model_factories import AlternateModel
    model=AlternateModel();seen=[];orig=model.predict
    model.predict=lambda z,a:(seen.append(z.clone()),orig(z,a))[1]
    ad=LeWMAdapter(model,{'history':3,'image_size':8},{'mean':[0]*6,'std':[1]*6})
    out=ad.rollout(np.zeros((3,64,64,3),np.uint8),np.zeros((2,6),np.float32),np.zeros((6,6),np.float32))
    preds=out[:,0]
    assert seen[3][0,:,0].tolist()==preds[:3].tolist()  # step h4 context = predicted h1,h2,h3
    assert (seen[3]!=0).all() and (seen[2][0,0]==0).all()  # h3 still sees one observed latent


class SpyAdapter:
    def __init__(self):self.calls=[]
    def initial_latent(self,images):self.calls.append(('init',images.copy()));return np.zeros(2,np.float32)
    def rollout(self,images,past,future):
        self.calls.append(('roll',images.copy(),past.copy(),future.copy()))
        return np.ones((len(future),2),np.float32)


def run_extract(tmp_path,adapter,recs,splits,d,monkeypatch):
    (tmp_path/'m.json').write_text(json.dumps({'segments':recs}));(tmp_path/'s.json').write_text(json.dumps({'splits':splits}))
    for v in splits.values():sp.Path(v[0]).write_bytes(b'x')
    monkeypatch.setattr(sp,'cached_episode',lambda p:d)
    sp.extract_latents(adapter,tmp_path/'m.json',tmp_path/'s.json',tmp_path/'lat');return tmp_path/'lat'


def test_adapter_receives_only_initial_frames_and_actions(tmp_path,monkeypatch):
    d=episode(red_frames=range(0,80));adapter=SpyAdapter()
    splits={s:[str(tmp_path/f'{s}.npz')] for s in sp.SPLITS}
    recs=[dict(rec(1,[1,1,1],[9]*50,s,s,10),episode_file=f'{s}.npz') for s in sp.SPLITS]+[dict(rec(0,[0,0,0],[9]*50,s,s,11),episode_file=f'{s}.npz') for s in sp.SPLITS]
    run_extract(tmp_path,adapter,recs,splits,d,monkeypatch)
    kind,images,past,future=adapter.calls[1]
    assert kind=='roll' and images.shape==(3,64,64,3) and np.array_equal(images,d['image'][8:11])
    assert past.shape==(2,6) and np.array_equal(past,d['action'][9:11]) and np.array_equal(future,d['action'][11:61])
    with pytest.raises(FileExistsError):run_extract(tmp_path,adapter,recs,splits,d,monkeypatch)


def synthetic(n_ep,sep,rng):
    out={k:[] for k in ['latent','seen_label','source_episode_id','eval_segment_id','horizon','last_initial_visible','positive_subtype','future_red_pixels']}
    for e in range(n_ep):
        for y in (0,1):
            for h in range(51):
                out['latent'].append(rng.normal(size=4)+np.array([sep*(2*y-1),0,0,0]));out['seen_label'].append(y)
                out['source_episode_id'].append(f'e{e}');out['eval_segment_id'].append(f'e{e}:{y}');out['horizon'].append(h)
                out['last_initial_visible'].append(bool(y));out['positive_subtype'].append('last_visible' if y else 'negative');out['future_red_pixels'].append(0)
    return {k:np.array(v) for k,v in out.items()}


FAST=dict(sp.PROBE_CONFIG,max_epochs=300,lr=1e-2)  # quick synthetic fits; real runs use PROBE_CONFIG


def test_constant_seen_classifier_metrics():
    d=synthetic(5,0,np.random.default_rng(0));S,label,ep,_,_=sp.segment_table(d,np.ones(len(d['horizon'])))
    c=sp.curve_metrics(S,label,ep)[10]
    assert [c['recall'],c['fpr'],c['balanced_accuracy'],c['auroc']]==pytest.approx([1,1,.5,.5])


def test_learns_separable_latent_and_reload_matches(tmp_path):
    pytest.importorskip('torch')
    rng=np.random.default_rng(1);train,val=synthetic(10,3,rng),synthetic(5,3,rng)
    probe=sp.fit_probe(train,val,FAST)
    S,label,ep,_,_=sp.segment_table(val,sp.scores(probe,val['latent']))
    s=sp.summarize(sp.curve_metrics(S,label,ep))['mean_h1_50']
    assert s['balanced_accuracy']>.95 and s['auroc']>.99
    sp.save_probe(tmp_path/'p.pt',probe);again=sp.load_probe(tmp_path/'p.pt')
    assert np.array_equal(sp.scores(probe,val['latent']),sp.scores(again,val['latent']))
    assert probe['parameter_count']==5


def test_standardizer_train_only_and_selection_by_val():
    pytest.importorskip('torch')
    rng=np.random.default_rng(2);train,val=synthetic(6,1,rng),synthetic(4,1,rng)
    a=sp.fit_probe(train,val,FAST)
    val2={k:v.copy() for k,v in val.items()};val2['latent']=val2['latent']*50+7
    b=sp.fit_probe(train,val2,FAST)
    x,_,w=sp._xyw(train)
    assert np.allclose(a['mean'],(w[:,None]*x).sum(0)) and np.array_equal(a['mean'],b['mean']) and np.array_equal(a['std'],b['std'])
    assert [s['val_bce'] for s in a['search']]!=[s['val_bce'] for s in b['search']]
    assert a['lambda']==min(a['search'],key=lambda s:s['val_bce'])['lambda']


def test_world_model_state_unchanged_by_probe():
    pytest.importorskip('torch')
    from tests.model_factories import AlternateModel
    m=AlternateModel();before=sp.state_hash(m)
    rng=np.random.default_rng(3);sp.fit_probe(synthetic(4,2,rng),synthetic(3,2,rng),FAST)
    assert sp.state_hash(m)==before


def test_class_weights_balance():
    labels=np.array([1,1,1,0]);eps=np.array(['a','a','b','c']);segs=np.array(['a1','a2','b1','c1'])
    w=sp.class_weights(labels,eps,segs)
    assert np.allclose(w,[.125,.125,.25,.5])


def test_fresh_dir_refuses_overwrite(tmp_path):
    (tmp_path/'x').mkdir();(tmp_path/'x'/'f').write_text('keep')
    with pytest.raises(FileExistsError):sp.fresh_dir(tmp_path/'x')
    assert (tmp_path/'x'/'f').read_text()=='keep'


def test_strict_mode_keeps_only_close_large_balls():
    d=episode(n=120,red_frames=range(40,60))
    for t in range(40,60):d['image'][t,20:40,20:40,0]=200  # 400 px ball
    assert any(c['candidate_class']==1 for c in sp.episode_candidates(d,'e',0,strict=True))
    far=episode(n=120,red_frames=range(40,60));far['targets_vec'][40:60,0]=[0,4]  # 4 cells away
    for t in range(40,60):far['image'][t,20:40,20:40,0]=200
    assert not any(c['candidate_class']==1 for c in sp.episode_candidates(far,'e',0,strict=True))
    small=episode(n=120,red_frames=range(40,60))  # 36 px only
    assert not any(c['candidate_class']==1 for c in sp.episode_candidates(small,'e',0,strict=True))


def test_auto_review_uses_heuristic_and_spot_check_overrides(tmp_path):
    a=dict(rec(1,None,[0]*50,ep='a'),auto_initial_visibility=[1,0,0],review_status='pending')
    b=dict(rec(0,None,[0]*50,ep='b'),auto_initial_visibility=[0,0,0],review_status='pending')
    c=dict(rec(1,None,[0]*50,ep='c'),auto_initial_visibility=[0,1,0],review_status='pending')
    (tmp_path/'c.json').write_text(json.dumps({'segments':[a,b,c],'strict':True}))
    (tmp_path/'d.json').write_text(json.dumps({'c:10:1':{'initial_visibility':[0,0,-1],'note':'red wall'}}))
    with pytest.raises(ValueError):sp.apply_review(tmp_path/'c.json',tmp_path/'d.json',tmp_path/'m0.json')
    r=sp.apply_review(tmp_path/'c.json',tmp_path/'d.json',tmp_path/'m.json',auto=True)
    assert [x['eval_segment_id'] for x in r['segments']]==['a:10:1','b:10:0']
    assert r['segments'][0]['review_mode']=='auto' and r['visual_check']['class1']=={'checked':1,'not_approved':1}


def test_spot_check_sample_is_stratified_and_reproducible():
    recs=[{'eval_segment_id':f'{s}{c}{i}','split':s,'candidate_class':c} for s in sp.SPLITS for c in (0,1) for i in range(20)]
    a=sp.spot_check_sample(recs,.1);b=sp.spot_check_sample(recs,.1)
    assert a==b and len(a)==12 and {(x['split'],x['candidate_class']) for x in a}=={(s,c) for s in sp.SPLITS for c in (0,1)}


def test_evaluate_split_writes_files_under_split_name(tmp_path):
    pytest.importorskip('matplotlib')
    rng=np.random.default_rng(4);d=synthetic(6,2,rng);d['ball_distance_min']=np.where(d['seen_label']==1,rng.uniform(.5,3,len(d['seen_label'])),np.nan)
    for s in np.unique(d['eval_segment_id']):d['ball_distance_min'][d['eval_segment_id']==s]=d['ball_distance_min'][d['eval_segment_id']==s][0]
    probe={'mean':np.zeros(4),'std':np.ones(4),'weight':np.array([1.,0,0,0]),'bias':0.,'config':sp.PROBE_CONFIG}
    r=sp.evaluate_split(d,probe,'probe_val',tmp_path,n_boot=20)
    assert (tmp_path/'metrics_probe_val.json').exists() and r['split']=='probe_val' and 'positive_near_ball' in r['auxiliary']


def test_capacity_check_mlp_reads_nonlinear_code_linear_cannot(tmp_path):
    pytest.importorskip('torch')
    from scripts import seen_probe_capacity as cap
    rng=np.random.default_rng(5);ds=[synthetic(n,0,rng) for n in (30,12,12)]
    for d in ds:  # XOR code: label = sign(x0*x1), invisible to any linear readout
        a=rng.choice([-1,1],len(d['horizon']));b=np.where(d['seen_label']==1,a,-a)
        d['latent'][:,0]=2*a+.3*rng.normal(size=len(a));d['latent'][:,1]=2*b+.3*rng.normal(size=len(a))
    for s,d in zip(sp.SPLITS,ds):np.savez(tmp_path/f'{s}.npz',**d)
    cfg=dict(cap.CFG,max_epochs=150,lr=3e-2,linear_l2=[1e-3],mlp_l2=[1e-3])
    res=cap.run_arm(tmp_path,sp.fresh_dir(tmp_path/'out'),n_boot=20,horizons=[1,2],cfg=cfg)
    auc=lambda k:res[k]['test']['table'][1]['auroc']
    assert auc('per_h_mlp')>.9 and auc('pooled_mlp')>.9 and auc('per_h_linear')<.7


def test_sanity_checks_detect_planted_signal_and_keep_shuffle_balanced(tmp_path):
    pytest.importorskip('torch')
    from scripts import seen_probe_sanity as san
    rng=np.random.default_rng(7);ds=[synthetic(n,0,rng) for n in (20,8,8)]
    for s,d in zip(sp.SPLITS,ds):np.savez(tmp_path/f'{s}.npz',**d)
    sh=san.shuffle_episode_labels(ds[0],rng);assert sh['seen_label'].sum()==ds[0]['seen_label'].sum()
    sp.save_probe(tmp_path/'main.pt',sp.fit_probe(ds[0],ds[1],FAST))
    san.PLANT_D=[3.0]
    res=san.run(tmp_path,tmp_path/'main.pt',sp.fresh_dir(tmp_path/'out'),n_boot=20,config=FAST)
    assert res['B_planted_d3.0']['auroc_long']>.9 and res['B_planted_d3.0']['auroc_h1_3']<.75
    assert res['C_metric']['pass']
