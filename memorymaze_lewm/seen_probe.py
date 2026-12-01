"""Red-ball *seen* probe: did the model observe the red ball in the initial RGB frames it was given?

seen_label = OR(visibility of the 3 initial input frames), fixed for predicted horizons 1..50.
Future frames, target_color, earlier unprovided frames and previous segments never change it.
The world model stays frozen; the probe is Linear(D,1) on a single latent. Score is a 'seen score',
not a calibrated probability.
"""
import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .data import cached_episode
from .io import read_json, sha256, write_json
from .segments import line_of_sight, red_pixels

HISTORY=3;MAX_STEP=50;RED_MIN=12
SPLITS=['probe_train','probe_val','test']
TABLE_H=[1,3,5,10,20,30,40,50];LONG_H=[20,30,40,50]
REVIEWER='AI visual review (Claude Opus 5.5) of raw + border-masked contact sheets; not human review'
# Auto mode: red pixels counted only in the window where the ball should appear (projected column, floor side),
# so red walls elsewhere do not count. Calibrated on v1 AI-reviewed frames: 70% of visible frames kept,
# 0 frames reviewed as 'no ball' accepted (2 'unknown' frames accepted).
STRICT_MIN=40;STRICT_DIST=3.5;TAN_HALF_FOV=0.8
AUTO_REVIEWER='auto_strict heuristic (>=40 red px in projected ball window, distance<=3.5 cells, FOV, line of sight); not visually reviewed'
# v2 (user-approved 2026-11-30): finer lr/eval and stronger L2 grid after v1 overfit at the first checkpoint.
PROBE_CONFIG={'lambdas':[1e-4,1e-3,1e-2,1e-1,1.0],'optimizer':'Adam','lr':1e-3,'max_epochs':2000,'eval_every':1,
              'seed':42,'dtype':'float64','threshold':0.5,'train_horizons':'1..50 (h0 excluded)',
              'selection':'probe_val class/episode-balanced BCE only'}


def fresh_dir(path):
    out=Path(path)
    if out.exists() and any(out.iterdir()):raise FileExistsError(f'Use a new output directory: {out}')
    out.mkdir(parents=True,exist_ok=True);return out


# ---------- labels ----------
def seen_label(initial_visibility):
    """1 if any input frame shows the ball, 0 if all are reviewed hidden, None if undecidable."""
    v=list(initial_visibility)
    if len(v)!=HISTORY or any(x not in (0,1,-1) for x in v):raise ValueError('initial_visibility needs 3 values in {0,1,-1}')
    if 1 in v:return 1
    return None if -1 in v else 0


def window_ok(d,origin,max_step=MAX_STEP):
    # Same boundary rule as segments.select_candidates: frames origin-2..origin+max_step, one reset-free episode.
    n=len(d['image'])
    return (origin>=HISTORY-1 and origin+max_step<n and not d['reset'][origin-1:origin+max_step+1].any()
            and not d['terminal'][origin-2:origin+max_step].any())


# ---------- candidates ----------
def episode_candidates(d,episode_id,episode_index,max_step=MAX_STEP,strict=False):
    """At most one positive and one negative window per episode, both near one shared random start time."""
    count=red_pixels(d['image']);n=len(count)  # red_pixels ignores the 2px border the model input zeroes
    origins=np.array([o for o in range(HISTORY-1,n-max_step) if window_ok(d,o,max_step)],int)
    if not len(origins):return []
    # Red walls also produce red pixels, so pixels alone are not a ball detector. Combine with ball geometry
    # (targets_vec: [lateral, forward], object 0 = red) and grid line of sight. Still only a candidate filter.
    vec=d['targets_vec'][:,0];los=np.array([line_of_sight(d,t,0) for t in range(n)])
    x,y=np.abs(vec[:,0]),vec[:,1];dist=np.linalg.norm(vec,axis=-1)
    shown=(count>=RED_MIN)&(y>.1)&(x<y+.3)&los
    if strict:shown&=np.array([ball_window_pixels(d['image'][t],vec[t])>=STRICT_MIN for t in range(n)])&(dist<=STRICT_DIST)
    hidden=~los|(y<-.3)|(x>2*np.maximum(y,0)+.5)  # red walls allowed: negatives keep the natural wall-colour rate
    S=np.stack([shown[origins-2],shown[origins-1],shown[origins]],1);Hd=np.stack([hidden[origins-2],hidden[origins-1],hidden[origins]],1)
    early=origins[Hd[:,2]&S[:,:2].any(1)]
    last=origins[S[:,2]]
    neg=origins[Hd.all(1)]
    rng=np.random.default_rng(int(hashlib.sha256(episode_id.encode()).hexdigest()[:8],16))
    target=int(rng.integers(HISTORY-1,n-max_step))
    # Alternate subtypes so early-only positives (ball only in frame 1/2) are well represented.
    subtype='early_only' if episode_index%2 and len(early) else 'last_visible' if len(last) else 'early_only'
    out=[]
    for cls,pool in [(1,early if subtype=='early_only' else last),(0,neg)]:
        if not len(pool):continue
        o=int(pool[np.abs(pool-target).argmin()])
        out.append({'source_episode_id':episode_id,'eval_segment_id':f'{episode_id}:{o}:{"pos" if cls else "neg"}',
                    'origin':o,'candidate_class':cls,'positive_subtype':subtype if cls else None,
                    'initial_red_pixels':count[o-2:o+1].tolist(),'future_red_pixels':count[o+1:o+max_step+1].tolist(),
                    'target_start':target,'episode_frames':n,'start_fraction':o/n,'review_status':'pending',
                    'auto_initial_visibility':[1 if shown[t] else 0 if hidden[t] else -1 for t in range(o-2,o+1)],
                    'ball_distance_initial':[float(v) for v in dist[o-2:o+1]],'strict':strict,
                    'candidate_source':'red pixels (border-excluded) + ball geometry/line-of-sight heuristic, not a label'})
    return out


def ball_window_pixels(img,vec):
    """Red pixels inside the 2px-border-masked frame, near the ball's projected column and below row 30."""
    x,y=vec
    if y<=.05:return 0
    u=32+32*(x/y)/TAN_HALF_FOV;r=max(3,32*.35/y/TAN_HALF_FOV)
    a=img[2:-2,2:-2].astype(np.float32);idx=np.arange(2,62)
    m=(a[...,0]>60)&(a[...,0]>1.8*a[...,1])&(a[...,0]>1.8*a[...,2])
    return int((m&(np.abs(idx[None,:]-u)<=r+2)&(idx[:,None]>=30)).sum())


def build_candidates(splits_path,out_dir,counts,strict=False,sheet_fraction=1.0,seed=42):
    splits=read_json(splits_path)['splits'];out=fresh_dir(out_dir);records=[];missing=[]
    for split in SPLITS:
        for i,path in enumerate(splits[split][:None if counts[split]<0 else counts[split]]):
            items=episode_candidates(cached_episode(path),Path(path).stem,i,strict=strict)
            for item in items:item.update(split=split,episode_file=Path(path).name)
            records+=items
            missing+=[{'episode':Path(path).stem,'split':split,'class':c} for c in (0,1) if c not in [x['candidate_class'] for x in items]]
    sample=spot_check_sample(records,sheet_fraction,seed)
    write_json(out/'candidates.json',{'segments':records,'missing':missing,'counts_requested':counts,'strict':strict,
               'spot_check_ids':[x['eval_segment_id'] for x in sample],'sheet_fraction':sheet_fraction,'spot_check_seed':seed,
               'splits_hash':sha256(splits_path),'policy':'first N (or all) episodes of each existing split; 1 window per class per episode'})
    contact_sheets(sample,{Path(p).name:p for v in splits.values() for p in v},out/'review')
    return records


def spot_check_sample(records,fraction,seed=42):
    """Stratified (split x class) random sample for visual spot-check; fraction 1 keeps everything."""
    if fraction>=1:return list(records)
    rng=np.random.default_rng(seed);keep=set()
    for split in SPLITS:
        for c in (0,1):
            idx=[i for i,x in enumerate(records) if x['split']==split and x['candidate_class']==c]
            if idx:keep.update(rng.choice(idx,max(1,int(np.ceil(fraction*len(idx)))),replace=False).tolist())
    return [records[i] for i in sorted(keep)]


def contact_sheets(records,paths,out,rows=10,px=160):
    out.mkdir(parents=True,exist_ok=True)
    for begin in range(0,len(records),rows):
        batch=records[begin:begin+rows]
        canvas=Image.new('RGB',(6*px+10,len(batch)*(px+20)),'white');draw=ImageDraw.Draw(canvas)
        for r,seg in enumerate(batch):
            d=cached_episode(paths[seg['episode_file']]);o=seg['origin'];y=r*(px+20)
            draw.text((2,y+2),f'#{begin+r} {seg["eval_segment_id"]} cand={seg["candidate_class"]} {seg["split"]} red={seg["initial_red_pixels"]} | raw x3 | model-input(border masked) x3',fill='black')
            for c,t in enumerate([o-2,o-1,o]):
                raw=d['image'][t].copy();masked=raw.copy()
                masked[:2]=0;masked[-2:]=0;masked[:,:2]=0;masked[:,-2:]=0
                for k,img in [(c,raw),(c+3,masked)]:
                    canvas.paste(Image.fromarray(img).resize((px,px),Image.Resampling.NEAREST),(k*px+(10 if k>=3 else 0),y+16))
        canvas.save(out/f'sheet_{begin//rows:02d}.png')


# ---------- review / manifest ----------
def apply_review(candidates_path,decisions_path,out_path,auto=False):
    """auto=False: every candidate needs a visual decision. auto=True: unreviewed candidates take the strict heuristic
    visibility; visually spot-checked ones use the decision (disagreements are excluded and counted)."""
    cand=read_json(candidates_path);decisions=read_json(decisions_path);records=[]
    for seg in cand['segments']:
        dec=decisions.get(seg['eval_segment_id'])
        if dec is None and not (auto and cand.get('strict')):raise ValueError(f'No review decision for {seg["eval_segment_id"]}')
        if dec is None:dec={'initial_visibility':seg['auto_initial_visibility'],'reviewer':AUTO_REVIEWER,'mode':'auto'}
        vis=dec['initial_visibility'];label=seen_label(vis)
        status='unknown' if label is None else 'approved' if label==seg['candidate_class'] else 'rejected'
        seg=dict(seg,initial_visibility=vis,seen_label=label,last_initial_visible=vis[2]==1,review_status=status,
                 review_note=dec.get('note',''),reviewer=dec.get('reviewer',REVIEWER),review_mode=dec.get('mode','visual'))
        records.append(seg)
    approved=[x for x in records if x['review_status']=='approved']
    checked=[x for x in records if x['review_mode']=='visual']
    spot={f'class{c}':{'checked':sum(x['candidate_class']==c for x in checked),
                       'not_approved':sum(x['candidate_class']==c and x['review_status']!='approved' for x in checked)} for c in (0,1)}
    result={'segments':approved,'excluded':[x for x in records if x['review_status']!='approved'],
            'candidates_hash':sha256(candidates_path),'decisions_hash':sha256(decisions_path),'reviewer':REVIEWER,
            'auto':auto,'visual_check':spot,
            'label_definition':'OR of reviewed visibility in the 3 initial input frames; fixed for h1..h50'}
    write_json(out_path,result);return result


def validate_manifest(records,splits):
    members={s:{Path(p).name for p in splits[s]} for s in SPLITS};keys=set();home={};per=set()
    for r in records:
        if r['review_status']!='approved':raise ValueError('Manifest may contain approved segments only')
        if r['eval_segment_id'] in keys:raise ValueError(f'Duplicate key {r["eval_segment_id"]}')
        keys.add(r['eval_segment_id'])
        if r['episode_file'] not in members[r['split']]:raise ValueError(f'{r["episode_file"]} is not in original split {r["split"]}')
        if home.setdefault(r['source_episode_id'],r['split'])!=r['split']:raise ValueError(f'Episode {r["source_episode_id"]} crosses splits')
        if (r['source_episode_id'],r['seen_label']) in per:raise ValueError('More than one segment per episode per class')
        per.add((r['source_episode_id'],r['seen_label']))
        if r['seen_label'] not in (0,1) or r['seen_label']!=seen_label(r['initial_visibility']):raise ValueError('Label disagrees with review')
    return True


# ---------- latent extraction (frozen world model) ----------
def state_hash(model):
    h=hashlib.sha256()
    for k,v in sorted(model.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def extract_latents(adapter,manifest_path,splits_path,out_dir,max_step=MAX_STEP,meta=None):
    out=fresh_dir(out_dir);records=read_json(manifest_path)['segments'];splits=read_json(splits_path)['splits']
    validate_manifest(records,splits);paths={Path(p).name:p for s in SPLITS for p in splits[s]}
    model=getattr(adapter,'model',None);before=state_hash(model) if model is not None else None
    rows={s:[] for s in SPLITS};timings=[];data_hashes={}
    for seg in records:
        path=paths[seg['episode_file']];d=cached_episode(path);o=seg['origin']
        if not window_ok(d,o,max_step):raise ValueError(f'Window crosses a boundary: {seg["eval_segment_id"]}')
        data_hashes.setdefault(seg['episode_file'],sha256(path))
        images=d['image'][o-2:o+1]
        # Only the 3 initial frames, their 2 connecting actions and the recorded future actions reach the model.
        started=time.perf_counter()
        z0=adapter.initial_latent(images)
        zf=adapter.rollout(images,d['action'][o-1:o+1].astype(np.float32),d['action'][o+1:o+max_step+1].astype(np.float32))
        timings.append(time.perf_counter()-started)
        z=np.concatenate([z0[None],zf]).astype(np.float32)
        if z.shape!=(max_step+1,z0.shape[0]) or not np.isfinite(z).all():raise ValueError('Bad latent rollout')
        future=[0]+seg['future_red_pixels'][:max_step]
        for h in range(max_step+1):
            rows[seg['split']].append({'latent':z[h],'seen_label':seg['seen_label'],'source_episode_id':seg['source_episode_id'],
                'eval_segment_id':seg['eval_segment_id'],'origin':o,'horizon':h,'split':seg['split'],
                'initial_visibility':np.array(seg['initial_visibility']),'last_initial_visible':seg['last_initial_visible'],
                'positive_subtype':seg['positive_subtype'] or 'negative','review_status':seg['review_status'],
                'latent_source':'observed_last_frame' if h==0 else 'predicted','future_red_pixels':future[h],
                'ball_distance_min':ball_distance_min(seg)})
    for split,r in rows.items():
        if not r:raise ValueError(f'No {split} segments')
        np.savez_compressed(out/f'{split}.npz',**{k:np.stack([x[k] for x in r]) for k in r[0]})
    after=state_hash(model) if model is not None else None
    if before!=after:raise RuntimeError('World model state changed during extraction')
    prov=dict(meta or {},manifest_path=str(Path(manifest_path).resolve()),manifest_hash=sha256(manifest_path),
              splits_hash=sha256(splits_path),episode_data_hashes=data_hashes,world_model_state_hash=before,
              segments={s:len(r)//(max_step+1) for s,r in rows.items()},max_step=max_step,
              median_seconds_per_segment=float(np.median(timings)),
              input_policy='initial RGB 3 frames + 2 past actions + recorded future actions only; no future RGB/GT/labels/IDs',
              h0='Encoder latent of the LAST initial frame only (LeWMAdapter.initial_latent); diagnostic, not memory')
    write_json(out/'provenance.json',prov);return prov


def ball_distance_min(seg):
    """Closest ball distance over initial frames marked visible (difficulty proxy); NaN for negatives/legacy."""
    dist=seg.get('ball_distance_initial')
    if seg['seen_label']!=1 or dist is None:return float('nan')
    return float(min(d for d,v in zip(dist,seg['initial_visibility']) if v==1))


def check_rows(d,max_step=MAX_STEP):
    seg=d['eval_segment_id']
    if len(set(zip(seg.tolist(),d['horizon'].tolist())))!=len(seg):raise ValueError('Duplicate (segment, horizon) key')
    for s in np.unique(seg):
        m=seg==s
        if sorted(d['horizon'][m].tolist())!=list(range(max_step+1)):raise ValueError(f'Missing horizon in {s}')
        if len(np.unique(d['seen_label'][m]))!=1:raise ValueError(f'seen_label changes within {s}')
        if len(np.unique(d['source_episode_id'][m]))!=1:raise ValueError('Episode changes within segment')
    if not np.isfinite(d['latent']).all():raise ValueError('Nonfinite latent')


def load_rows(path):
    with np.load(path,allow_pickle=False) as f:d={k:f[k] for k in f.files}
    check_rows(d);return d


# ---------- probe ----------
def class_weights(labels,episodes,segments):
    """Each class 0.5 total; within class equal per episode, then segment, then row (horizon)."""
    w=np.zeros(len(labels))
    for c in (0,1):
        m=labels==c;eps=np.unique(episodes[m])
        if not len(eps):raise ValueError(f'Class {c} missing')
        for e in eps:
            me=m&(episodes==e);segs=np.unique(segments[me])
            for s in segs:
                ms=me&(segments==s);w[ms]=.5/len(eps)/len(segs)/ms.sum()
    return w


def _xyw(d,horizons=None):
    m=d['horizon']>=1 if horizons is None else np.isin(d['horizon'],horizons)
    return d['latent'][m].astype(np.float64),d['seen_label'][m].astype(np.float64),class_weights(d['seen_label'][m],d['source_episode_id'][m],d['eval_segment_id'][m])


def fit_probe(train,val,config=PROBE_CONFIG):
    import torch
    x,y,w=_xyw(train);vx,vy,vw=_xyw(val)
    mean=(w[:,None]*x).sum(0);std=np.maximum(np.sqrt((w[:,None]*(x-mean)**2).sum(0)),1e-8)  # train-only statistics
    t=lambda a:torch.as_tensor(a,dtype=torch.float64)
    q,y,w=t((x-mean)/std),t(y),t(w);vq,vy,vw=t((vx-mean)/std),t(vy),t(vw)
    bce=torch.nn.functional.binary_cross_entropy_with_logits
    search=[];best=None
    for lam in config['lambdas']:
        torch.manual_seed(config['seed'])
        lin=torch.nn.Linear(q.shape[1],1).double();opt=torch.optim.Adam(lin.parameters(),lr=config['lr'])
        local=None
        for epoch in range(1,config['max_epochs']+1):
            opt.zero_grad()
            loss=(bce(lin(q)[:,0],y,reduction='none')*w).sum()+lam*(lin.weight**2).sum()
            loss.backward();opt.step()
            if epoch%config['eval_every']==0:
                with torch.no_grad():vb=float((bce(lin(vq)[:,0],vy,reduction='none')*vw).sum())
                if local is None or vb<local['val_bce']:
                    local={'val_bce':vb,'epoch':epoch,'train_loss':float(loss),'weight':lin.weight.detach()[0].numpy().copy(),'bias':float(lin.bias.detach()[0])}
        search.append({'lambda':lam,'best_epoch':local['epoch'],'val_bce':local['val_bce'],'train_objective':local['train_loss']})
        if best is None or local['val_bce']<best['val_bce']:best=dict(local,**{'lambda':lam})
    return {'weight':best['weight'],'bias':best['bias'],'mean':mean,'std':std,'lambda':best['lambda'],'epoch':best['epoch'],
            'val_bce':best['val_bce'],'search':search,'config':config,'parameter_count':int(q.shape[1]+1)}


def scores(probe,latent):
    z=(np.asarray(latent,np.float64)-probe['mean'])/probe['std']@probe['weight']+probe['bias']
    return 1/(1+np.exp(-z))


def save_probe(path,probe):
    import torch
    torch.save({k:(torch.as_tensor(v) if isinstance(v,np.ndarray) else v) for k,v in probe.items()},path)


def load_probe(path):
    import torch
    p=torch.load(path,map_location='cpu',weights_only=True)
    return {k:(v.numpy() if hasattr(v,'numpy') else v) for k,v in p.items()}


# ---------- metrics ----------
def _wauc(sp,wp,sn,wn):
    order=np.argsort(sn);sn=sn[order];cw=np.concatenate([[0],np.cumsum(wn[order])])
    lo=cw[np.searchsorted(sn,sp,'left')];hi=cw[np.searchsorted(sn,sp,'right')]
    return float((wp*(lo+.5*(hi-lo))).sum()/(wp.sum()*wn.sum()))


def segment_table(d,score):
    """-> per-segment matrices: S[n_seg, H], label[n_seg], episode[n_seg], plus extras."""
    segs=np.unique(d['eval_segment_id']);H=int(d['horizon'].max())+1
    S=np.zeros((len(segs),H));label=np.zeros(len(segs),int);ep=np.empty(len(segs),object);last=np.zeros(len(segs),bool);sub=np.empty(len(segs),object)
    for i,s in enumerate(segs):
        m=d['eval_segment_id']==s;S[i,d['horizon'][m]]=score[m];label[i]=d['seen_label'][m][0]
        ep[i]=d['source_episode_id'][m][0];last[i]=d['last_initial_visible'][m][0];sub[i]=d['positive_subtype'][m][0]
    return S,label,ep,last,sub


def curve_metrics(S,label,ep,threshold=.5):
    w=class_weights(label,ep,np.arange(len(label)))  # episode-balanced within class
    pos=label==1;neg=~pos;hit=S>=threshold;out={}
    for h in range(S.shape[1]):
        r=float((w[pos]*hit[pos,h]).sum()/w[pos].sum());f=float((w[neg]*hit[neg,h]).sum()/w[neg].sum())
        out[h]={'recall':r,'fpr':f,'balanced_accuracy':(r+1-f)/2,'auroc':_wauc(S[pos,h],w[pos],S[neg,h],w[neg]),
                'mean_score_pos':float((w[pos]*S[pos,h]).sum()/w[pos].sum()),'mean_score_neg':float((w[neg]*S[neg,h]).sum()/w[neg].sum())}
    return out


def summarize(curve):
    def avg(hs,k):return float(np.mean([curve[h][k] for h in hs]))
    keys=['recall','fpr','balanced_accuracy','auroc','mean_score_pos','mean_score_neg']
    return {'mean_h1_50':{k:avg(range(1,51),k) for k in keys},'mean_h1_3':{k:avg([1,2,3],k) for k in keys},
            'mean_h20_30_40_50':{k:avg(LONG_H,k) for k in keys}}


def bootstrap(S,label,ep,n=1000,seed=42):
    rng=np.random.default_rng(seed);ids=np.unique(ep);draws=[]
    for _ in range(n):
        pick=rng.choice(ids,len(ids),replace=True);idx=[];newep=[]
        for k,e in enumerate(pick):
            j=np.flatnonzero(ep==e);idx+=j.tolist();newep+=[f'{e}#{k}']*len(j)
        idx=np.array(idx);lb=label[idx]
        if lb.min()==lb.max():continue
        c=curve_metrics(S[idx],lb,np.array(newep,object));s=summarize(c)
        draws.append([s['mean_h1_50']['balanced_accuracy'],s['mean_h1_50']['auroc'],s['mean_h20_30_40_50']['balanced_accuracy'],
                      s['mean_h20_30_40_50']['auroc'],s['mean_h1_3']['balanced_accuracy'],s['mean_h1_3']['auroc'],
                      s['mean_h20_30_40_50']['auroc']-s['mean_h1_3']['auroc'],s['mean_h20_30_40_50']['balanced_accuracy']-s['mean_h1_3']['balanced_accuracy']]+[c[h]['balanced_accuracy'] for h in TABLE_H]+[c[h]['auroc'] for h in TABLE_H])
    a=np.array(draws);names=['bacc_mean_h1_50','auroc_mean_h1_50','bacc_mean_long','auroc_mean_long','bacc_mean_h1_3','auroc_mean_h1_3',
           'auroc_long_minus_h1_3','bacc_long_minus_h1_3']+[f'bacc_h{h}' for h in TABLE_H]+[f'auroc_h{h}' for h in TABLE_H]
    lo,hi=np.quantile(a,[.025,.975],axis=0)
    return {'unit':'source episode','resamples':len(a),'ci95':{k:[float(l),float(u)] for k,l,u in zip(names,lo,hi)}}


def evaluate_split(d,probe,name,out,n_boot=1000):
    S,label,ep,last,sub=segment_table(d,scores(probe,d['latent']))
    curve=curve_metrics(S,label,ep,probe['config']['threshold'])
    pos=label==1
    def h0(mask):return float((S[mask,0]>=.5).mean()) if mask.any() else None
    aux={}
    for st in ['last_visible','early_only']:
        m=(sub==st)|~pos
        if (sub==st).any():aux[f'positive_{st}']=dict(summarize(curve_metrics(S[m],label[m],ep[m])),segments=int((sub==st).sum()))
    if 'ball_distance_min' in d:
        dist=np.array([d['ball_distance_min'][d['eval_segment_id']==s][0] for s in np.unique(d['eval_segment_id'])])
        known=pos&np.isfinite(dist)
        if known.sum()>=4:
            cut=float(np.median(dist[known]))
            for group,mask in [('near',known&(dist<=cut)),('far',known&(dist>cut))]:
                m=mask|~pos
                aux[f'positive_{group}_ball']=dict(summarize(curve_metrics(S[m],label[m],ep[m])),distance_cut=cut,segments=int(mask.sum()))
    fut=d['future_red_pixels']>0;hit=scores(probe,d['latent'])>=.5;pr=d['horizon']>=1
    aux['pooled_rows_by_real_future_red_pixels']={'note':'auxiliary; label unchanged by future frames; rows not episode-balanced',
        'pos_recall_future_red':float(hit[pr&fut&(d['seen_label']==1)].mean()) if (pr&fut&(d['seen_label']==1)).any() else None,
        'pos_recall_future_none':float(hit[pr&~fut&(d['seen_label']==1)].mean()) if (pr&~fut&(d['seen_label']==1)).any() else None,
        'neg_fpr_future_red':float(hit[pr&fut&(d['seen_label']==0)].mean()) if (pr&fut&(d['seen_label']==0)).any() else None,
        'neg_fpr_future_none':float(hit[pr&~fut&(d['seen_label']==0)].mean()) if (pr&~fut&(d['seen_label']==0)).any() else None}
    const1=curve_metrics(np.ones_like(S),label,ep)
    result={'split':name,'segments':{'positive':int(pos.sum()),'negative':int((~pos).sum())},
            'episodes':{'positive':len(set(ep[pos])),'negative':len(set(ep[~pos])),'total':len(set(ep))},
            'curve':{str(h):v for h,v in curve.items()},'table':{str(h):curve[h] for h in TABLE_H},**summarize(curve),
            'bootstrap':bootstrap(S,label,ep,n_boot),
            'h0_diagnostic':{'note':'h0 = Encoder latent of last initial frame only; not a memory test',
                             'recall_last_frame_visible':h0(pos&last),'recall_early_only':h0(pos&~last),'fpr':h0(~pos)},
            'auxiliary':aux,'always_seen_baseline':summarize(const1)['mean_h1_50'],
            'context_note':'h1..h3 still use observed latents in the 3-step predictor context; from h4 all context latents are predicted'}
    write_json(out/f'metrics_{name}.json',result)
    with (out/f'metrics_{name}.csv').open('w') as f:
        f.write('horizon,recall,fpr,balanced_accuracy,auroc,mean_score_pos,mean_score_neg\n')
        for h,v in curve.items():f.write(f'{h},'+','.join(f'{v[k]:.6f}' for k in ['recall','fpr','balanced_accuracy','auroc','mean_score_pos','mean_score_neg'])+'\n')
    plot([(name,curve)],out/f'curve_{name}.png',name)
    return result


def plot(curves,path,title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(12,4.5));hs=list(range(1,51))
    for label,c in curves:
        p=ax[0].plot(hs,[c[h]['mean_score_pos'] for h in hs],label=f'{label} seen (y=1)')[0]
        ax[0].plot(hs,[c[h]['mean_score_neg'] for h in hs],'--',color=p.get_color(),label=f'{label} not seen (y=0)')
        ax[0].scatter([0,0],[c[0]['mean_score_pos'],c[0]['mean_score_neg']],color=p.get_color(),marker='x')
        ax[1].plot(hs,[c[h]['balanced_accuracy'] for h in hs],color=p.get_color(),label=f'{label} BAcc')
        ax[1].plot(hs,[c[h]['auroc'] for h in hs],':',color=p.get_color(),label=f'{label} AUROC')
    for a in ax:
        a.axvline(4,color='grey',alpha=.6,ls='-.');a.text(4.3,.02,'h>=4: context all predicted',fontsize=8,color='grey')
        a.set_xlabel('horizon (x at 0 = last observed frame, diagnostic)');a.set_ylim(0,1.02);a.grid(alpha=.25);a.legend(fontsize=7)
    ax[0].set_ylabel('mean seen score (episode-balanced)');ax[1].axhline(.5,color='k',lw=.6);ax[1].set_ylabel('metric')
    fig.suptitle(title);fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)


# ---------- CLI ----------
def main():
    pa=argparse.ArgumentParser(description='Red-ball seen probe');sub=pa.add_subparsers(dest='cmd',required=True)
    p=sub.add_parser('candidates');p.add_argument('--splits',required=True);p.add_argument('--out',required=True)
    for s in SPLITS:p.add_argument(f'--{s.replace("_","-")}',type=int,default=-1,help='-1 = all episodes of the split')
    p.add_argument('--strict',action='store_true');p.add_argument('--sheet-fraction',type=float,default=1.0)
    p=sub.add_parser('review');p.add_argument('--candidates',required=True);p.add_argument('--decisions',required=True);p.add_argument('--out',required=True);p.add_argument('--auto',action='store_true')
    p=sub.add_parser('extract');p.add_argument('--checkpoint',required=True);p.add_argument('--manifest',required=True);p.add_argument('--splits',required=True)
    p.add_argument('--out',required=True);p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=3)
    p=sub.add_parser('train');p.add_argument('--latents',required=True);p.add_argument('--out',required=True)
    p=sub.add_parser('evaluate');p.add_argument('--latents',required=True);p.add_argument('--probe',required=True);p.add_argument('--split',required=True);p.add_argument('--out',required=True)
    p=sub.add_parser('compare');p.add_argument('--runs',nargs='+',required=True,help='label=eval_dir');p.add_argument('--split',required=True);p.add_argument('--out',required=True)
    a=pa.parse_args()
    if a.cmd=='candidates':
        r=build_candidates(a.splits,a.out,{s:getattr(a,s) for s in SPLITS},a.strict,a.sheet_fraction);print('candidates',len(r))
    elif a.cmd=='review':
        r=apply_review(a.candidates,a.decisions,a.out,a.auto);print('approved',len(r['segments']),'excluded',len(r['excluded']),r['visual_check'])
    elif a.cmd=='extract':
        import torch
        from .model import load_adapter
        torch.set_num_threads(a.threads);adapter=load_adapter(a.checkpoint,a.device)
        print(extract_latents(adapter,a.manifest,a.splits,a.out,meta={'checkpoint':str(Path(a.checkpoint).resolve()),'checkpoint_hash':sha256(a.checkpoint),'device':a.device}))
    elif a.cmd=='train':
        root=Path(a.latents);out=fresh_dir(a.out)
        train,val=load_rows(root/'probe_train.npz'),load_rows(root/'probe_val.npz')
        if set(train['source_episode_id'])&set(val['source_episode_id']):raise ValueError('train/val episode leakage')
        probe=fit_probe(train,val);save_probe(out/'probe.pt',probe);again=load_probe(out/'probe.pt')
        if not np.array_equal(scores(probe,val['latent']),scores(again,val['latent'])):raise RuntimeError('Probe reload mismatch')
        write_json(out/'probe_config.json',{'config':probe['config'],'selected_lambda':probe['lambda'],'selected_epoch':probe['epoch'],
                   'val_bce':probe['val_bce'],'search':probe['search'],'parameter_count':probe['parameter_count'],
                   'probe_hash':sha256(out/'probe.pt'),'latent_provenance':read_json(root/'provenance.json'),
                   'latent_hashes':{s:sha256(root/f'{s}.npz') for s in ['probe_train','probe_val']}})
        r=evaluate_split(val,again,'probe_val',out);print('selected lambda',probe['lambda'],'val',r['mean_h1_50'])
    elif a.cmd=='evaluate':
        out=fresh_dir(a.out);d=load_rows(Path(a.latents)/f'{a.split}.npz');probe=load_probe(a.probe)
        r=evaluate_split(d,probe,a.split,out);write_json(out/'inputs.json',{'probe_hash':sha256(a.probe),'latent_hash':sha256(Path(a.latents)/f'{a.split}.npz')})
        print(a.split,r['mean_h1_50'])
    elif a.cmd=='compare':
        out=fresh_dir(a.out);curves=[];rows=[]
        for item in a.runs:
            label,path=item.split('=',1);m=read_json(Path(path)/f'metrics_{a.split}.json')
            curves.append((label,{int(h):v for h,v in m['curve'].items()}))
            rows.append({'model':label,**{f'{k}_h1_50':v for k,v in m['mean_h1_50'].items()},**{f'{k}_long':v for k,v in m['mean_h20_30_40_50'].items()},
                         **{f'{k}_h1_3':v for k,v in m.get('mean_h1_3',{}).items()},
                         'ci_bacc_h1_50':m['bootstrap']['ci95']['bacc_mean_h1_50'],'ci_auroc_h1_50':m['bootstrap']['ci95']['auroc_mean_h1_50'],
                         'ci_auroc_long_minus_h1_3':m['bootstrap']['ci95'].get('auroc_long_minus_h1_3')})
        write_json(out/f'compare_{a.split}.json',rows);plot(curves,out/f'compare_{a.split}.png',f'Seen probe on {a.split}')
        print(rows)


if __name__=='__main__':main()
