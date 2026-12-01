"""Diagnostic only: can the same linear probe read the ball from the OBSERVED last-frame latent (h0)?

Uses positives whose last initial frame shows the ball vs all negatives; train on probe_train, select/report on
probe_val. Separates 'not observable in this latent at this sample size' from 'forgotten during rollout'.
"""
import sys
from pathlib import Path

import numpy as np

from memorymaze_lewm import seen_probe as sp
from memorymaze_lewm.io import write_json


def h0_rows(d):
    m=(d['horizon']==0)&((d['seen_label']==0)|d['last_initial_visible'])
    out={k:v[m] for k,v in d.items()};out['horizon']=np.ones(m.sum(),int)  # relabel so fit_probe uses these rows
    return out


root=Path(sys.argv[1]);out=sp.fresh_dir(sys.argv[2])
train=sp.load_rows(root/'probe_train.npz');val=sp.load_rows(root/'probe_val.npz')
tr,va=h0_rows(train),h0_rows(val);probe=sp.fit_probe(tr,va)
result={'diagnostic':'h0 observed last-frame latent; positives = last frame visible only','search':probe['search'],
        'selected_lambda':probe['lambda'],'segments_train':{'pos':int(tr['seen_label'].sum()),'neg':int((1-tr['seen_label']).sum())},
        'segments_val':{'pos':int(va['seen_label'].sum()),'neg':int((1-va['seen_label']).sum())}}
for name,d in [('probe_train',tr),('probe_val',va)]:
    S,label,ep,_,_=sp.segment_table(d,sp.scores(probe,d['latent']))
    c=sp.curve_metrics(S[:,1:2],label,ep)[0];result[name]=c
# Pooled main probe evaluated on its own training rows: does it even fit train?
main=sp.load_probe(root.parent/'probe'/'probe.pt');S,label,ep,_,_=sp.segment_table(train,sp.scores(main,train['latent']))
result['main_probe_on_train_mean_h1_50']=sp.summarize(sp.curve_metrics(S,label,ep))['mean_h1_50']
write_json(out/'h0_diagnostic.json',result);print(result)
