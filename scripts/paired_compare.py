"""Episode-paired evaluation with strict episode, step and target alignment.
Copied from teammate spatial_compare.py; does not use future labels as model inputs.
"""
import numpy as np

def paired_summary(control,candidate):
    for key in ['episode','segment','horizon','source_step','object_id','target']:
        if not np.array_equal(control[key],candidate[key]):raise ValueError('Different evaluation cohort/order/targets: '+key)
    result={}
    for name,lo,hi in [('future_1_50',1,50),('late_20_50',20,50),('step50',50,50)]:
        mask=(control['horizon']>=lo)&(control['horizon']<=hi)
        if not mask.any():raise ValueError('Missing evaluation range')
        ids=np.unique(control['episode'][mask]);a=[];b=[]
        for episode in ids:
            m=mask&(control['episode']==episode)
            a.append(control['error'][m].mean());b.append(candidate['error'][m].mean())
        a=np.asarray(a);b=np.asarray(b);delta=b-a
        rng=np.random.default_rng(42)
        draws=delta[rng.integers(len(delta),size=(5000,len(delta)))].mean(1)
        result[name]={'control_l2':float(a.mean()),'candidate_l2':float(b.mean()),
                      'candidate_minus_control':float(delta.mean()),
                      'bootstrap_95_ci':np.quantile(draws,[.025,.975]).tolist(),
                      'paired_episodes':len(ids),'interpretation':'negative difference favors candidate; exploratory single-seed comparison'}
    return result

