import argparse,json
from pathlib import Path
import numpy as np
from train_natural_compare import load

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--lewm',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    src,ref,out=map(Path,(a.source,a.lewm,a.out))
    m=json.loads((src/'provenance.json').read_text()); r=json.loads((ref/'provenance.json').read_text())
    for k in ('manifest_sha256','splits_sha256'):
        if m[k]!=r[k]: raise ValueError(k)
    if out.exists() and any(out.iterdir()): raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    for split in ('probe_train','probe_val','test'):
        d=load(src/f'{split}.npz'); b=load(ref/f'{split}.npz'); mask=d['obs_len']>=3
        sub={k:(v if k=='horizons' else v[mask]) for k,v in d.items()}
        for k in ('horizons','segment','episode','pair','label','obs_len','target','actions'):
            if not np.array_equal(sub[k],b[k]): raise ValueError(f'{split}: {k} mismatch')
        np.savez_compressed(out/f'{split}.npz',**sub); print(split,len(sub['label']),flush=True)
    m['subset']='obs_len>=3; exactly aligned with LeWM';(out/'provenance.json').write_text(json.dumps(m,indent=2))
if __name__=='__main__': main()
