"""Read-only baseline validation; all new reports live in the new run."""
import argparse
from pathlib import Path
from memorymaze_lewm.io import read_json,write_json,sha256
from memorymaze_lewm.validation import validate_data


def verify_manifest_hashes(base):
    run=base/'runs/baseline500_001'
    hashes={'splits_sha256':sha256(base/'data/splits.json'),
            'segments_sha256':sha256(base/'data/segments_reviewed.json')}
    if hashes['splits_sha256']!=read_json(run/'config.json')['signature']['split_hash']:
        raise ValueError('Split manifest differs from baseline training')
    if hashes['segments_sha256']!=read_json(run/'latents/provenance.json')['segments_hash']:
        raise ValueError('Segment manifest differs from baseline evaluation')
    return hashes


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();base=args.baseline_root;out=args.out
    hashes=verify_manifest_hashes(base)
    out.mkdir(parents=True,exist_ok=False)
    view=out/'data';view.mkdir()
    for name in ['train','eval','acquisition.json']:(view/name).symlink_to((base/'data'/name).resolve())
    result=validate_data(view,Path(__file__).resolve().parents[1]/'protocol/data_reference.json')
    if result['episodes']!=1200:raise ValueError('Expected fixed 1200-episode cohort')
    splits=read_json(base/'data/splits.json')['splits']
    if {k:len(v) for k,v in splits.items()}!={'model_train':500,'model_val':100,'probe_train':300,'probe_val':100,'test':200}:
        raise ValueError('Unexpected split sizes')
    expected=read_json(Path(__file__).resolve().parents[1]/'protocol/expected_membership.json')['500']
    if {k:[Path(p).name for p in v] for k,v in splits.items()}!=expected:raise ValueError('Split membership changed')
    segments=read_json(base/'data/segments_reviewed.json')['segments']
    approved={k:sum(s['split']==k and s['review_status']=='approved' for s in segments) for k in ['probe_train','probe_val','test']}
    if approved!={'probe_train':208,'probe_val':72,'test':156}:raise ValueError('Approved cohort changed')
    weights=base/'runs/baseline500_001/inference.pt';weight_hash=sha256(weights)
    if weight_hash!='55ccdf3d4d4530a3eca1eea4df2a98bd001e3824c0cc37d5154a0a735b0ef907':raise ValueError('Initial baseline checksum changed')
    write_json(out/'provenance.json',{'data_validation':result,'approved':approved,
        'initial_checkpoint_sha256':weight_hash,**hashes})
    print('FIXED_DATA_AND_INITIAL_CHECKPOINT_VERIFIED',flush=True)


if __name__=='__main__':main()
