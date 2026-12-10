"""Record committed source hashes for compute nodes without Git."""
import argparse
import json
from pathlib import Path
import re
import subprocess
from memorymaze_lewm.io import sha256,write_json


def verify_snapshot(root,record):
    root=Path(root).resolve()
    if not re.fullmatch(r'[0-9a-f]{40,64}',record.get('commit','')):raise ValueError('Invalid source commit')
    if not record.get('files'):raise ValueError('Empty source snapshot')
    for name,digest in record['files'].items():
        path=root/name
        if Path(name).is_absolute() or '..' in Path(name).parts or not path.resolve().is_relative_to(root):raise ValueError('Source path escape')
        if not path.is_file() or sha256(path)!=digest:raise ValueError('Source differs from committed snapshot: '+name)
    return record['commit']


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args();root=Path(__file__).resolve().parents[1]
    def git(*args):return subprocess.run(['git','-C',str(root),*args],capture_output=True,text=True,check=True).stdout
    if git('diff','HEAD','--name-only').strip():raise RuntimeError('Commit tracked source changes first')
    # Extra draft prose/data does not enter a GitHub tag; extra executable source
    # could shadow the committed code and must be committed first.
    extra=git('ls-files','--others','--exclude-standard','-z').split('\0')
    if any(p.endswith(('.py','.sh')) for p in extra if p):raise RuntimeError('Commit untracked executable source first')
    files={name:sha256(root/name) for name in git('ls-files','-z').split('\0') if name}
    record={'commit':git('rev-parse','HEAD').strip(),'files':files}
    verify_snapshot(root,record);write_json(args.out,record)


if __name__=='__main__':main()
