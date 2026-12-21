"""Local experiment entry point. Resume by repeating the same command."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
import os

ROOT=Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_bytes())


def checksum(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src,'sha256').hexdigest()


def call(program,*args):
    subprocess.run([sys.executable,'-X','utf8','-B','-u',str(ROOT/'src'/program),*args],cwd=ROOT,check=True)


def require_done(phase):
    done=ROOT/'Logs'/phase/'done.json'
    if not done.exists():
        raise RuntimeError(f'{phase} is not complete. Resume it first.')
    info=read(done)
    cfg=read(ROOT/'configs'/f'{phase}.json')
    if info['steps']!=cfg['steps'] or read(done.parent/'run.json')['cfg']!=cfg:
        raise RuntimeError(f'{phase} config and log disagree')
    if checksum(ROOT/'Models'/phase/'best.pt')!=info['weights_sha256']:
        raise RuntimeError(f'{phase} best checkpoint does not match its log')
    if phase=='pilot':
        rows=[json.loads(s) for s in (done.parent/'curve.jsonl').read_text().splitlines() if s.strip()]
        if not all(rows[-1]['val'][k]['nll']<rows[0]['val'][k]['nll'] for k in ('zh','en')):
            raise RuntimeError('Pilot did not improve both validation losses')


def train(phase):
    if phase=='pretrain':
        require_done('pilot')
    if phase=='sft':
        require_done('pretrain')
        for name,sha in read(ROOT/'Data/sft/manifest.json')['inputs'].items():
            if checksum(ROOT/name)!=sha:
                raise ValueError(f'SFT material changed: {name}')
    if not (ROOT/'Logs'/phase/'done.json').exists():
        call('train.py',f'configs/{phase}.json')
    if not (ROOT/'Logs'/phase/'done.json').exists():
        print('Training paused at a checkpoint. Repeat the same command to resume.')
        raise SystemExit(0)
    require_done(phase)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','pilot','pretrain','sft','train','evaluate','pause','verify'])
    parser.add_argument('--phase',choices=['pilot','pretrain','sft'])
    args=parser.parse_args()
    if args.action=='pause':
        if not args.phase:
            parser.error('pause needs --phase')
        folder=ROOT/'Models'/args.phase
        if (ROOT/'Logs'/args.phase/'done.json').exists() or not folder.exists():
            parser.error('No unfinished run for this stage')
        (folder/'pause.request').touch()
        print('Pause requested at next optimizer step.')
    elif args.action=='prepare':
        if any((ROOT/'Logs'/p/'run.json').exists() for p in ('pilot','pretrain','sft')):
            parser.error('Prepare data in an independent clean copy to preserve the recorded runs.')
        for script in ('download.py','prepare.py','make_sft.py','check_splits.py'):
            call(script)
    elif args.action=='train':
        for phase in ('pilot','pretrain','sft'):
            train(phase)
    elif args.action=='evaluate':
        require_done('pretrain')
        require_done('sft')
        call('evaluate.py')
        call('recall_probe.py')
        call('report.py')
    elif args.action=='verify':
        for phase in ('pilot','pretrain','sft'):
            require_done(phase)
        call('verify.py')
    else:
        train(args.action)


if __name__=='__main__':
    main()
