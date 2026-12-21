"""Reproduce the Bilingual-05 reader experiment under a new sibling directory."""
import argparse
import shutil
import subprocess
import sys
import datetime
from pathlib import Path

ROOT=Path(__file__).resolve().parent
EX=ROOT/'Experiments'
ORIGINAL=EX/'Bilingual-05'
STEPS=[
    ('worlds',),('check_data',),('encode5',),('smoke5',),('train5',),('metrics5',),
    ('train_joint',),('metrics5','Joint'),('replay5',),('metrics5','Decode'),
    ('answers5',),('intervention5',),('depth5',),('fresh5',),('tables5',)
]

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--resume',type=Path,help='A previous Bilingual-05-repro-* directory')
    cli.add_argument('--through-smoke',action='store_true',help='Stop after data preparation and smoke testing')
    args=cli.parse_args()
    subprocess.run([sys.executable,'-B',str(ROOT/'verify_bilingual.py')],check=True)
    for name in ['mix','short']:
        if not (EX/'Bilingual-02'/'Models'/name/'best.pt').is_file():
            raise SystemExit(f'Restore {name} first.')
    if args.resume:
        run=args.resume.resolve()
        if run.parent!=EX or not run.name.startswith('Bilingual-05-repro-'):
            raise SystemExit('Use a previously created experiment under Experiments.')
        for section in ('src','configs'):
            for p in (ORIGINAL/section).iterdir():
                if p.is_file() and (run/section/p.name).read_bytes()!=p.read_bytes():
                    raise ValueError('Source/config mismatch: '+p.name)
    else:
        run=EX/('Bilingual-05-repro-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
        run.mkdir(exist_ok=False)
        for section in ('src','configs'):
            shutil.copytree(ORIGINAL/section,run/section,ignore=shutil.ignore_patterns('__pycache__'))
    print('Experiment directory:',run,flush=True)
    for i,step in enumerate(STEPS):
        script,*extra=step
        if args.through_smoke and script=='train5':break
        marker=run/f'.step-{i:02d}-done'
        if marker.exists():continue
        if script=='fresh5' and (run/'Fresh/results.json').exists():
            raise SystemExit('Fresh evaluation already exists. Inspect the previous run before proceeding.')
        subprocess.run([sys.executable,'-X','utf8','-B','-u',str(run/'src'/(script+'.py')),*extra],
                       cwd=run,check=True)
        marker.write_text(' '.join(step)+'\n',encoding='utf8')
    print('Completed requested steps:',run)

if __name__=='__main__':main()
