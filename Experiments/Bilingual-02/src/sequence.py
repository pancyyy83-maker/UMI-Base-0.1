import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base import *
import subprocess,time,math
def run(*args):
    subprocess.run([sys.executable,'-X','utf8','-B','-u',*args],cwd=P,check=True)
def assess():
    scores={}
    for name in ['continue','pure','mix']:
        rows=[r for r in read(LOG/name/'curve.json') if 'score' in r]
        last=rows[-1]['score']
        scores[name]=dict(start=rows[0]['score'],end=last,best=min(r['score'] for r in rows[1:]),finite=all(math.isfinite(r['score']) for r in rows[-3:]) and len(rows)>=3,best_step=read(LOG/name/'done.json')['beststep'])
    selected=min(['pure','mix'],key=lambda s:scores[s]['best'])
    def usable(k,t):
        return scores[k]['finite'] and scores[k]['end']-scores[k]['best']<=t
    gate=usable('continue',.1) and scores['continue']['end']<scores['continue']['start'] and usable(selected,.12)
    fixed=read(REP/'matched.json')
    for branch in ['pure','mix']:
        r=read(LOG/branch/'done.json')
        assert r['steps']==fixed['steps'] and r['trained']==fixed['targets'] and r['inputs']==fixed['inputs'] and r['replayed']==(0 if branch=='pure' else fixed['replace'])
        assert read(LOG/branch/'run.json')['origin']==read(LOG/'continue/done.json')['weights_sha256']
    d=dict(scores=scores,selected=selected,sha=sha(MOD/selected/'best.pt'),gate=gate)
    print('Numerical stability',d)
    write(REP/'selection.json',d)
    return d
if __name__=='__main__':
    if '--wait' in sys.argv:
        for _ in range(240):
            if (LOG/'continue/done.json').exists(): break
            time.sleep(4)
        else: raise TimeoutError('Verify continued pretraining first')
    assert (LOG/'continue/done.json').exists()
    for stage in ['pure','mix']:
        run('src/learn.py',stage)
        if not (LOG/stage/'done.json').exists(): raise SystemExit('paused')
    assess()
