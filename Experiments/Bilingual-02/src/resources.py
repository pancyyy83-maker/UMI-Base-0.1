import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base import *
def summarize():
    samples=list(lines(LOG/'gpu.jsonl'))
    jobs={}
    for p in sorted(LOG.glob('*/done.json')):
        d=read(p)
        name=p.parent.name
        seconds=d['seconds'] if 'seconds' in d else d['elapsed_s']
        mem=d.get('allocated',d.get('peak',0))
        if not mem: mem=max(r['allocated'] for r in read(p.parent/'curve.json'))
        jobs[name]=dict(seconds=seconds,inputs=d['inputs'],targets=d.get('trained',d.get('labels')),peak_mib=mem)
    total=sum(d['seconds'] for d in jobs.values())
    wh=sum((v['time']-u['time'])*(u['power']+v['power'])/7200 for u,v in zip(samples,samples[1:]) if 0<v['time']-u['time']<15)
    gpu={'count':len(samples),'sample_period_s':6,'span_s':samples[-1]['time']-samples[0]['time'],'peak_board_mib':max(v['used'] for v in samples),'peak_temp':max(v['temp'] for v in samples),'observed_wh':wh}
    out=dict(training_s=total,jobs=jobs,gpu=gpu,folder_bytes=sum(p.stat().st_size for p in P.rglob('*') if p.is_file()))
    write(REP/'resources.json',out)
    print(round(total,1),gpu,round(out['folder_bytes']/2**30,3))
if __name__=='__main__':summarize()
