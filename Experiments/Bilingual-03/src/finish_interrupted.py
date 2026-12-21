import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
"""Only needed if training finished and the final test was interrupted before done.json."""
from run import validate
from mentions import c,Reader,tensorize
from gpt import GPT
def main():
    validate()
    state=load_state()
    for f in sorted(LOG.glob('*/run.json')):
        d=f.parent
        ck=MOD/d.name/'resume.pt'
        if (d/'done.json').exists() or not ck.exists():continue
        info=read(f)
        st=torch.load(ck,weights_only=True,map_location='cpu')
        if st['step']!=512:continue
        iscross=d.name.startswith('cross-')
        assert info==st['ident' if iscross else 'id'] and info['initial']==sha(source)
        seed=info['seed']
        if iscross:
            assert info['code']==sha(P/'src/cross.py') and info['protocol']==sha(CFG/'cross.md')
            assert info['data']==sha(OLD/'Reports/tasks.json')
            m=old.Bound(state,'umi')
            sets={p:packed(p) for p in old.cfg['panels']}
        else:
            assert info['audit']==sha(REP/'audit.json')
            assert info['trainer']==sha(P/'src'/('gpt.py' if info['arm']=='gpt' else 'run.py'))
            m=(GPT if info['arm']=='gpt' else Reader)(state,info['arm'])
            sets={p:tensorize(p) for p in c['panels']}
        m.load_state_dict(st['model'])
        m.cuda()
        raw={p:assess(m,a,d/(p+'.json')) for p,a in sets.items()}
        order=info.get('order_seed',seed)
        count=read(REP/'inputs.json')['splits'][info.get('diet','original')]['tokens']*2
        seconds=st['seconds']
        meta=dict(inputs=count,order=read(OLD/'Logs'/f'bind-umi-{order}'/'done.json')['order'],padded=1441792,labels=16384,steps=512,metrics=raw,
            seconds=seconds,params=sum(x.numel() for x in m.parameters()),reconstructed=True)
        if iscross:
            meta.update(seed=seed,order_seed=order,arm='umi',allocated=None,resume=sha(ck),input_rate=count/seconds)
        else:meta.update(peak_mib=None,sha=sha(ck))
        write(d/'curve.json',st['curve'])
        write(d/'done.json',meta)
        print('recovered',d.name)
if __name__=='__main__':main()
