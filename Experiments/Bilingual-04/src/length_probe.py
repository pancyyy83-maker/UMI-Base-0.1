import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from core import *
from length_train import transfer_id,instantiate,load
from length_data import BD,BL,BM,BR,tests,prevD,prevR
from probe import prepare,apply,compact,restore
from results import interval
from contextlib import redirect_stdout
import io
def get_model(d,a,s):
    if d!='varied':return restore(d,a,s)
    tag=f'{d}-{a}-{s}'
    path=BM/tag/'resume.pt'
    assert sha(path)==read(BL/tag/'done.json')['checkpoint']
    ck=torch.load(path,map_location='cpu',weights_only=True)
    assert ck['id']==transfer_id(a,s,d)
    m=instantiate(a,s)
    m.load_state_dict(ck['model'])
    return m
def main():
    lm=backbone().cuda()
    sets={name:[r for k in tests for r in lines(directory/(k+'.jsonl'))] for directory,name in [(prevD,'regular'),(BD,'changed')]}
    data={k:prepare([(r['passage'],r['question']) for r in rows],lm) for k,rows in sets.items()}
    q=read(C/'manual.json')
    demo=prepare([(p,t) for p,t,_ in q],lm)
    ref=read(prevR/'transfer.json')['scores']
    results={};human={};flags={}
    for d in ['branch','varied']:
        for a in cfg['arms']:
            for s in cfg['seeds']:
                tag=f'{d}-{a}-{s}'
                m=get_model(d,a,s)
                with redirect_stdout(io.StringIO()):
                    records={k:apply(m,lm,v) for k,v in data.items()}
                    human[tag]=apply(m,lm,demo)
                results[tag]={}
                flags[tag]={}
                for k,v in records.items():
                    results[tag][k],flags[tag][k]=compact(v,sets[k])
                if d=='branch':assert results[tag]['regular']==ref[tag]
                write(BL/(tag+'.json'),records)
                print(tag,[[r['chain'][p][0] for p in ['four','six']] for r in results[tag].values()],sum(t[2]==r['answer'] for t,r in zip(q,human[tag])),flush=True)
    change={}
    for k in sets:
        change[k]={}
        for a in cfg['arms']:
            group=lambda d,p:np.array([flags[f'{d}-{a}-{s}'][k]['chain'][p] for s in cfg['seeds']],float)
            change[k][a]={p:interval(group('varied',p)-group('branch',p)) for p in ['four','six']}
    write(BR/'manual.json',dict(test=sha(C/'manual.json'),outputs=human))
    write(BR/'results.json',dict(code=sha(Path(__file__)),scores=results,deltas=change))
if __name__=='__main__':main()
