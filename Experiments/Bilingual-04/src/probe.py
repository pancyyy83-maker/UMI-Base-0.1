import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from core import *
from chain import raw_pack,solve,split_query,trained
from reader import instantiate
from transfer_data import BR,BD,BL,BM,diets,tests
from transfer_train import transfer_id
from train import predict
from results import interval
from contextlib import redirect_stdout
import io
def restore(d,a,s):
    if d=='main':return trained(a,s)
    key=f'{d}-{a}-{s}'
    path=BM/key/'resume.pt'
    assert sha(path)==read(BL/key/'done.json')['checkpoint']
    st=torch.load(path,weights_only=True,map_location='cpu')
    assert st['id']==transfer_id(a,s,d)
    m=instantiate(a,s)
    m.load_state_dict(st['model'])
    return m
def prepare(queries,lm):
    # Featurize question parts from the raw strings only.
    split=[split_query(q) for p,q in queries]
    full=raw_pack(queries,lm)
    chosen=[i for i,r in enumerate(split) if r]
    first=raw_pack([(queries[i][0],split[i][0]) for i in chosen],lm) if chosen else None
    return queries,split,full,chosen,first
def apply(m,lm,prepared):
    queries,split,full,chosen,batch=prepared
    direct,pc=solve(m,full)
    records=[dict(answer=t,raw=t,score=u) for t,u in zip(direct,pc)]
    if chosen:
        first,fc=solve(m,batch)
        step2=[(queries[i][0],split[i][1].replace('{}',f)) for i,f in zip(chosen,first)]
        ends,conf=solve(m,raw_pack(step2,lm))
        for i,f,prob,q,e,z in zip(chosen,first,fc,step2,ends,conf):
            records[i].update(first=f,first_question=split[i][0],first_score=prob,second_question=q[1],answer=e,score=z)
    return records
def compact(items,rows):
    final=np.asarray([t['answer']==r['answer'] for t,r in zip(items,rows)]).reshape(len(tests),-1,2)
    mid=np.asarray([t['first']==r['mid'] for t,r in zip(items,rows)]).reshape(final.shape)
    raw=np.asarray([t['raw']==r['answer'] for t,r in zip(items,rows)]).reshape(final.shape)
    result={}
    flags={}
    for name,m in [('chain',final),('first',mid),('both',final&mid),('raw',raw)]:
        ok=m.all(-1)
        a,b,c,d,e=ok
        bits=dict(zip(tests,ok))
        bits.update(four=a&b,six=a&b&d,all=a&b&c&d&e)
        result[name]={p:[int(s.sum()),int(s[::2].sum()),int(s[1::2].sum())] for p,s in bits.items()}
        flags[name]=bits
    return result,flags
def main():
    lm=backbone().cuda()
    rows=[r for k in tests for r in lines(BD/(k+'.jsonl'))]
    queries=[(r['passage'],r['question']) for r in rows]
    man=read(C/'manual.json')
    t=time.perf_counter()
    data=prepare(queries,lm)
    personal=prepare([(p,q) for p,q,_ in man],lm)
    results={}; flags={}; answers={}
    for d in ['main',*diets]:
        for a in cfg['arms']:
            for seed in cfg['seeds']:
                m=restore(d,a,seed)
                name=f'{d}-{a}-{seed}'
                with redirect_stdout(io.StringIO()):
                    rec=apply(m,lm,data)
                    sample=apply(m,lm,personal)
                metrics,flag=compact(rec,rows)
                results[name]=metrics
                flags[name]=flag
                answers[name]=sample
                write(BL/(name+'.json'),rec)
                print(name,[v[0] for v in metrics['chain'].values()],sum(s['answer']==x[2] for x,s in zip(man,sample)),flush=True)
    out={}; gen={}
    def metric(d,a,key,mode='chain'):
        return np.array([flags[f'{d}-{a}-{s}'][mode][key] for s in cfg['seeds']],float)
    for k in [*tests,'four','six','all']:
        out[k]={a:interval(metric('branch',a,k)-metric('root',a,k)) for a in cfg['arms']}
        gen[k]={a:interval(metric('branch','join',k)-metric('branch',a,k)) for a in ['soft','marginal']}
    write(BR/'manual.json',dict(test=sha(C/'manual.json'),outputs=answers))
    write(BR/'transfer.json',dict(code=sha(Path(__file__)),chain=sha(P/'src/chain.py'),scores=results,change=out,join_vs=gen,seconds=time.perf_counter()-t))
if __name__=='__main__':main()
