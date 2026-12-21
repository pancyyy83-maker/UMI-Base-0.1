import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base import *
"""Exploratory, after freezing all main decisions. No weight updates."""
from binding import torch,F,Bound,packed,assess,cfg,bind
import numpy as np
from collections import Counter
def flips(name,panel):
    row=read(LOG/name/(panel+'.json'))
    p=np.array(row['probabilities']).reshape(-1,2,4)
    pred=p.argmax(2)
    y=np.asarray(row['y']).reshape(-1,2)
    tv=np.abs(p[:,0]-p[:,1]).sum(1)*.5
    return dict(changed=int((pred[:,0]!=pred[:,1]).sum()),tv=float(tv.mean()),both=int((pred==y).all(1).sum()),pairs=len(y))
@torch.no_grad()
def oracle(m,key):
    records=list(lines(bind/(key+'.jsonl')))
    ids,cast,start,last,gold=packed(key)
    # Gold text span for diagnosis only, never used by the trained readout.
    spans=[]
    for r in records:
        name=[r['ids'][j] for j in r['cast'][r['label']]]
        first=[j for j in range(r['start'],len(r['ids'])-2) if r['ids'][j:j+3]==name]
        assert len(first)==1
        spans.append([first[0]+k for k in range(3)])
    spans=torch.tensor(spans,device='cuda')
    rows=torch.arange(len(records),device='cuda')
    e=m.model.token(ids)
    c=e[rows[:,None,None],cast].mean(2)
    v=e[rows[:,None],spans]
    similarity=F.normalize(m.W(c),dim=-1) @ F.normalize(m.W(v),dim=-1).transpose(1,2)
    score=similarity.mean(2)
    # Recompute the learned attention in small blocks for a span-mass check.
    mass=[]
    content=[]
    m.eval()
    for k in range(0,len(records),32):
        sl=slice(k,k+32)
        index=torch.arange(ids.shape[1],device='cuda')
        hidden=e[sl]+m.model.position(index)
        for layer in m.model.blocks: hidden=layer(hidden)
        hidden=m.model.final_norm(hidden)
        query=hidden[torch.arange(len(hidden),device='cuda'),last[sl]]
        logits=(m.K(hidden)*m.Q(query)[:,None,:]).sum(-1)/cfg['dim']**.5
        mask=(index[None,:]>=start[sl,None]) & (index[None,:]<=last[sl,None])
        a=logits.masked_fill(~mask,-torch.inf).softmax(1)
        mass.extend(a.gather(1,spans[sl]).sum(-1).tolist())
        pointer=(a[:,:,None]*F.normalize(m.W(e[sl]),dim=-1)).sum(1)
        content.extend(((F.normalize(m.W(c[sl]),dim=-1)*pointer[:,None,:]).sum(-1).argmax(1)==gold[sl]).tolist())
    return dict(oracle_only=float((score.argmax(1)==gold).float().mean()),learned_pointer_only=float(np.mean(content)),mass=float(np.mean(mass)),uniform_mass=float((3/(last-start+1).float()).mean()),n=len(records))
def main():
    torch.set_num_threads(3)
    sel=read(REP/'selection.json')
    initial=torch.load(MOD/sel['selected']/'best.pt',map_location='cpu',weights_only=True)
    train=packed('train')
    summary={}
    for s in cfg['seeds']:
        for a in cfg['arms']:
            name=f'bind-{a}-{s}'
            info=read(LOG/name/'done.json')
            assert sha(MOD/name/'resume.pt')==info['resume']
            st=torch.load(MOD/name/'resume.pt',map_location='cpu',weights_only=True)
            model=Bound(initial,a)
            model.load_state_dict(st['model'])
            del st
            model.cuda().eval()
            train_metrics=assess(model,train)
            record=dict(train=train_metrics,panels={p:flips(name,p) for p in cfg['panels']})
            if a=='umi': record['control']={p:oracle(model,p) for p in ['direct','entity','combination']}
            summary[name]=record
            print(name,train_metrics['correct'],train_metrics['both'],record.get('control',{}).get('entity',''))
            del model
    write(REP/'diagnostic.json',summary)
if __name__=='__main__': main()
