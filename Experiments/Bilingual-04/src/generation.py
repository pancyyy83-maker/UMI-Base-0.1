import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from core import *
from scoring import prompt_ids,generate
from base import norm
def main():
    items=[(p,i,r) for p in cfg['panels'] for i,r in enumerate(lines(D/(p+'.jsonl')))]
    inp=[prompt_ids(tok,[],r['passage']+(' ' if r['language']=='en' else '')+r['question'],232) for _,_,r in items]
    order=sorted(range(len(inp)),key=lambda j:len(inp[j]))
    print('questions',len(items),'longest',max(map(len,inp)))
    results={}
    for tag,sel in [('mix','selection'),('short','serving')]:
        path=TWO/'Models'/tag/'best.pt'
        assert sha(path)==read(TWO/'Reports'/(sel+'.json'))['sha']
        model=backbone()
        if tag=='short':model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'])
        model.cuda().eval()
        t=time.perf_counter()
        answers=[None]*len(items)
        for k in range(0,len(items),48):
            ids=order[k:k+48]
            for j,x in zip(ids,generate(model,[inp[i] for i in ids],limit=24,temp=0.0)):
                p,i,r=items[j]
                ans=norm(r['answer'])
                answers[j]=dict(panel=p,index=i,**x,hit=ans in norm(x['text']),exact=ans==norm(x['text']))
        write(L/('gen-'+tag+'.json'),answers)
        stats=dict(sha=sha(path),seconds=time.perf_counter()-t,n=len(answers),hit=sum(v['hit'] for v in answers),exact=sum(v['exact'] for v in answers),
            pair=sum(a['exact'] and b['exact'] for a,b in zip(answers[::2],answers[1::2])),stopped=sum(v['end'] for v in answers))
        print(tag,stats,flush=True)
        results[tag]=stats
        del model
    write(R/'generation.json',dict(code=sha(Path(__file__)),results=results,limit=24))
if __name__=='__main__':main()
