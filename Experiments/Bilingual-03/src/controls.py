import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from mentions import c,tensorize,fixed,Reader
from run import validate
import gc
def run():
    validate()
    state=load_state()
    sets={p:tensorize(p) for p in c['panels']}
    legacy={}
    def emit(name,raw,**kw):
        print(name,[m['both'] for m in raw.values()],flush=True)
        write(LOG/name/'done.json',dict(metrics=raw,code=sha(Path(__file__)),audit=sha(REP/'audit.json'),**kw))
    folder=LOG/'fixed'
    folder.mkdir(exist_ok=True)
    results={}
    for p,t in sets.items():
        rows=list(lines(DATA/(p+'.jsonl')))
        ids,loc,member,s,rel,end,gold=t
        feat=lambda key:torch.tensor([r[key] for r in rows],device='cuda')
        legacy[p]=(ids,feat('cast'),feat('start'),end,gold)
        z=fixed(t).cpu()
        y=gold.cpu()
        result=metrics(z,y)
        result['ties']=int(((z==z.amax(-1,keepdim=True)).sum(-1)>1).sum())
        results[p]=result
        write(folder/(p+'.json'),dict(probabilities=z.softmax(-1).tolist(),y=y.tolist(),pred=z.argmax(-1).tolist()))
    emit('fixed',results)
    for family in ['gpt','position','umi',*c['diets']]:
        diagnostic=family in c['diets']
        for s in c['seeds']:
            name=(f'cut-{family}-{s}' if diagnostic else f'legacy-{family}-{s}')
            folder=LOG/name
            folder.mkdir(exist_ok=True)
            parent=f'{family}-join-{s}' if diagnostic else f'bind-{family}-{s}'
            dest=P if diagnostic else OLD
            checkpoint=dest/'Models'/parent/'resume.pt'
            identity=sha(checkpoint)
            assert identity==read(dest/'Logs'/parent/'done.json')['sha' if diagnostic else 'resume']
            record=torch.load(checkpoint,weights_only=True,map_location='cpu')
            assert record['step']==512
            model=Reader(state,'marginal') if diagnostic else old.Bound(state,family)
            model.load_state_dict(record['model'])
            model.cuda()
            del record
            tests=sets if diagnostic else legacy
            raw={p:assess(model,t,folder/(p+'.json')) for p,t in tests.items()}
            emit(name,raw,sha=identity,source=parent,posthoc=diagnostic,params=sum(q.numel() for q in model.parameters()))
            del model
            gc.collect()
            torch.cuda.empty_cache()
if __name__=='__main__': run()
