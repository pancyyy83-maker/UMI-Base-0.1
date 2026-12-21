import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from mentions import tensorize,fixed,c,Reader
from run import validate
from scoring import generate,prompt_ids,metrics as language
from base import norm
import re
def prefix_panel(p):
    rows=list(lines(DATA/(p+'.jsonl')))
    ids,loc,member,s,r,end,gold=tensorize(p,'cpu')
    at_start=torch.zeros_like(s)
    for j,row in enumerate(rows):
        header,body=row['text'].split('\n')
        names=re.findall(r'\[([^\]]+)\]',header)
        pattern=re.compile('|'.join(map(re.escape,names)))
        i=0
        for seg in re.split(r'[。！？，、,.!?;；\n]',body):
            for m in pattern.finditer(seg):
                at_start[j,i]=float(not seg[:m.start()].strip(' ['))
                assert member[j,i,names.index(m.group())]==1
                i+=1
        assert i==int(member[j].sum())
    scores=fixed((ids,loc,member,s*at_start,r,end,gold))
    d=metrics(scores,gold)
    d['ties']=int(((scores==scores.amax(-1,keepdim=True)).sum(-1)>1).sum())
    write(LOG/'prefix'/(p+'.json'),dict(probabilities=scores.softmax(-1).tolist(),pred=scores.argmax(-1).tolist(),y=gold.tolist()))
    return d
def collect():
    queries=[]
    for p in ['first','role','passive','verb']:
        for row in list(lines(DATA/(p+'.jsonl')))[:64]:
            head,body=row['text'].split('\n')
            names=re.findall(r'\[([^\]]+)\]',head)
            query=body.removesuffix(' =').replace('[','').replace(']','')
            queries.append(dict(lang=row['lang'],panel=p,pair=row['pair'],flip=row['flip'],query=query,names=names,gold=names[row['label']]))
    return queries
def report(model,queries):
    out=[]
    for j in range(0,len(queries),32):
        batch=queries[j:j+32]
        inputs=[prompt_ids(tok,[],q['query'],184) for q in batch]
        assert all(len(t)<184 for t in inputs)
        for q,r in zip(batch,generate(model,inputs,limit=24,temp=0.0)):
            answer=norm(r['text'])
            hits={w for w in q['names'] if norm(w) in answer}
            out.append(dict(**q,**r,hit=q['gold'] in hits,sole=hits=={q['gold']},exact=norm(q['gold'])==answer))
    return out
def main():
    validate()
    state=load_state()
    (LOG/'prefix').mkdir(exist_ok=True)
    (LOG/'free').mkdir(exist_ok=True)
    pf={p:prefix_panel(p) for p in c['panels']}
    write(LOG/'prefix'/'done.json',dict(metrics=pf,code=sha(Path(__file__)),audit=sha(REP/'audit.json'),posthoc=True))
    print('prefix',[m['both'] for m in pf.values()])
    queries=collect()
    result={}
    for tag in ['mix','short']+[f'{d}-join-{s}' for d in c['diets'] for s in c['seeds']]:
        m=old.build_model(state['model_cfg'])
        if tag in ['mix','short']:
            path=OLD/'Models'/tag/'best.pt'
            assert sha(path)==read(OLD/'Reports'/('selection.json' if tag=='mix' else 'serving.json'))['sha']
            m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'])
        else:
            path=MOD/tag/'resume.pt'
            assert sha(path)==read(LOG/tag/'done.json')['sha']
            data=torch.load(path,map_location='cpu',weights_only=True)['model']
            m.load_state_dict({key[6:]:v for key,v in data.items() if key.startswith('model.')})
            del data
        m.cuda().eval()
        generated=report(m,queries)
        write(LOG/'free'/(tag+'.json'),generated)
        result[tag]=dict(sha=sha(path),n=len(generated),both=sum(r['sole'] and t['sole'] for r,t in zip(generated[::2],generated[1::2])),
            val=language(m),**{k:sum(row[k] for row in generated) for k in ['hit','sole','exact','end']})
        print(tag,result[tag]['both'],result[tag]['hit'],flush=True)
        del m
    write(REP/'free.json',dict(code=sha(Path(__file__)),diagnostics=sha(CFG/'diagnostics.md'),results=result))
if __name__=='__main__':main()
