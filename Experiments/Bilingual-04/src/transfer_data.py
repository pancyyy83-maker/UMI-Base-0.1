import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from core import *
import dataset
from dataset import namepool,ask,item,instance
from audit import recover
from chain import split_query
from collections import Counter
from features import pack,encode_bank
B=P/'Transfer'
BD=B/'Data'
BM=B/'Models'
BL=B/'Logs'
BR=B/'Reports'
for d in [BD,BM,BL,BR]:d.mkdir(exist_ok=True,parents=True)
tests=['active','passive','mixed','cleft','object']
diets=['root','branch']
def save(name,rows):
    p=BD/(name+'.jsonl')
    with p.open('w',encoding='utf8',newline='\n') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
    return dict(sha=sha(p),n=len(rows),tokens=sum(len(tok.encode(r['passage']).ids)+len(tok.encode(r['question']).ids) for r in rows))
def sample():
    names=read(D/'names.json')
    used=set(n for p in names.values() for a in p.values() for n in a)
    used.update(s for v in ['zh','en'] for k in ['known','novel'] for s in dataset.groups[v][k])
    rng=random.Random(9438612)
    pools={lang:namepool(rng,lang,128,used) for lang in ['zh','en']}
    worlds=[]
    for i in range(128):
        lang=['zh','en'][i%2]
        worlds.append(instance(i,rng.sample(pools[lang],7),lang,rng,True))
    sets={}
    for k in tests:
        sets[k]=[item(x,k,flip) for x in worlds for flip in [0,1]]
        for r in sets[k]:
            assert recover(r['passage'],r['question'],r['language'],pools[r['language']])[0]==(r['mid'],r['answer'])
        for a,b in zip(sets[k][::2],sets[k][1::2]):
            assert a['answer']!=b['answer'] and dataset.bag(a['passage'])==dataset.bag(b['passage'])
    assert all([r['answer'] for r in sets[k]]==[r['answer'] for r in sets['active']] for k in tests)
    balance={}
    for key in diets:
        rows=[]
        stats=Counter()
        for r in lines(D/'train.jsonl'):
            l=r['language']
            if r['one']:
                rows.append({k:r[k] for k in ['passage','question','answer']})
                continue
            pool=names['train'][l]
            text=r['passage']
            # Independent of the original target, original question anchor and middle.
            repeat=sorted(s for s in pool if text.count(s)==(2 if key=='root' else 3))
            assert len(repeat)==(1 if key=='root' else 2)
            subject=random.Random(52041+r['pair']).choice(repeat)
            u=r['u' if key=='root' else 'v']
            forward=r['f' if key=='root' else 'g']
            if (key=='root')==(r['layer']=='second'):forward^=r['variant']
            q=ask(subject,u,u,forward,0,True,False,l)
            label=recover(text,q,l,pool)[0][1]
            stats[l+str(u)+str(forward)]+=1
            rows.append(dict(passage=text,question=q,answer=label))
        assert all(a['answer']!=b['answer'] for a,b in zip(rows[::2],rows[1::2]))
        balance[key]=dict(stats)
        sets[key]=rows
    assert [r['passage'] for r in sets['branch']]==[r['passage'] for r in sets['root']]
    write(BR/'sample.json',dict(seed=9438612,names=pools,counts=balance,records={k:save(k,v) for k,v in sets.items()}))
    return sets
def main():
    assert not (BR/'sample.json').exists()
    sets=sample()
    sets['val']=list(lines(D/'val.jsonl'))
    bank={}
    work={}
    for d,rows in sets.items():
        work[d],v=pack(rows,bank)
        if d in tests:write(BD/(d+'.names.json'),v)
        print(d,len(bank))
    h=encode_bank(list(bank),backbone().cuda())
    store(BD/'data.pt',dict(bank=h,sets=work))
    write(BR/'cache.json',dict(code=sha(Path(__file__)),plan=sha(C/'transfer.md'),source=sha(source),sample=sha(BR/'sample.json'),cache=sha(BD/'data.pt')))
if __name__=='__main__':main()
