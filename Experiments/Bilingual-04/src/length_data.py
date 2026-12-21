import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from core import *
from transfer_data import BD as prevD,BR as prevR,tests
from dataset import namepool,instance,item
from audit import recover
from features import pack,encode_bank
B=P/'Length'
BD=B/'Data'
BM=B/'Models'
BL=B/'Logs'
BR=B/'Reports'
for d in [BD,BM,BL,BR]:d.mkdir(exist_ok=True,parents=True)
diets=['varied']
def save(key,rows):
    p=BD/(key+'.jsonl')
    with p.open('w',encoding='utf8',newline='\n') as f:
        for x in rows:f.write(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n')
    return dict(n=len(rows),sha=sha(p),tokens=sum(len(tok.encode(r['passage']).ids)+len(tok.encode(r['question']).ids) for r in rows))
def build():
    names=read(D/'names.json')
    new=read(prevR/'sample.json')['names']
    used=set(n for part in [*names.values(),new] for pool in part.values() for n in pool)
    used.update(s for l in ['zh','en'] for k in ['known','novel'] for s in read(TWO/'Reports/names.json')[l][k])
    ignore=json.dumps(read(C/'manual.json'),ensure_ascii=False)
    rng=random.Random(491268)
    mapping={}
    pools={}
    for lang in ('zh','en'):
        draw=[]
        while len(draw)<208:
            word=namepool(rng,lang,1,used,True)[0]
            if word in ignore or any(word in x for x in used if x!=word):continue
            draw.append(word)
        pools[lang]=draw[:128]
        old=rng.sample(names['train'][lang],80)
        mapping.update(dict(zip(old,draw[128:])))
    regex=re.compile('|'.join(map(re.escape,mapping)))
    rows=[]
    for r in lines(prevD/'branch.jsonl'):
        v={k:regex.sub(lambda m:mapping[m.group()],s) for k,s in r.items()}
        assert v['answer'] in v['passage']
        rows.append(v)
    assert len(rows)==8192
    sets=dict(varied=rows)
    worlds=[]
    for i in range(128):
        l=('zh','en')[i%2]
        worlds.append(instance(i,rng.sample(pools[l],7),l,rng,True))
    for k in tests:
        sets[k]=[item(w,k,v) for w in worlds for v in [0,1]]
        for r in sets[k]:
            assert recover(r['passage'],r['question'],r['language'],pools[r['language']])[0]==(r['mid'],r['answer'])
    write(BR/'sample.json',dict(seed=491268,names=pools,mapping=mapping,records={k:save(k,v) for k,v in sets.items()}))
    return sets
def main():
    assert not (BR/'sample.json').exists()
    sets=build()
    sets['val']=list(lines(D/'val.jsonl'))
    bank={}; work={}
    for d,rows in sets.items():
        work[d],v=pack(rows,bank)
        if d in tests:write(BD/(d+'.names.json'),v)
    h=encode_bank(list(bank),backbone().cuda())
    store(BD/'data.pt',dict(bank=h,sets=work))
    write(BR/'cache.json',dict(code=sha(Path(__file__)),plan=sha(C/'length.md'),source=sha(source),sample=sha(BR/'sample.json'),cache=sha(BD/'data.pt')))
if __name__=='__main__':main()
