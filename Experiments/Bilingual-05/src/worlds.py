import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base5 import *
import dataset as gen
from collections import Counter
def pools(rng):
    old=read(FOUR/'Data/names.json')
    seen={w for x in old.values() for y in x.values() for w in y}
    for d in ['Length','Transfer']:
        q=read(FOUR/d/'Reports/sample.json')
        seen.update(n for a in q['names'].values() for n in a)
        seen.update(q.get('mapping',{}).values())
    seen.update(n for l in ['zh','en'] for k in ['known','novel'] for n in gen.groups[l][k])
    reserved=read(C/'manual.json')
    avoid=json.dumps(reserved,ensure_ascii=False)
    starts=set(n[:2] for n in seen)
    pairs=set(s for n in seen if len(n)==3 for s in (n[:2],n[1:]))
    # Avoid ambiguity when scanning variable-length names in the text audit.
    out={}
    for part in ['train','val','test']:
        out[part]={}
        for l in ['zh','en']:
            seq=[]
            for short in [False,True]:
                n=112 if part=='train' else 56
                while n:
                    w=gen.namepool(rng,l,1,seen,short)[0]
                    if w in avoid:continue
                    if l=='zh':
                        if short and w in pairs:continue
                        if not short and any(q in seen for q in [w[:2],w[1:]]):continue
                        if not short:pairs.update([w[:2],w[1:]])
                    seq.append(w);n-=1
            out[part][l]=seq
    return out
def case(world,i,panel,variant,view):
    _,names,language,u,v,f,g,perm,side,voices,prefixes=world
    mode=i//8%4
    for_train=panel in ('train','val')
    swap2=mode in (1,3) if for_train else i//8%2==1
    j=i%8+16*int(swap2)
    if view:voices=['active' if a=='passive' else 'passive' for a in voices]
    world=(j,names,language,u,v,f,g,perm,side,voices,prefixes)
    k='mixed' if for_train else 'noise' if panel=='adverb' else panel
    row=gen.item(world,k,variant)
    if for_train and mode in (0,1):
        if mode==0:
            root=names[0];act=u;direction=f;label=row['mid']
        else:
            which=(i//32)%2
            root=names[1+which];act=v;direction=g
            offset=side[1+which]^variant^(1-direction)
            label=names[3+2*which+offset]
        row.update(question=gen.ask(root,act,act,direction,0,True,False,language),mid=label,answer=label,one=True,anchor=root)
    row.update(pair=i,view=view)
    return row
def main():
    if (R/'data.json').exists() or any(M.iterdir()):raise ValueError('Use a fresh folder')
    rng=random.Random(cfg['data_seed'])
    groups=pools(rng)
    write(D/'names.json',groups)
    used=set()
    info={}
    switch=[]
    for group,n in [('train',cfg['train_worlds']),('val',cfg['val_worlds']),('test',cfg['worlds'])]:
        worlds=[]
        for i in range(n):
            l=('zh','en')[i%2]
            names=rng.sample(groups[group][l],7)
            roster=tuple(sorted(names))
            assert roster not in used
            used.add(roster)
            world=gen.instance(i,names,l,rng,group=='test')
            worlds.append(world)
            if group=='train':
                swap2=i//8%4 in [1,3]
                switch.append([int((pos>=2)==swap2) for pos in world[7]])
        for panel in ([group] if group!='test' else cfg['panels']):
            views=2 if panel in ('train','val') else 1
            rows=[case(q,i,panel,flip,v) for i,q in enumerate(worlds) for flip in [0,1] for v in range(views)]
            for k in range(0,len(rows),2*views):
                a,b=rows[k],rows[k+views]
                assert a['answer']!=b['answer'] and a['question']==b['question']
                assert gen.bag(a['passage'])==gen.bag(b['passage'])
                if views==2:
                    for u in [k,k+2]:
                        assert rows[u]['answer']==rows[u+1]['answer'] and rows[u]['passage']!=rows[u+1]['passage']
            assert len(set((r['passage'],r['question']) for r in rows))==len(rows)
            f=D/(panel+'.jsonl')
            with f.open('w',encoding='utf8',newline='\n') as fp:
                for r in rows:fp.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
            info[panel]=dict(records=len(rows),sha=sha(f),inputs=sum(len(tok.encode(r['passage']).ids)+len(tok.encode(r['question']).ids) for r in rows))
            print(panel,len(rows),info[panel]['inputs'],flush=True)
    write(D/'switch.json',switch)
    write(R/'data.json',dict(splits=info,config=sha(C/'plan.json'),protocol=sha(C/'plan.md'),manual=sha(C/'manual.json'),names=sha(D/'names.json'),switch=sha(D/'switch.json'),code=sha(Path(__file__)),base=sha(FOUR/'src/dataset.py')))
if __name__=='__main__':main()
