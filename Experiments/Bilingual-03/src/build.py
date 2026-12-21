import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import re
from collections import Counter
import tasks as prev
from itertools import chain
config=read(CFG/'plan.json')
names=read(OLD/'Reports/names.json')
verbs=prev.verbs
past=prev.past
def roster(text):
    return tuple(sorted(re.findall(r'\[([^\]]+)\]',text.split('\n')[0])))
def encode(text):
    enc=tok.encode(text,add_special_tokens=False)
    header=text.split('\n')[0]
    pos=[]
    for m in re.finditer(r'\[([^\]]+)\]',header):
        js=[j for j,(a,b) in enumerate(enc.offsets) if a>=m.start(1) and b<=m.end(1)]
        assert len(js)==3
        pos.append(js)
    off=next(i for i,(a,b) in enumerate(enc.offsets) if a>len(header))
    assert len(pos)==4 and len(enc.ids)<=128
    return dict(ids=enc.ids,cast=pos,start=off)
def render(world,panel,flip,index):
    lang,people,xy,u,v,w,ab,cd,anchor=world
    zh=lang=='zh'
    x,y=xy
    a,b,c,d=people
    names=people.copy()
    random.Random(41027+index*23+(0 if panel=='train' else 1)).shuffle(names)
    header=' '.join(f'{i}[{s}]' for i,s in enumerate(names))+'\n'
    visible=lambda s: s if panel=='plain' or s not in people else '['+s+']'
    def event(edge,passive=False):
        p,t,q=edge
        p,q=visible(p),visible(q)
        if passive:
            return q+'被'+p+verbs[lang][t]+'了' if zh else q+' was '+past[t]+' by '+p
        return p+verbs[lang][t]+'了'+q if zh else p+' '+past[t]+' '+q
    left=[(a,u,x),(d,u,y)]
    right=[(x,v,b),(y,v,c)]
    query=a
    target=b
    if panel in ['first','second']:
        if flip:
            if panel=='first': left=[(a,u,y),(d,u,x)]
            else: right=[(x,v,c),(y,v,b)]
            target=c
    elif panel=='verb':
        left=[(a,w if flip else u,x),(a,u if flip else w,y)]
        target=c if flip else b
    else:
        left=[(x,u,a),(a,u,y)] if flip else [(a,u,x),(y,u,a)]
        target=c if flip else b
    if ab: left.reverse()
    if cd: right.reverse()
    sep='，' if zh else ', '
    intro='今天，' if zh else 'Today, '
    part1=sep.join(event(e,panel=='passive') for e in left)
    part2=sep.join(event(e) for e in right)
    if panel=='train':
        text=intro+part1+sep+part2+('。' if zh else '. ')
        question=visible(a)+verbs[lang][u]+'的人'+verbs[lang][v]+'了谁？' if zh else 'Who did the person '+visible(a)+' '+past[u]+' '+verbs[lang][v]+'?'
    else:
        text=intro+part1+('。随后，' if zh else '. Later, ')+part2+('。' if zh else '. ')
        question=visible(a)+verbs[lang][u]+'了一个人。这个人又'+verbs[lang][v]+'了谁？' if zh else visible(a)+' '+past[u]+' someone. Who did that person '+verbs[lang][v]+'?'
    prompt=header+text+question+' ='
    return dict(panel=panel,pair=index,flip=flip,lang=lang,text=prompt,label=names.index(target),**encode(prompt))
def world(i,rng,used,train):
    lang='zh' if i%2==0 else 'en'
    pool=names[lang]['known' if train else 'novel']
    while True:
        p=rng.sample(pool,4)
        key=tuple(sorted(p))
        if key not in used: break
    used.add(key)
    xy=(['小红','小白'] if lang=='zh' else ['Rose','Belle']) if train else (rng.choice([['蓝松','银杏'],['青竹','紫云'],['江帆','晓霞'],['林川','夏雨']]) if lang=='zh' else rng.choice([['June','Nora'],['Mira','Dora'],['Miles','Adele'],['Faye','Cole']]))
    xys=rng.sample(xy,2)
    u,v=rng.choice(prev.known if train else prev.novel)
    w=rng.choice([j for j in range(4) if j not in [u,v]])
    return (lang,p,xys,u,v,w,rng.randrange(2),rng.randrange(2),0)
def save(name,items):
    labels=Counter()
    strings=set()
    for x,y in zip(items[::2],items[1::2]):
        assert x['label']!=y['label']
        assert Counter(x['ids'])==Counter(y['ids']),(x['text'],y['text'])
        for r in [x,y]:
            assert r['text'] not in strings
            strings.add(r['text'])
            labels[r['label']]+=1
    path=DATA/(name+'.jsonl')
    with path.open('w',encoding='utf8',newline='\n') as f:
        for r in items: f.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
    n=sum(len(r['ids']) for r in items)
    print(name,len(items),max(len(r['ids']) for r in items),n,labels)
    return dict(sha=sha(path),labels=labels,tokens=n,n=len(items))
def main():
    if list(LOG.glob('original-*')): raise ValueError('Keep sealed data')
    old.digest_input()
    rng=random.Random(config['gen'])
    all_old=set()
    for name in ('train','val',*old.cfg['panels']):
        all_old.update(roster(r['text']) for r in lines(old.bind/(name+'.jsonl')))
    data=list(lines(old.bind/'train.jsonl'))
    meta={'original':save('original',data)}
    val=list(lines(old.bind/'val.jsonl'))
    meta['val']=save('val',val)
    indices=[i for i in range(0,len(data),2) if data[i]['bridge']]
    targets=[]
    for l in ['zh','en']:
        targets+=rng.sample([i for i in indices if data[i]['lang']==l],512)
    for j,i in enumerate(targets):
        ix=2*j+int(data[i]['lang']=='en')
        item=world(ix,rng,all_old,True)
        for k in (0,1): data[i+k]=render(item,'train',k,i//2)
    meta['direction']=save('direction',data)
    n=config['per_panel']
    worldsets={p:[world(i,rng,all_old,False) for i in range(n)] for p in ['first','second','role','verb']}
    for panel in config['panels']:
        items=[]
        for i in range(n):
            if panel=='direct':
                while True:
                    rows=prev.make_pair(rng,'entity',i,i)
                    key=roster(rows[0]['text'])
                    if key not in all_old and tuple(rows[0]['verbs']) in prev.known: break
                all_old.add(key)
                u,v=rng.choice(prev.novel)
                a,b=rows[0]['verbs']
                word=verbs['zh'] if i%2==0 else past
                for k,r in enumerate(rows):
                    text=r['text'].replace(word[a],'PLACEHOLDER').replace(word[b],word[v]).replace('PLACEHOLDER',word[u])
                    items.append(dict(panel=panel,pair=i,flip=k,lang=r['lang'],text=text,label=r['label'],**encode(text)))
            else:
                worldname='role' if panel in ('plain','passive') else panel
                for k in (0,1): items.append(render(worldsets[worldname][i],panel,k,i))
        meta[panel]=save(panel,items)
    write(REP/'inputs.json',dict(splits=meta,protocol=sha(CFG/'plan.md'),config=sha(CFG/'plan.json'),generator=sha(Path(__file__)),original=sha(OLD/'Reports/tasks.json')))
if __name__=='__main__':main()
