import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from core import *
from collections import Counter
from itertools import product
import itertools
groups=read(TWO/'Reports/names.json')
zhverbs=['帮助','邀请','拜访','表扬']
enverbs=['help','invite','visit','praise']
past=['helped','invited','visited','praised']
def namepool(rng,lang,n,used,short=False):
    result=[]
    while len(result)<n:
        if lang=='zh':
            name=rng.choice('孙林于顾苏吴陈沈赵周田石罗韩白陆唐秦张许高')+''.join(rng.sample('晴静明子月辰乐林阳露斐清轩云雨瑶逸涛倩芊珊之航晨婉启哲欣志川欢星枫晓可宁泉扬夏伊莹羽海秋希青然远言安妍秋南',1 if short else 2))
        else:
            make=lambda n:''.join(rng.choice('bdfghjklmnprstvz')+rng.choice('aeiou') for _ in range(n)).capitalize()
            name=make(2)+' '+make(2) if short else make(3)
        if name in used:continue
        used.add(name)
        result.append(name)
    return result
def render(e,form,lang):
    a,u,b=e
    if lang=='zh':
        v=zhverbs[u]
        return {'active':a+v+'了'+b,'passive':b+'被'+a+v+'了','cleft':v+'了'+b+'的人是'+a,'object':a+v+'的人是'+b}[form]+'。'
    v=past[u]
    return {'active':f'{a} {v} {b}','passive':f'{b} was {v} by {a}','cleft':f'The person who {v} {b} was {a}','object':f'The person {a} {v} was {b}'}[form]+'.'
def ask(a,u,v,f,g,one,nested,l):
    if l=='zh':
        x,y=zhverbs[u],zhverbs[v]
        if one: return a+x+'了谁？' if f else '谁'+x+'了'+a+'？'
        if nested:
            mid=a+x+'的人' if f else x+'了'+a+'的人'
            return mid+y+'了谁？' if g else '谁'+y+'了'+mid+'？'
        part=a+x+'了一个人。' if f else '有个人'+x+'了'+a+'。'
        return part+('这个人又'+y+'了谁？' if g else '谁又'+y+'了这个人？')
    if one:return f'Who did {a} {enverbs[u]}?' if f else f'Who {past[u]} {a}?'
    if nested:
        middle=f'the person {a} {past[u]}' if f else f'the person who {past[u]} {a}'
        return f'Who did {middle} {enverbs[v]}?' if g else f'Who {past[v]} {middle}?'
    part=f'{a} {past[u]} someone. ' if f else f'Someone {past[u]} {a}. '
    return part+(f'Who did that person {enverbs[v]}?' if g else f'Who {past[v]} that person?')
def instance(i,names,lang,rng,test):
    combos=[(a,b) for a in range(4) for b in range(4) if a!=b and ((a-b)%2==0)==test]
    u,v=rng.choice(combos)
    # Alternate direction and switched layer independently of language.
    f,g=(i//2)%2,(i//4)%2
    perm=rng.sample(range(6),6)
    side=[rng.randrange(2) for j in range(3)]
    voices=rng.sample(['active']*3+['passive']*3,6)
    prefixes=rng.sample([0,1,2,0,1,2],6)
    return (i,names,lang,u,v,f,g,perm,side,voices,prefixes)
def item(world,panel,flip):
    i,names,lang,u,v,f,g,perm,side,voices,prefixes=world
    a,x,y,b,d,e,h=names
    one=panel=='direct' or (panel in ('train','val') and i//8%2==0)
    typ=panel
    if panel in ('train','val','length','noise','direct','verbs','nested'):typ='mixed'
    flip_first=one or i//16%2==0
    w,z=[t for t in range(4) if t not in (u,v)]
    bits=[s^(flip and ((j==0)==flip_first)) for j,s in enumerate(side)]
    def orient(m,n,verb,forward):return (m,verb,n) if forward else (n,verb,m)
    def fork(m,l,r,verb,other,j,forward):
        if panel=='verbs':
            return [orient(m,l,other if bits[j] else verb,forward), orient(m,r,verb if bits[j] else other,forward)]
        return [orient(m,l,verb,not bits[j]),orient(m,r,verb,bits[j])]
    edges=fork(a,x,y,u,w,0,f)+fork(x,b,d,v,z,1,g)+fork(y,e,h,v,z,2,g)
    def step(m,t,forward):
        choices=[dst if forward else src for src,p,dst in edges if p==t and (src if forward else dst)==m]
        assert len(choices)==1
        return choices[0]
    mid=step(a,u,f)
    ans=mid if one else step(mid,v,g)
    pieces=[]
    for idx in perm:
        form=typ if typ!='mixed' else voices[idx]
        sentence=render(edges[idx],form,lang)
        if panel=='noise':
            sentence=(['昨天，','随后，','据说，'] if lang=='zh' else ['Yesterday, ','Later, ','Reportedly, '])[prefixes[idx]]+sentence
        pieces.append(sentence)
    story=('' if lang=='zh' else ' ').join(pieces)
    question=ask(a,u,v,f,g,one,panel=='nested',lang)
    return dict(pair=i,variant=flip,language=lang,passage=story,question=question,answer=ans,mid=mid,one=one,
                layer='first' if flip_first else 'second',u=u,v=v,f=f,g=g,anchor=a)
def bag(text):
    return Counter(re.findall(r'[a-z]+|[^\sa-z]',text.lower()))
def main():
    if (R/'data.json').exists() or any(M.iterdir()): raise ValueError('Use a new folder to rebuild')
    used={name for l in ['zh','en'] for k in ['known','novel'] for name in groups[l][k]}
    rng=random.Random(cfg['data_seed'])
    allnames={}
    rosters=set()
    panels={}
    for group,n in [('train',cfg['train_pairs']),('val',cfg['val_pairs']),('test',cfg['test_pairs']),('short',cfg['test_pairs'])]:
        pool=allnames[group]={lang:namepool(rng,lang,160 if group=='train' else 96,used,group=='short') for lang in ['zh','en']}
        worlds=[]
        for i in range(n):
            lang=['zh','en'][i%2]
            while True:
                names=rng.sample(pool[lang],7)
                frozen=tuple(sorted(names))
                if frozen not in rosters:break
            rosters.add(frozen)
            worlds.append(instance(i,names,lang,rng,group in ['test','short']))
        keys=[group] if group in ['train','val'] else ['length'] if group=='short' else [a for a in cfg['panels'] if a!='length']
        for key in keys:
            rows=[item(q,key,v) for q in worlds for v in range(2)]
            for l,r in zip(rows[::2],rows[1::2]):
                assert bag(l['passage'])==bag(r['passage']) and l['answer']!=r['answer'] and l['question']==r['question']
            assert len({(r['passage'],r['question']) for r in rows})==2*n
            path=D/(key+'.jsonl')
            with path.open('w',encoding='utf8',newline='\n') as fp:
                for r in rows:fp.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
            panels[key]=dict(records=len(rows),sha=sha(path),direct=sum(x['one'] for x in rows))
    write(D/'names.json',allnames)
    write(R/'data.json',dict(splits=panels,names=sha(D/'names.json'),protocol=sha(C/'plan.md'),config=sha(C/'plan.json'),generator=sha(Path(__file__))))
    print('records',sum(x['records'] for x in panels.values()))
if __name__=='__main__':main()
