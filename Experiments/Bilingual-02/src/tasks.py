import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base import *
from tokenizers import Tokenizer
from collections import Counter
import random
tok=Tokenizer.from_file(str(DATA/'tokens/tokenizer.json'))
bind=DATA/'binding'
bind.mkdir(exist_ok=True)
cfg=read(CFG/'binding.json')
names=read(REP/'names.json')
verbs={'zh':['帮助','邀请','拜访','表扬'],'en':['help','invite','visit','praise']}
past=['helped','invited','visited','praised']
known=[(a,b) for a in range(4) for b in range(4) if (a-b)%2]
novel=[(a,b) for a in range(4) for b in range(4) if (a-b)%4==2]
def make_pair(rng,panel,i,idx):
    l='zh' if i%2==0 else 'en'
    zh=l=='zh'
    nv=panel in ('entity','joint')
    combo=panel in ('combination','joint')
    cross=panel in ('cross','joint')
    bridge=cross or panel=='bridge' or (panel in ('train','val') and bool(i%4>=2))
    u,v=rng.choice(novel if combo else known)
    group=rng.sample(names[l]['novel' if nv else 'known'],4)
    cast=[f'[{w}]' for w in group]
    prefix=' '.join(str(j)+c for j,c in enumerate(cast))+'\n'
    def event(x,verb,y):
        if zh: return x+verbs[l][verb]+'了'+y
        return x+' '+past[verb]+' '+y
    def combine(clauses):
        return ('，'.join(clauses)+'。') if zh else (', '.join(clauses[:-1])+', and '+clauses[-1]+'. ')
    abcd=rng.sample(range(4),4)
    a,b,c,d=[cast[j] for j in abcd]
    first,second,queried,subject=[rng.randrange(2) for _ in range(4)]
    middle=['小红','小白'] if zh else ['Rose','Belle']
    pivot=rng.randrange(2)
    output=[]
    for flip in [0,1]:
        if not bridge:
            p=[a,c]
            q=[b,d]
            if flip: (p if subject else q).reverse()
            body=combine([event(p[j],[u,v][j],q[j]) for j in [0,1]])
            act=verbs[l][[u,v][queried]]
            if zh: body+=('谁'+act+'了别人？' if subject else '谁被人'+act+'了？')
            else: body+=('Who '+past[[u,v][queried]]+' someone?' if subject else 'Who was '+past[[u,v][queried]]+'?')
            gold=(p if subject else q)[queried]
        else:
            p=[a,b]
            q=[c,d]
            bridges=middle.copy()
            if flip: (bridges if pivot else q).reverse()
            part1=[event(p[j],u,bridges[j]) for j in [first,1-first]]
            part2=[event(middle[j],v,q[j]) for j in [second,1-second]]
            if cross:
                body=combine(part1)+('随后，' if zh else 'Later, ')+combine(part2)
                if zh: body+=p[queried]+verbs[l][u]+'了一个人。这个人又'+verbs[l][v]+'了谁？'
                else: body+=p[queried]+' '+past[u]+' someone. Who did that person '+verbs[l][v]+'?'
            else:
                body=combine(part1+part2)
                if zh: body+=p[queried]+verbs[l][u]+'的人'+verbs[l][v]+'了谁？'
                else: body+='Who did the person '+p[queried]+' '+past[u]+' '+verbs[l][v]+'?'
            gold=q[middle.index(bridges[queried])]
        text=prefix+body+' ='
        enc=tok.encode(text,add_special_tokens=False)
        pos=[]
        for m in re.finditer(r'\[([^\]]+)\]',prefix):
            where=[j for j,(aa,bb) in enumerate(enc.offsets) if aa>=m.start(1) and bb<=m.end(1)]
            assert len(where)==3 and tok.decode([enc.ids[k] for k in where])==m.group(1),(where,m.group(1))
            pos.append(where)
        start=next(j for j,(aa,bb) in enumerate(enc.offsets) if aa>=len(prefix))
        assert len(enc.ids)<=128 and len(pos)==4
        output.append(dict(panel=panel,pair=idx,flip=flip,lang=l,new_names=nv,new_combo=combo,bridge=bridge,cross=cross,
            query_subject=subject if not bridge else None,verbs=[u,v],text=text,ids=enc.ids,cast=pos,start=start,label=cast.index(gold)))
    assert output[0]['label']!=output[1]['label'] and Counter(output[0]['ids'])==Counter(output[1]['ids'])
    return output
def main():
    if (LOG/'bind-gpt-17/run.json').exists(): raise ValueError('Frozen task')
    rng=random.Random(cfg['generator_seed'])
    meta={}
    seen=set()
    roster=set()
    qset=forbidden()
    for panel in ['train','val',*cfg['panels']]:
        n=cfg['train_pairs'] if panel=='train' else cfg['valid_pairs'] if panel=='val' else cfg['test_pairs_per_panel']
        path=bind/(panel+'.jsonl')
        stats=Counter()
        m=0
        with path.open('w',encoding='utf8',newline='\n') as f:
            for i in range(n):
                while True:
                    ex=make_pair(rng,panel,i,i)
                    # Keep even the unordered roster combination disjoint between splits.
                    cast=tuple(sorted(re.findall(r'\[([^\]]+)\]',ex[0]['text'].split('\n')[0])))
                    if cast not in roster: break
                roster.add(cast)
                for r in ex:
                    assert r['text'] not in seen
                    assert not any(q in norm(r['text']) for q in qset)
                    seen.add(r['text'])
                    m=max(m,len(r['ids']))
                    stats[str(r['label'])]+=1
                    f.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
        meta[panel]=dict(sha=sha(path),n=n,classes=stats,max_length=m)
        print(panel,n,m)
    write(REP/'tasks.json',dict(meta=meta,duplicate_prompts=0,duplicate_rosters=0,total=len(seen),protocol=sha(CFG/'binding.md'),cfg=sha(CFG/'binding.json'),generator=sha(P/'src/tasks.py'),names=sha(REP/'names.json')))
if __name__=='__main__': main()
