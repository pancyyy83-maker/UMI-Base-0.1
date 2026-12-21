import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from core import *
from collections import Counter
def recover(passage,question,l,pool):
    zh=l=='zh'
    verb=r'帮助|邀请|拜访|表扬' if zh else r'help(?:ed)?|invit(?:e|ed)|visit(?:ed)?|prais(?:e|ed)'
    def verbs(text):
        return [s if zh else s[:4] for s in re.findall(verb,text)]
    def names(text):return sorted([name for name in pool if name in text],key=text.index)
    qn=names(question)
    assert len(qn)==1
    v=verbs(question)
    assert len(v) in (1,2)
    nested=len(v)==2 and not re.search(r'[。.]',question)
    if nested:
        if zh:
            g=not question.startswith('谁')
            if not g:v.reverse()
            f=question.index(qn[0])<question.index(v[0])
        else:
            g=question.startswith('Who did the')
            f='person who' not in question
            if not g:v.reverse()
    else:
        parts=re.split(r'[。.]',question)
        f=not parts[0].startswith(('谁','有个人','Someone','Who '+v[0]))
        g=None if len(v)==1 else parts[1].strip().startswith(('这个人','Who did'))
    sentences=[s.strip() for s in re.split('[。.]',passage) if s.strip()]
    assert len(sentences)==6
    def solve(reverse):
        edges=[]
        for s in sentences:
            seq=names(s)
            assert len(seq)==2
            if reverse and ('被' in s or ' by ' in s or s.startswith('The person who ') or ('的人是' in s and s.startswith(('帮助','拜访','邀请','表扬')))):seq.reverse()
            edges.append((seq[0],verbs(s)[0],seq[1]))
        def move(anchor,pred,right):
            possible=[(b if right else a) for a,u,b in edges if u==pred and (a if right else b)==anchor]
            if reverse: assert len(possible)==1,(passage,question,anchor,pred,right,edges,possible)
            return possible[0] if possible else ''
        mid=move(qn[0],v[0],f)
        return mid,(mid if g==None else move(mid,v[1],g))
    return solve(True),solve(False)[1]
def main():
    record=read(R/'data.json')
    names=read(D/'names.json')
    pools=[{s for lang in pool.values() for s in lang} for pool in names.values()]
    assert sum(map(len,pools))==len(set.union(*pools))
    schemes={}; canon=None
    for k,desc in record['splits'].items():
        path=D/(k+'.jsonl')
        assert sha(path)==desc['sha']
        rows=list(lines(path))
        answers=[]; rule=[];bag_ok=0
        for row in rows:
            group=k if k in ['train','val'] else 'short' if k=='length' else 'test'
            want,base=recover(row['passage'],row['question'],row['language'],names[group][row['language']])
            assert want==(row['mid'],row['answer']),(k,want,row)
            answers.append(want)
            rule.append(base)
        for a,b in zip(rows[::2],rows[1::2]):
            assert a['answer']!=b['answer'] and a['question']==b['question']
            assert Counter(re.findall(r'[a-z]+|[^\sa-z]',a['passage'].lower()))==Counter(re.findall(r'[a-z]+|[^\sa-z]',b['passage'].lower()))
            bag_ok+=Counter(tok.encode(a['passage']).ids)==Counter(tok.encode(b['passage']).ids)
        if k=='active':canon=answers
        if k in ['passive','mixed','cleft','object','nested','noise']:assert answers==canon
        if k not in ('train','val'):
            write(L/('order-'+k+'.json'),rule)
        schemes[k]=dict(checked=len(rows),bpe_equal_pairs=int(bag_ok),combos=sorted(set(str(r['u'])+str(r['v']) for r in rows)))
    for k in cfg['panels']: assert not set(schemes['train']['combos'])&set(schemes[k]['combos'])
    write(R/'audit.json',dict(code=sha(Path(__file__)),data=sha(R/'data.json'),panels=schemes,overlap=0))
    print([(p,s['bpe_equal_pairs']) for p,s in schemes.items()])
if __name__=='__main__':main()
