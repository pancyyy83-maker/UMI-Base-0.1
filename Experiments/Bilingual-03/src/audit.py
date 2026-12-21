import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from mentions import c,cache_rows,features,Counter
from build import roster
from audit_tasks import parse as previous_parser
import re
def solve(r):
    """Only for checking keys. Never imported by a reader."""
    text=r['text']
    prefix,body=text.split('\n')
    names=re.findall(r'\[([^\]]+)\]',prefix)
    if not body.startswith(('今天，','Today, ')): return previous_parser(r)
    body=body.replace('[','').replace(']','')
    if '今天' in body:
        seq=re.split('[，。]',body)
        query=seq[seq.index('随后')+3] if '随后' in seq else seq[5]
        anchor=query[:3]
        verb=query[3:5]
        edges=[]
        for s in seq[1:]:
            if len(edges)==4: break
            if s=='随后': continue
            if '被' in s:
                right,other=s.split('被')
                a,b=other[:-3],other[-3:-1]
                edges.append((a,b,right))
            else:
                first=s.split('了')[0]
                edges.append((first[:-2],first[-2:],s.split('了')[1]))
    else:
        query=body.split('. ')[-2] if 'Later, ' in body else body.split('. ')[-1]
        if 'Later, ' in body: anchor,verb=query.split()[:2]
        else: anchor,verb=query.split()[4:6]
        words=body.replace('Today, ','').replace('Later, ','').replace('. ',', ').split(', ')[:4]
        edges=[]
        for s in words:
            x=s.split()
            if len(x)==5 and x[1]=='was' and x[3]=='by': edges.append((x[-1],x[2],x[0]))
            else:
                assert len(x)==3,x
                edges.append(tuple(x))
    first=[b for a,t,b in edges if a==anchor and t==verb]
    assert len(first)==1,(text,first,edges,anchor,verb)
    second=[b for a,t,b in edges if a==first[0] and b!=anchor]
    assert len(second)==1,(text,second)
    return names.index(second[0])
def main():
    sealed=read(REP/'inputs.json')
    assert not list(LOG.glob('original-*'))
    used=set()
    pools={}
    meta={}
    bypanel={}
    training=set()
    for p in ['original','direction','val',*c['panels']]:
        path=DATA/(p+'.jsonl')
        assert sha(path)==sealed['splits'][p]['sha']
        rows=list(lines(path))
        bypanel[p]=rows
        name_set=set().union(*(set(roster(r['text'])) for r in rows))
        if p in ['original','direction']: training|=name_set
        elif p!='val': assert training.isdisjoint(name_set)
        assert len({r['text'] for r in rows})==len(rows)
        for a,b in zip(rows[::2],rows[1::2]):
            assert solve(a)==a['label'] and solve(b)==b['label']
            assert a['label']!=b['label'] and Counter(a['ids'])==Counter(b['ids'])
            assert roster(a['text'])==roster(b['text'])
        pools[p]=set(roster(r['text']) for r in rows)
        assert len(pools[p])==len(rows)//2
        if p in c['panels']: assert not pools[p]&(pools['original']|pools['direction']|pools['val'])
        if p in ['plain','passive']:
            assert [r['label'] for r in rows]==[r['label'] for r in bypanel['role']]
        meta[p]=cache_rows(p,rows)
        meta[p]['file']=sha(DATA/(p+'.npz'))
        meta[p]['count']=len(rows)
        print(p,len(rows),'checked',flush=True)
    assert sum(i['text']!=j['text'] for i,j in zip(bypanel['original'],bypanel['direction']))==2048
    write(REP/'audit.json',dict(inputs=sha(REP/'inputs.json'),reader=sha(P/'src/mentions.py'),records=meta,
        training_names=len(training),test_names=len(name_set),overlapping_names=0,overlapping_rosters=0,incorrect_answers=0))
if __name__=='__main__':main()
