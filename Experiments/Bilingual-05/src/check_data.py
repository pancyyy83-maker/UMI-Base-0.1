import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base5 import *
from audit import recover
from collections import Counter
def events(p,names,lang):
    phrases=split_story(p)
    result=[]
    for x in phrases:
        seq=sorted((w for w in names if w in x),key=x.index)
        assert len(seq)==2,(x,seq)
        pred=re.findall(r'帮助|邀请|拜访|表扬|helped|invited|visited|praised',x)
        assert len(pred)==1
        if '被' in x or ' was '+pred[0]+' by ' in x or x.startswith(('The person who ',pred[0]+'了')):
            seq.reverse()
        result.append([seq[0],pred[0],seq[1]])
    return result
def main():
    data=read(R/'data.json')
    pools=read(D/'names.json')
    switch=read(D/'switch.json')
    sets=[set(sum(z.values(),[])) for z in pools.values()]
    assert len(set.union(*sets))==sum(map(len,sets))
    out={};canon=None
    for panel,meta in data['splits'].items():
        path=D/(panel+'.jsonl')
        assert sha(path)==meta['sha']
        rows=list(lines(path))
        all_events=[]
        combos=set()
        bpe=[]
        delta=0
        for r in rows:
            l=r['language']
            names=pools[panel if panel in pools else 'test'][l]
            text=r['passage']
            assert recover(text,r['question'],l,names)[0]==(r['mid'],r['answer']),r
            edges=events(text,names,l)
            assert len(set(y for a,_,b in edges for y in (a,b)))==7
            all_events.append(edges)
            combos.add(str(r['u'])+str(r['v']))
        span=4 if panel in ['train','val'] else 2
        for j in range(0,len(rows),span):
            if span==4:
                assert all_events[j]==all_events[j+1] and all_events[j+2]==all_events[j+3]
                if panel=='train':
                    bits=switch[j//4]
                    for edge,changed,bit in zip(all_events[j],all_events[j+2],bits):
                        assert changed==(edge[::-1] if bit else edge)
                    delta+=2*sum(bits)
            for v in range(span//2):
                a,b=rows[j+v],rows[j+v+span//2]
                assert a['answer']!=b['answer'] and a['question']==b['question']
                assert Counter(a['passage'])==Counter(b['passage'])
                bpe.append(Counter(tok.encode(a['passage']).ids)==Counter(tok.encode(b['passage']).ids))
        if panel=='active':
            canon=all_events
            answers=[i['answer'] for i in rows]
        if panel in ['passive','cleft','object','mixed','nested','adverb']:
            assert all_events==canon and [r['answer'] for r in rows]==answers
        if panel!='train':write(R/(panel+'-events.json'),all_events)
        out[panel]=dict(checked=len(rows),combinations=sorted(combos),bpe_equal=sum(bpe),reversed_pairs=delta)
        if span==2:
            assert not (combos&set(out['train']['combinations']))
            assert all(r['language']==('zh' if j//2%2==0 else 'en') for j,r in enumerate(rows))
    write(R/'audit.json',dict(inputs=sha(R/'data.json'),code=sha(Path(__file__)),panels=out,names=list(map(len,sets)),same_pairs=len(switch)*12,reverse_pairs=out['train']['reversed_pairs']))
    print('checked',sum(a['checked'] for a in out.values()),'same',len(switch)*12,'reverse',out['train']['reversed_pairs'])
if __name__=='__main__':main()
