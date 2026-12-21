import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base import *
from binding import Bound,digest_input,cfg,bind,torch
from collections import Counter
from tasks import tok
def parse(r):
    header,body=r['text'].split('\n')
    cast=re.findall(r'\[[^\]]+\]',header)
    if r['lang']=='zh':
        pat=r'(\[[^\]]+\]|小红|小白)(帮助|邀请|表扬|拜访)了(\[[^\]]+\]|小红|小白)'
        facts=re.findall(pat,body)
        if len(facts)==2:
            tail=body.split('。')[-1]
            role=2 if '被' in tail else 0
            return cast.index(next(f[role] for f in facts if f[1] in tail))
    else:
        pat=r'(\[[^\]]+\]|Rose|Belle) (visited|invited|helped|praised) (\[[^\]]+\]|Rose|Belle)'
        facts=re.findall(pat,body)
        if len(facts)==2:
            tail=body.split('Who ')[-1]
            role=2 if tail.startswith('was ') else 0
            return cast.index(next(f[role] for f in facts if f[1] in tail))
    assert len(facts)==4
    who=re.findall(r'\[[^\]]+\]',body)[-1]
    linked={a:b for a,_,b in facts}
    return cast.index(linked[linked[who]])
def main():
    digest_input()
    covered=set()
    pairings=set()
    count=0
    for panel in ['train','val',*cfg['panels']]:
        rows=list(lines(bind/(panel+'.jsonl')))
        for a,b in zip(rows[::2],rows[1::2]):
            assert Counter(a['ids'])==Counter(b['ids']) and a['label']!=b['label'] and a['pair']==b['pair']
        for r in rows:
            assert r['label']==parse(r)
            assert tok.decode(r['ids'])==r['text']
            words=set(re.findall(r'\[[^\]]+\]',r['text'].split('\n')[0]))
            actions=tuple(sorted(r['verbs']))
            if panel=='train':
                covered.update(words)
                pairings.add(actions)
            else:
                assert (actions not in pairings)==r['new_combo']
                assert (words.isdisjoint(covered) if r['new_names'] else words<=covered)
            count+=1
    assert len(covered)==64
    result=dict(checked=count,visible_training_names=len(covered),seen_pairs=list(sorted(pairings)),incorrect_labels=0,unmatched_bags=0)
    print(result)
    torch.set_num_threads(4)
    state=torch.load(OLD/'Models/pretrain/best.pt',weights_only=True,map_location='cpu')
    X=torch.tensor([rows[0]['ids']])
    C=torch.tensor([rows[0]['cast']])
    start=torch.tensor([rows[0]['start']])
    last=torch.tensor([X.size(1)-1])
    params={}
    for arm in cfg['arms']:
        torch.manual_seed(17)
        m=Bound(state,arm).eval()
        with torch.no_grad():
            score=m(X,C,start,last)
            assert score.shape==(1,4) and torch.isfinite(score).all()
            padded=m(torch.cat([X,torch.ones((1,6),dtype=torch.long)],dim=1),C,start,last)
            torch.testing.assert_close(score,padded,atol=2e-5,rtol=1e-4)
            if arm=='gpt':
                torch.testing.assert_close(score,m.model(X)[:,-1,20:24],atol=2e-5,rtol=1e-4)
            params[arm]=sum(t.numel() for t in m.parameters())
    assert params['umi']==params['position']
    result.update(params=params,pad_invariance=True,baseline_logits=True)
    print(params)
    write(REP/'task-audit.json',result)
if __name__=='__main__': main()
