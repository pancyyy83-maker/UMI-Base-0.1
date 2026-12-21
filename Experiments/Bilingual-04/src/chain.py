import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from core import *
from reader import instantiate
from features import encode_bank,featurize
from train import predict,identity
def split_query(q):
    if '。' in q:
        a,b=q.split('。')
        if a.endswith('一个人'):first=a[:-3]+'谁？'
        elif a.startswith('有个人'):first='谁'+a[3:]+'？'
        else:return None
        if '这个人' not in b:return None
        return first,b.replace('又','').replace('这个人','{}')
    if '. ' in q:
        a,b=q.split('. ',1)
        if a.startswith('Someone '):first='Who '+a[8:]+'?'
        elif a.endswith(' someone'):
            stem,verb=a[:-8].rsplit(' ',1)
            if verb.endswith('ited') and not verb.endswith('vited'): base=verb[:-2]
            elif verb.endswith(('vited','ised')): base=verb[:-1]
            elif verb.endswith('ed'):base=verb[:-2]
            else:return None
            first='Who did '+stem+' '+base+'?'
        else:return None
        if 'that person' not in b:return None
        return first,b.replace('that person','{}')
    return None
def raw_pack(questions,model):
    bank={}
    rows=[];texts=[]
    for s,q in questions:
        xs,names=featurize(s,q,bank)
        rows.append(xs)
        texts.append(names)
    feats=encode_bank(list(bank),model).cuda()
    pack=[torch.from_numpy(np.stack(t)).cuda() for t in zip(*rows)]
    pack.append(torch.zeros(len(questions),dtype=torch.int16,device='cuda'))
    return feats,pack,texts
def solve(m,batch):
    bank,pack,vocab=batch
    p,h,g,_=predict(m,bank,pack)
    return [v[i] for v,i in zip(vocab,p.argmax(1).tolist())],p.amax(1).tolist()
def trained(a,s):
    st=torch.load(M/f'{a}-{s}'/'resume.pt',map_location='cpu',weights_only=True)
    assert st['id']==identity(a,s)
    m=instantiate(a,s)
    m.load_state_dict(st['model'])
    return m
def main():
    lm=backbone().cuda()
    keys=[p for p in cfg['panels'] if p not in ('direct','nested')]
    rows=[r for k in keys for r in lines(D/(k+'.jsonl'))]
    templates=[split_query(r['question']) for r in rows]
    assert all(templates)
    qs=[(r['passage'],a) for r,(a,b) in zip(rows,templates)]
    bank1=raw_pack(qs,lm)
    def next_batch(answers):
        return raw_pack([(r['passage'],b.replace('{}',word)) for r,(_,b),word in zip(rows,templates,answers)],lm)
    # Kept separate. The regular second query always uses the preceding prediction.
    oracle=next_batch([r['mid'] for r in rows])
    stats={}
    n=2*cfg['test_pairs']
    for a in cfg['arms']:
        for seed in cfg['seeds']:
            m=trained(a,seed)
            tag=f'{a}-{seed}'
            first,conf1=solve(m,bank1)
            batch2=next_batch(first)
            last,conf2=solve(m,batch2)
            upper,_=solve(m,oracle)
            records=[dict(first=f,answer=v,given_mid=u,first_question=tmp[0],second_question=tmp[1].replace('{}',f),confidence=y,first_confidence=x) for f,v,u,tmp,x,y in zip(first,last,upper,templates,conf1,conf2)]
            write(L/tag/'chain.json',dict(zip(keys,[records[k:k+n] for k in range(0,len(rows),n)])))
            item={}
            hit=np.asarray([v==r['answer'] for v,r in zip(last,rows)]).reshape(len(keys),-1,2)
            correct=np.asarray([v==r['mid'] for v,r in zip(first,rows)]).reshape(len(keys),-1,2)
            oi=np.asarray([v==r['answer'] for v,r in zip(upper,rows)]).reshape(len(keys),-1,2)
            for j,k in enumerate(keys):
                item[k]=dict(first=int(correct[j].all(1).sum()),final=int(hit[j].all(1).sum()),both=int((hit[j]&correct[j]).all(1).sum()),given_mid=int(oi[j].all(1).sum()),
                    zh=int(hit[j].all(1)[::2].sum()),en=int(hit[j].all(1)[1::2].sum()))
            item['six']=int(np.all([hit[keys.index(k)].all(1) for k in ('active','passive','cleft')],0).sum())
            item['four']=int(np.all([hit[keys.index(k)].all(1) for k in ('active','passive')],0).sum())
            stats[tag]=item
            print(tag,[item[p]['final'] for p in keys],item['four'],item['six'],flush=True)
    write(R/'chain.json',dict(code=sha(Path(__file__)),config=sha(C/'chain.md'),results=stats))
if __name__=='__main__':main()
