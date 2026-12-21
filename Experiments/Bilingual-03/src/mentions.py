import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import re
from collections import Counter
c=read(CFG/'plan.json')
def features(text):
    """Use public text only, no flags, answer, syntax tags, verb list or entity lexicon."""
    prefix,body=text.split('\n')
    cast=re.findall(r'\[([^\]]+)\]',prefix)
    assert len(cast)==4 and len(set(cast))==4
    regex=re.compile('|'.join(re.escape(s) for s in cast))
    enc=tok.encode(text,add_special_tokens=False)
    offset=enc.offsets
    end_at=lambda j:max(i for i,(a,b) in enumerate(offset) if a<j)
    pos=[]
    freq=Counter()
    for p in re.finditer(r'[^。！？，、,.!?;；\n]+',body):
        seg=p.group()
        words=set(re.findall(r"[a-z]+|[\u3400-\u9fff]",regex.sub(' ',seg).casefold()))
        freq.update(words)
        for m in regex.finditer(seg):
            z=len(prefix)+1+p.start()
            idx=cast.index(m.group())
            begin=next(i for i,(a,b) in enumerate(offset) if b>z+m.start())
            end=end_at(z+m.end())
            pos.append((idx,begin-1,end,end_at(z+len(seg)),p.start(),words))
    assert 1<=len(pos)<=8
    locations=np.zeros((8,3),np.int64)
    channels=np.zeros((8,4),np.float32)
    source=np.zeros(8,np.float32)
    shared=np.zeros((8,8),np.float32)
    for i,(cid,bef,last,seg_end,s,x) in enumerate(pos):
        locations[i]=[bef,last,seg_end]
        channels[i,cid]=1
        source[i]=float(any(t[0]==cid for t in pos[i+1:]))
        for j,(other,_,_,_,t,y) in enumerate(pos):
            if cid!=other and s!=t and any(freq[w]==2 for w in x&y):
                shared[i,j]=1
    return enc.ids,locations,channels,source,shared
def tensorize(panel,device='cuda'):
    cache=DATA/(panel+'.npz')
    if not cache.exists(): raise ValueError('Run audit first')
    with np.load(cache,allow_pickle=False) as d:
        return tuple(torch.from_numpy(d[n]).to(device) for n in ('ids','loc','member','source','rel','last','gold'))
def cache_rows(panel,rows):
    t=8*math.ceil(max(len(row['ids']) for row in rows)/8)
    n=len(rows)
    ids=np.zeros((n,t),dtype=np.int64)
    records=[]
    for j,r in enumerate(rows):
        raw,*v=features(r['text'])
        assert raw==r['ids']
        ids[j,:len(raw)]=raw
        assert v[1][:,r['label']].sum()>=1
        records.append(v)
    loc,member,source,rel=map(np.stack,zip(*records))
    last=np.array([len(r['ids'])-1 for r in rows],dtype=np.int64)
    gold=np.array([r['label'] for r in rows],dtype=np.int64)
    np.savez(DATA/(panel+'.npz'),ids=ids,loc=loc,member=member,source=source,rel=rel,last=last,gold=gold)
    return dict(mean_occurrences=float(member.sum()/n),mean_links=float(rel.sum()/n))
def fixed(pack):
    _,_,membership,s,r,_,_=pack
    score=((s[:,:,None]*r).sum(1)[:,:,None]*membership).sum(1)
    return 6.*score
class Reader(nn.Module):
    def __init__(self,state,arm):
        super().__init__()
        self.arm=arm
        self.model=old.build_model(state['model_cfg'])
        self.model.load_state_dict(state['model'])
        self.query=nn.Linear(512,c['width']*2,bias=False)
        self.keys=nn.Linear(512*3,c['width']*2,bias=False)
    def forward(self,ids,loc,member,source,rel,last):
        m=self.model
        rows=torch.arange(len(ids),device=ids.device)
        hidden=m.token(ids)+m.position(torch.arange(ids.shape[1],device=ids.device))
        for b in m.blocks: hidden=b(hidden)
        h=m.final_norm(hidden)
        q=self.query(h[rows,last]).reshape(len(ids),1,2,c['width'])
        x=h[rows[:,None,None],loc].flatten(2)
        k=self.keys(x).reshape(len(ids),8,2,c['width'])
        local,relay=(c['scale']*F.cosine_similarity(q.float(),k.float(),dim=-1)).unbind(-1)
        if self.arm=='local':
            out=local+relay
        else:
            if self.arm=='marginal':
                rel=rel.sum(2,keepdim=True)*rel.sum(1,keepdim=True)/rel.sum((1,2),keepdim=True).clamp_min(1.)
            elif self.arm!='join': raise ValueError('Unknown arm')
            out=local+(rel*(source*relay)[:,:,None]).sum(1)
        values=out[:,:,None].masked_fill(member==0,-80.)
        totals=member.sum(1)
        return (values.logsumexp(1)-totals.clamp_min(1.).log()).masked_fill(totals==0,-40.)
