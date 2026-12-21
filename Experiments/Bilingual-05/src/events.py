import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base5 import *
import reader as prior_reader
class Flat(prior_reader.SpanReader):
    def __init__(self): super().__init__('soft')
    def forward(self,bank,inputs):
        p,q,g=super().forward(bank,inputs[:5])
        return p,q,g,None
class Events(nn.Module):
    """Learn two argument distributions per clause with no access to the question."""
    def __init__(self):
        super().__init__()
        d=cfg['width']
        self.project=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,d))
        self.position=nn.Embedding(T,d)
        self.width=nn.Embedding(U,d)
        self.cls=nn.Parameter(torch.zeros(1,1,d))
        self.blocks=nn.ModuleList([nn.TransformerEncoderLayer(d,4,d*2,dropout=0.,activation='gelu',batch_first=True,norm_first=True) for _ in range(2)])
        self.final=nn.LayerNorm(d)
        self.state=nn.Sequential(nn.Linear(3*d,d),nn.GELU(),nn.Linear(d,2))
        self.cue=nn.Embedding(14,d,padding_idx=0)
        self.evidence=nn.Linear(d,d,bias=False)
        self.compat=nn.Sequential(nn.Linear(2*d,d),nn.GELU(),nn.Linear(d,4))
        self.depth=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,1))
        self.register_buffer('pos',torch.arange(T))
        self.register_buffer('end',(torch.arange(T)[:,None]+torch.arange(U)).clamp_max(T-1))
    def encode(self,bank,s,valid):
        b=len(s)
        # The validity mask is taken from the literal span enumeration.
        x=self.project(bank[s,:T].float())+.2*self.position(self.pos)
        x=torch.cat([self.cls.expand(b*N,-1,-1),x.flatten(0,1)],1)
        keep=valid[:,:,:,0]
        mask=F.pad(~keep,(1,0),value=False).reshape(b*N,T+1)
        for layer in self.blocks:x=layer(x,src_key_padding_mask=mask)
        x=self.final(x).reshape(b,N,T+1,-1)
        h=x[:,:,1:]
        span=torch.cat([h.unsqueeze(3).expand(-1,-1,-1,U,-1),h[:,:,self.end],
                        self.width.weight.view(1,1,1,U,-1).expand(b,N,T,-1,-1)],dim=-1)
        logits=self.state(span).float().reshape(b,N,T*U,2).transpose(2,3)
        mask=valid.flatten(2)[:,:,None,:]
        slots=F.softmax(logits.masked_fill(~mask,-1.e5),-1)*mask
        return slots,x[:,:,0],h
    def forward(self,bank,inputs):
        s,q,match,keys,_,anchor=inputs
        s=s.long();q=q.long();keys=keys.long()
        b=len(s)
        valid=keys.view(b,N,T,U)>0
        slots,ctx,h=self.encode(bank,s,valid)
        # Query, text matches and their location only affect the traversal, never the slots.
        query=self.project(bank[q,T].float())
        clue=F.gelu(self.evidence(h)+self.cue(match.long())*.6)
        clue=clue.masked_fill(~valid[:,:,:,0,None],-1.e3).amax(2)
        z=ctx+clue
        raw=self.compat(torch.cat([z,query[:,None,:].expand(-1,N,-1)],-1)).view(b,N,2,2).float()
        raw=raw.masked_fill(~valid.any((-1,-2))[:,:,None,None],-1.e5)
        def advance(p,step):
            overlap=(slots*p.reshape(b,N,1,T*U)).sum(-1)
            score=raw[:,:,step,:]+(overlap+1.e-7).log()
            weights=score.flatten(1).softmax(1).reshape(b,N,2)
            target=(weights.flip(2)[:,:,:,None]*slots).sum(2)
            return torch.zeros((b,H+1),device=s.device).scatter_add_(1,keys,target.flatten(1))
        one=advance(anchor.float(),0)
        two=advance(one.gather(1,keys),1)
        gate=self.depth(query).float().sigmoid()
        return one*(1-gate)+two*gate,one,gate.flatten(),slots
def build(a,seed):
    torch.manual_seed(seed)
    torch.backends.mha.set_fastpath_enabled(False)
    assert a in cfg['arms']
    return (Flat() if a=='flat' else Events()).cuda()
def auxiliary(slots,lookup,swapped):
    # State comparison is made on the union of literal substrings across the four views.
    b=len(lookup)
    state=torch.zeros(b,4,N,2,4*T*U+1,device=slots.device)
    state.scatter_add_(-1,lookup.long().unsqueeze(-2).expand(-1,-1,-1,2,-1),slots.reshape(b,4,N,2,T*U))
    state=(state+1.e-9).sqrt()
    def hd(p,q):return .5*(p-q).square().sum(-1).mean(-1)
    pos=hd(state[:,::2],state[:,1::2]).mean()
    before,after=state[:,:2],state[:,2:]
    d=hd(before,after)
    inv=hd(before,after.flip(-2))
    mask=swapped[:,None,:]
    neg=((inv+F.relu(cfg['margin']-d))*mask).sum()/(mask.sum()*2).clamp_min(1)
    return pos,neg
def objective(a,out,labels,lookup,changed):
    p,_,_,slots=out
    nll=-(p.gather(1,labels.long()[:,None]).clamp_min(1.e-30).log()).mean()
    if a in ['flat','augment']:return nll,nll.detach()
    pos,neg=auxiliary(slots,lookup,changed)
    total=nll
    if a in ['same','paired']:total=total+cfg['positive']*pos
    if a in ['reverse','paired']:total=total+cfg['negative']*neg
    return total,nll.detach()
