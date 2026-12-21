import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from core import *
from features import T,U,N,H,normalize
class SpanReader(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        width=cfg['width']
        self.project=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,width))
        self.cue=nn.Embedding(14,width,padding_idx=0)
        self.position=nn.Embedding(T,width)
        self.length=nn.Embedding(U,width)
        self.blocks=nn.ModuleList([nn.TransformerEncoderLayer(width,cfg['heads'],width*2,dropout=0.,batch_first=True,norm_first=True,activation='gelu') for _ in range(cfg['layers'])])
        self.hop=nn.Sequential(nn.Linear(width,width),nn.GELU(),nn.Linear(width,1))
        self.final=nn.LayerNorm(width)
        self.score=nn.Sequential(nn.Linear(3*width,width),nn.GELU(),nn.Linear(width,2))
        self.link=nn.Linear(3*width,32,bias=False)
        self.receive=nn.Linear(width,32,bias=False)
        self.register_buffer('pos',torch.arange(T))
        self.register_buffer('lenidx',torch.arange(U))
        self.register_buffer('ends', (torch.arange(T)[:,None]+torch.arange(U)).clamp_max(T-1))
        self.register_buffer('selflink',torch.arange(H)[:,None]//(T*U)==torch.arange(N))
    def forward(self,bank,raw,arm=None):
        s,q,match,keys,edges=normalize(raw)
        b=len(s)
        lens=match!=0
        xs=self.project(bank[s,:,:][:,:,:T].float())
        qt=self.project(bank[q,T].float())
        x=xs+self.cue(match)*.45+self.position(self.pos)*.18
        # Separate clauses share the same query, with no chronological or gold fact IDs.
        x=torch.cat((qt[:,None,None,:].expand(-1,N,1,-1),x),dim=2).reshape(b*N,T+1,-1)
        pad=F.pad(~lens,(1,0),value=False).view(b*N,T+1)
        for block in self.blocks: x=block(x,src_key_padding_mask=pad)
        x=self.final(x.reshape(b,N,T+1,-1))
        context=x[:,:,0]
        h=x[:,:,1:]
        span=torch.cat([h[:,:,:,None,:].expand(-1,-1,-1,U,-1),h[:,:,self.ends],self.length(self.lenidx)[None,None,None,:,:].expand(b,N,T,-1,-1)],dim=-1).reshape(b,H,-1)
        scores=self.score(span).float().masked_fill(keys[:,:,None]==0,-1e5)
        first=F.softmax(scores[:,:,0],1)
        rel=self.link(span)
        dest=self.receive(context)
        sim=torch.bmm(rel,dest.transpose(1,2)).float()/math.sqrt(rel.shape[-1])
        sim=sim.masked_fill(self.selflink[None,:,:]|(~lens.any(2))[:,None,:],-1e5)
        sim=F.softmax(sim,dim=2)
        mode=arm or self.arm
        if mode=='marginal':
            edges=edges.sum(2,keepdim=True)*edges.sum(1,keepdim=True)/edges.sum((1,2),keepdim=True).clamp_min(1.)
        elif mode=='soft':
            edges=edges*0.
        elif mode!='join': raise ValueError(mode)
        # The link weights carry mass before the second global normalization.
        weight=(first[:,:,None]*sim*(1+cfg['bonus']*edges)).sum(dim=1)
        bias=weight.clamp_min(1.e-8).log().repeat_interleave(T*U,1)
        second=F.softmax(scores[:,:,1]+bias,1)
        gate=self.hop(qt).float().sigmoid()
        final=(1-gate)*first+gate*second
        def merge(probs):
            return torch.zeros((b,H+1),device=probs.device).scatter_add_(1,keys,probs)
        return merge(final),merge(first),gate.flatten()
def loss_of(p,y):
    return -p.gather(1,y.long().view(-1,1)).clamp_min(1.e-28).log().mean()
def instantiate(arm,seed):
    torch.manual_seed(seed)
    torch.backends.mha.set_fastpath_enabled(False)
    return SpanReader(arm).cuda()
def fromdisk():
    from features import load_inputs
    x=load_inputs()
    return x['bank'].cuda(),{p:[a.cuda() for a in pack] for p,pack in x['sets'].items()}
