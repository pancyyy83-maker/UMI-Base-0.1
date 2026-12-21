import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base5 import *
from events import Events,objective
W=T*U
class Joint(Events):
    def __init__(self):
        super().__init__()
        a=torch.arange(W)//U
        b=a+torch.arange(W)%U
        self.register_buffer('separate',(a[:,None]>b[None,:])|(a[None,:]>b[:,None]),persistent=False)
        self.enforce=True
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
        score=logits[:,:,0,:,None]+logits[:,:,1,None,:]
        pairs=mask.transpose(-1,-2)&mask
        if self.enforce:pairs=pairs&self.separate
        joint=score.masked_fill(~pairs,-1.e5).flatten(-2).softmax(-1).view(b,N,W,W)*pairs
        slots=torch.stack([joint.sum(-1),joint.sum(-2)],dim=2)
        return slots,x[:,:,0],h,joint
    def forward(self,bank,inputs):
        s,q,match,keys,_,anchor=inputs
        s=s.long();q=q.long();keys=keys.long()
        b=len(s)
        valid=keys.view(b,N,T,U)>0
        slots,ctx,h,joint=self.encode(bank,s,valid)
        # Query, text matches and their location only affect the traversal, never the slots.
        query=self.project(bank[q,T].float())
        clue=F.gelu(self.evidence(h)+self.cue(match.long())*.6)
        clue=clue.masked_fill(~valid[:,:,:,0,None],-1.e3).amax(2)
        z=ctx+clue
        raw=self.compat(torch.cat([z,query[:,None,:].expand(-1,N,-1)],-1)).view(b,N,2,2).float()
        raw=raw.masked_fill(~valid.any((-1,-2))[:,:,None,None],-1.e5)
        def advance(p,step):
            # If joint factorizes this is the same product of overlap and destination as in events.py.
            mass=p.reshape(b,N,W)
            forward=((mass[:,:,:,None]+1.e-7)*joint).sum(-2)
            backward=((mass[:,:,None,:]+1.e-7)*joint).sum(-1)
            targets=torch.stack([forward,backward],dim=2)
            weights=raw[:,:,step,:].flatten(1).softmax(1).reshape(b,N,2)
            target=(weights[:,:,:,None]*targets).sum(2)
            target=target/target.sum((1,2),keepdim=True).clamp_min(1.e-30)
            return torch.zeros((b,H+1),device=s.device).scatter_add_(1,keys,target.flatten(1))
        one=advance(anchor.float(),0)
        two=advance(one.gather(1,keys),1)
        gate=self.depth(query).float().sigmoid()
        return one*(1-gate)+two*gate,one,gate.flatten(),slots

def build(a,s):
    assert a!='flat'
    torch.manual_seed(s)
    torch.backends.mha.set_fastpath_enabled(False)
    return Joint().cuda()
