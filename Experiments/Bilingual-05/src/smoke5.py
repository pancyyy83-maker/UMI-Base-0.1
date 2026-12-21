import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base5 import *
from encode5 import load_data
from events import build,objective,auxiliary
def main():
    bank,packs,lookup,bits=load_data()
    rec={}
    group=torch.arange(0,128,16,device='cuda')+torch.arange(8,device='cuda')
    idx=(group[:,None]*4+torch.arange(4,device='cuda')).flatten()
    xs=[a[idx] for a in packs['train']]
    for a in ['flat','augment','paired']:
        m=build(a,17)
        t=time.perf_counter()
        opt=torch.optim.AdamW(m.parameters(),lr=cfg['lr'],fused=True)
        losses=[]
        for k in range(64):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                y=m(bank,xs[:-1])
                loss,nll=objective(a,y,xs[-1],lookup[group],bits[group])
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(float(nll))
        assert losses[-1]<losses[0] and torch.allclose(y[0].sum(1),torch.ones_like(y[2]),atol=1e-5)
        if a!='flat':
            with torch.no_grad():
                full=m(bank,xs[:-1])[3]
                altered=xs[:-1].copy()
                for t0 in [1,2,5]:altered[t0]=altered[t0].roll(7,0)
                other=m(bank,altered)[3]
                assert torch.equal(full,other)
                st=m.state_dict();new=build(a,73);new.load_state_dict(st)
                assert torch.allclose(new(bank,xs[:-1])[3],full)
        rec[a]=dict(nll=losses,params=sum(p.numel() for p in m.parameters()),seconds=time.perf_counter()-t,correct=int((y[0].argmax(1)==xs[-1]).sum()))
        print(a,losses[0],losses[-1],rec[a]['correct'],rec[a]['params'],rec[a]['seconds'],flush=True)
    # Check exact symmetry and a collapsed pair without any real examples.
    key=torch.arange(T*U,device='cuda').view(1,1,1,-1).expand(1,4,N,-1)
    z=torch.zeros(4,N,2,T*U,device='cuda')
    z[:,:,0,1]=1;z[:,:,1,2]=1
    swap=torch.ones(1,N,device='cuda',dtype=torch.bool)
    assert abs(float(auxiliary(z,key,swap)[1])-1.5)<.001
    z[2:]=z[:2].flip(2)
    u,v=auxiliary(z,key,swap)
    assert float(u)==0. and float(v)==0.
    write(R/'smoke.json',dict(records=rec,events=sha(P/'src/events.py'),features=sha(R/'features.json'),seed=17,question_blind=True,peak=torch.cuda.max_memory_allocated()//1048576))
if __name__=='__main__':main()
