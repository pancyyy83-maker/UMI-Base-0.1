import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from core import *
from reader import instantiate,fromdisk,loss_of
def main():
    bank,sets=fromdisk()
    pack=sets['train']
    result={}
    for a in cfg['arms']:
        m=instantiate(a,17)
        opt=torch.optim.AdamW(m.parameters(),lr=cfg['lr'],fused=True)
        subset=[x[:32] for x in pack]
        t=time.perf_counter()
        ls=[]
        for j in range(48):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                p,first,g=m(bank,subset[:-1])
                loss=loss_of(p,subset[-1])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            ls.append(float(loss.detach()))
        hit=int((p.argmax(-1)==subset[-1]).sum())
        assert torch.allclose(p.sum(1),torch.ones_like(g),atol=1e-5)
        stat=dict(start=ls[0],end=ls[-1],acc=hit,seconds=time.perf_counter()-t,peak=torch.cuda.max_memory_allocated()/2**20,params=sum(x.numel() for x in m.parameters()))
        print(a,stat)
        result[a]=dict(**stat,loss=ls)
        assert ls[-1]<ls[0]
    write(R/'smoke.json',dict(validation='train only',seed=17,features=sha(R/'features.json'),reader=sha(P/'src/reader.py'),values=result))
if __name__=='__main__':main()
