import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base5 import *
"""Privileged depth intervention on frozen weights. Never used by training or the UI."""
from restore5 import restore
from train5 import predict
from encode5 import load_data
def main():
    start=time.perf_counter()
    bank,sets,_,_=load_data()
    rows={}
    x,y=[list(lines(D/(p+'.jsonl'))) for p in ['mixed','nested']]
    assert all(a[k]==b[k] for a,b in zip(x,y) for k in ('passage','answer','mid','layer','anchor','variant','language'))
    for a in cfg['arms'][1:]:
        for s in cfg['seeds']:
            name=f'{a}-{s}'
            m=restore('Joint',a,s)
            root=P/'Joint'/'Logs'/name
            rows[name]={}
            for p in ('mixed','nested','direct'):
                saved=torch.load(root/(p+'.pt'),map_location='cpu',weights_only=True)
                if p=='mixed':ref=saved[-1]
                if p=='nested':assert torch.equal(ref,saved[-1])
                for target in [0,1]:
                    handle=m.depth.register_forward_hook(lambda _m,_x,o:torch.full_like(o,80. if target else -80.))
                    try:out=predict(m,bank,sets[p])
                    finally:handle.remove()
                    assert torch.allclose(out[2],torch.full_like(out[2],target))
                    assert torch.allclose(out[1],saved[1],atol=1.e-5) and torch.allclose(out[-1],saved[-1],atol=1.e-5)
                    assert torch.isfinite(out[0]).all() and torch.allclose(out[0].sum(-1),torch.ones_like(out[2]),atol=1.e-5)
                    pred=out[0].argmax(1)
                    hit=pred==sets[p][-1].cpu().long()
                    rows[name][f'{p}-{target+1}']=dict(single=int(hit.sum()),both=int(hit.view(-1,2).all(1).sum()),pred=pred.tolist())
            print(name,[(p,rows[name][p]['both']) for p in ('nested-1','nested-2','mixed-2','direct-1')],flush=True)
    write(R/'depth.json',dict(runs=rows,seconds=time.perf_counter()-start,code=sha(Path(__file__))))
if __name__=='__main__':main()
