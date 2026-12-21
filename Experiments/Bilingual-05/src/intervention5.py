import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base5 import *
"""Exploratory control. Keep the same role marginals and reset only their correlation."""
from restore5 import restore
from train5 import predict
from encode5 import load_data,online
from metrics5 import panels,seeds
from statistics import median
def ablate(m):
    encode=m.encode
    def product(*args):
        marg,ctx,h,_=encode(*args)
        return marg,ctx,h,marg[:,:,0,:,None]*marg[:,:,1,None,:]
    m.encode=product
    return m
def measure(m,lm,tests):
    out=[]
    for p,q,_ in tests[:3]+tests:
        torch.cuda.synchronize()
        t=time.perf_counter()
        h,ft,v=online([(p,q)],lm)
        pack=ft+[torch.zeros(1,dtype=torch.int16,device='cuda')]
        torch.cuda.synchronize()
        t2=time.perf_counter()
        for model in m:predict(model,h,pack)
        torch.cuda.synchronize()
        t3=time.perf_counter()
        out.append([(t2-t)*1000,(t3-t2)*1000,(t3-t)*1000])
    return {'setup':'Serial three-seed reader, batch 1, already loaded, includes tokenization, no console formatting. Three warmups.', 'ms':out[3:], 'median_ms':np.median(out[3:],0).tolist(),'p90_ms':np.quantile(out[3:],.90,0).tolist()}
def main():
    start=time.perf_counter()
    bank,sets,_,_=load_data()
    res={};maxerr=0.
    for a in cfg['arms'][1:]:
        for s in seeds:
            name=f'{a}-{s}'
            m=ablate(restore('Joint',a,s))
            keys={};stats={}
            for p in panels:
                out=predict(m,bank,sets[p])
                saved=torch.load(P/'Joint'/'Logs'/name/(p+'.pt'),map_location='cpu',weights_only=True)
                err=float((out[3]-saved[3]).abs().max())
                assert err<1.e-5 and torch.isfinite(out[0]).all() and torch.allclose(out[0].sum(-1),torch.ones_like(out[2]),atol=1.e-5)
                maxerr=max(maxerr,err)
                y=sets[p][-1].cpu().long()
                hit=out[0].argmax(1)==y
                keys[p]=hit.view(-1,2).all(1)
                stats[p]=dict(single=int(hit.sum()),both=int(keys[p].sum()),pred=out[0].argmax(1).tolist(),changed=int((out[0].argmax(1)!=saved[0].argmax(1)).sum()))
            keys['four']=keys['active']&keys['passive']
            keys['six']=keys['four']&keys['cleft']
            keys['ten']=keys['six']&keys['object']&keys['mixed']
            for k in ['four','six','ten']:stats[k]=int(keys[k].sum())
            res[name]=stats
            print(name,stats['four'],stats['six'],stats['ten'],flush=True)
    latency=measure([restore('Joint','paired',s) for s in seeds],backbone().cuda(),read(C/'manual.json'))
    print('max marginal error',maxerr,'median ms',latency['median_ms'],'p90 ms',latency['p90_ms'])
    write(R/'intervention.json',dict(runs=res,latency=latency,seconds=time.perf_counter()-start,max_marginal_diff=maxerr,code=sha(Path(__file__))))
if __name__=='__main__':main()
