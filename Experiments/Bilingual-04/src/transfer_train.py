import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from core import *
from reader import instantiate,loss_of
from train import predict,summary,validate,identity
from transfer_data import BD,BM,BL,BR,diets,tests
import gc
def transfer_id(a,s,d):
    return dict(primary=identity(a,s),diet=d,script=sha(Path(__file__)),cache=sha(BR/'cache.json'))
def runone(a,s,bank,sets,d):
    name=f'{d}-{a}-{s}'
    path=BM/name
    folder=BL/name
    for sub in [path,folder]: sub.mkdir(exist_ok=True)
    uid=transfer_id(a,s,d)
    if (folder/'run.json').exists():assert read(folder/'run.json')==uid
    else:write(folder/'run.json',uid)
    ck=path/'resume.pt'
    if (folder/'done.json').exists():
        assert sha(ck)==read(folder/'done.json')['checkpoint']
        return
    m=instantiate(a,s)
    opt=torch.optim.AdamW(m.parameters(),lr=cfg['lr'],betas=(.9,.95),weight_decay=.03,fused=True)
    pack=sets[d]
    rng=np.random.default_rng(s)
    order=np.concatenate([rng.permutation(len(pack[-1])) for _ in range(cfg['epochs'])]).reshape(-1,cfg['batch'])
    digest=hashlib.sha256(order.tobytes()).hexdigest()
    assert digest==read(L/f'{a}-{s}'/'done.json')['order']
    idx=torch.from_numpy(order).cuda()
    elapsed=0.
    steps=len(idx)
    k=0
    peak=0
    curve=[]
    torch.cuda.reset_peak_memory_stats()
    if ck.exists():
        st=torch.load(ck,map_location='cpu',weights_only=True)
        assert st['id']==uid and digest==st['digest']
        m.load_state_dict(st['model'])
        opt.load_state_dict(st['optimizer'])
        torch.set_rng_state(st['rng'])
        torch.cuda.set_rng_state(st['cuda'])
        k,curve,elapsed,peak=st['step'],st['curve'],st['seconds'],st['peak']
        del st
    append(folder/'sessions.jsonl',dict(start=k,time=time.time()))
    torch.cuda.synchronize()
    t=time.perf_counter()
    if not k:curve.append(dict(step=0,val=summary(predict(m,bank,sets['val']))))
    losses=[]
    for k in range(k+1,steps+1):
        lr=cfg['lr']*min(1,k/cfg['warm'])*(.15+.85*(1+math.cos(math.pi*k/steps))/2)
        opt.param_groups[0]['lr']=lr
        batch=[a.index_select(0,idx[k-1]) for a in pack]
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            p,_,_=m(bank,batch[:-1])
            loss=loss_of(p,batch[-1])
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
        pause=(path/'pause').exists()
        if pause or k%cfg['interval']==0 or k==steps:
            val=summary(predict(m,bank,sets['val']))
            peak=max(peak,torch.cuda.max_memory_allocated()//1048576)
            curve.append(dict(step=k,loss=sum(losses)/len(losses),val=val,lr=lr,seconds=elapsed+time.perf_counter()-t))
            losses=[]
            store(ck,dict(id=uid,digest=digest,model=m.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),curve=curve,step=k,seconds=curve[-1]['seconds'],peak=peak))
            write(folder/'curve.json',curve)
            if pause:
                (path/'pause').unlink()
                raise SystemExit('Paused')
    assert k==steps
    stats={}
    for panel in tests:
        pred=predict(m,bank,sets[panel])
        stats[panel]=summary(pred)
        store(folder/(panel+'.pt'),pred)
        if a=='join':
            store(folder/(panel+'-cut.pt'),predict(m,bank,sets[panel],'marginal'))
    result=dict(seed=s,arm=a,step=k,checkpoint=sha(ck),order=digest,examples=idx.numel(),train_input=read(BR/'sample.json')['records'][d]['tokens']*cfg['epochs'],params=sum(q.numel() for q in m.parameters()),peak=peak,seconds=curve[-1]['seconds'],metrics=stats)
    write(folder/'done.json',result)
    print(name,round(result['seconds'],2),'s',round(curve[-1]['loss'],3),[x['both'] for x in stats.values()],flush=True)

def load():
    validate()
    m=read(BR/'cache.json')
    assert m['source']==sha(source) and m['cache']==sha(BD/'data.pt') and m['plan']==sha(C/'transfer.md')
    assert m['code']==sha(P/'src/transfer_data.py') and m['sample']==sha(BR/'sample.json')
    for k,v in read(BR/'sample.json')['records'].items():assert v['sha']==sha(BD/(k+'.jsonl'))
    x=torch.load(BD/'data.pt',map_location='cpu',weights_only=True)
    return x['bank'].cuda(),{p:[a.cuda() for a in pack] for p,pack in x['sets'].items()}
def main():
    bank,sets=load()
    for j,s in enumerate(cfg['seeds']):
        for a in cfg['arms'][j:]+cfg['arms'][:j]:
            for d in diets[::1 if j!=1 else -1]:
                runone(a,s,bank,sets,d)
                gc.collect()
                torch.cuda.empty_cache()
if __name__=='__main__':main()
