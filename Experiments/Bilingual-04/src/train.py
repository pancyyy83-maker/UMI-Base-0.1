import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from core import *
from reader import instantiate,fromdisk,loss_of
import gc
def validate():
    assert read(R/'audit.json')['data']==sha(R/'data.json')
    data=read(R/'data.json')
    assert data['protocol']==sha(C/'plan.md') and data['config']==sha(C/'plan.json')
    assert data['generator']==sha(P/'src/dataset.py') and read(R/'audit.json')['code']==sha(P/'src/audit.py')
    assert read(R/'smoke.json')['reader']==sha(P/'src/reader.py')
    assert read(R/'smoke.json')['features']==sha(R/'features.json')
def identity(a,s):
    return dict(arm=a,seed=s,config=cfg,base=sha(source),programs={name:sha(P/'src'/(name+'.py')) for name in ['core','reader','train','features']},inputs=sha(R/'features.json'))
@torch.inference_mode()
def predict(m,bank,pack,override=None):
    m.eval()
    out=[]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for j in range(0,len(pack[0]),64):
            out.append(m(bank,[a[j:j+64] for a in pack[:-1]],override))
    ans=[torch.cat(v).float().cpu() for v in zip(*out)]
    m.train()
    return (*ans,pack[-1].long().cpu())
def summary(pred):
    p,f,g,y=pred
    ok=(p.argmax(1)==y).reshape(-1,2)
    assert torch.isfinite(p).all() and torch.allclose(p.sum(-1),torch.ones_like(g),atol=1e-5)
    return dict(n=len(y),correct=int(ok.sum()),both=int(ok.all(1).sum()),nll=float(loss_of(p,y)))
def runone(a,s,bank,sets):
    name=f'{a}-{s}'
    path=M/name
    folder=L/name
    for d in [path,folder]: d.mkdir(exist_ok=True)
    uid=identity(a,s)
    if (folder/'run.json').exists():assert read(folder/'run.json')==uid
    else:write(folder/'run.json',uid)
    ck=path/'resume.pt'
    if (folder/'done.json').exists():
        assert sha(ck)==read(folder/'done.json')['checkpoint']
        return
    m=instantiate(a,s)
    opt=torch.optim.AdamW(m.parameters(),lr=cfg['lr'],betas=(.9,.95),weight_decay=.03,fused=True)
    pack=sets['train']
    rng=np.random.default_rng(s)
    order=np.concatenate([rng.permutation(len(pack[-1])) for _ in range(cfg['epochs'])]).reshape(-1,cfg['batch'])
    digest=hashlib.sha256(order.tobytes()).hexdigest()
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
    for panel in cfg['panels']:
        pred=predict(m,bank,sets[panel])
        stats[panel]=summary(pred)
        store(folder/(panel+'.pt'),pred)
        if a=='join':
            store(folder/(panel+'-cut.pt'),predict(m,bank,sets[panel],'marginal'))
    result=dict(seed=s,arm=a,step=k,checkpoint=sha(ck),order=digest,examples=idx.numel(),train_input=read(R/'features.json')['raw_train_tokens']*cfg['epochs'],params=sum(q.numel() for q in m.parameters()),peak=peak,seconds=curve[-1]['seconds'],metrics=stats)
    write(folder/'done.json',result)
    print(name,round(result['seconds'],2),'s',round(curve[-1]['loss'],3),[x['both'] for x in stats.values()],flush=True)
def main():
    validate()
    bank,sets=fromdisk()
    for j,seed in enumerate(cfg['seeds']):
        for arm in cfg['arms'][j:]+cfg['arms'][:j]:
            runone(arm,seed,bank,sets)
            gc.collect()
            torch.cuda.empty_cache()
if __name__=='__main__':main()
