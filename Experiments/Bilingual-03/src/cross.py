import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
# Adapted from Bilingual-02/src/binding.py one(). The second seed controls order only.
cfg=old.cfg
Bound=old.Bound
def one(arm,seed,order_seed,initial,tr,va,tests):
    name=f'cross-{seed}-{order_seed}'
    path=MOD/name
    log=LOG/name
    path.mkdir(exist_ok=True)
    log.mkdir(exist_ok=True)
    ident=dict(arm=arm,seed=seed,order_seed=order_seed,protocol=sha(CFG/'cross.md'),initial=read(OLD/'Reports'/'selection.json')['sha'],data=sha(OLD/'Reports'/'tasks.json'),code=sha(Path(__file__)),cfg=cfg)
    if (log/'run.json').exists(): assert read(log/'run.json')==ident
    else: write(log/'run.json',ident)
    if (log/'done.json').exists():
        assert sha(path/'resume.pt')==read(log/'done.json')['resume']
        return
    torch.manual_seed(seed)
    model=Bound(initial,arm).cuda()
    count=sum(p.numel() for p in model.parameters())
    params=[dict(params=list(model.model.parameters()),lr=cfg['lr'],scale=cfg['lr'])]
    if arm!='gpt':
        params.append(dict(params=[p for k,p in model.named_parameters() if not k.startswith('model.')],lr=cfg['extra_lr'],scale=cfg['extra_lr']))
    opt=torch.optim.AdamW(params,weight_decay=cfg['decay'],betas=(.9,.95),fused=True)
    b=cfg['batch']
    g=np.random.default_rng(order_seed)
    order=np.concatenate([g.permutation(len(tr[0])) for _ in range(math.ceil(b*cfg['steps']/len(tr[0])))])[:b*cfg['steps']].reshape(-1,b)
    order_sha=hashlib.sha256(order.tobytes()).hexdigest()
    order=torch.tensor(order,device='cuda')
    past=0.
    start=0
    curve=[]
    if (path/'resume.pt').exists():
        state=torch.load(path/'resume.pt',map_location='cpu',weights_only=True)
        assert ident==state['ident']
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        curve,start,past=state['curve'],state['step'],state['seconds']
        torch.set_rng_state(state['rng'])
        torch.cuda.set_rng_state(state['cuda_rng'])
        del state
    append(log/'sessions.jsonl',dict(start=start,wall=time.time()))
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t=time.perf_counter()
    losses=[]
    if start==0: curve.append(dict(step=0,validation=assess(model,va)))
    for k in range(start+1,cfg['steps']+1):
        ratio=min(1,k/24)*(.2+.8*(1+math.cos(math.pi*k/cfg['steps']))/2)
        for p in opt.param_groups: p['lr']=p['scale']*ratio
        batch=[v.index_select(0,order[k-1]) for v in tr]
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=model(*batch[:-1])
            loss=F.cross_entropy(logits,batch[-1])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
        pause=(path/'pause').exists()
        if k%cfg['interval']==0 or k==cfg['steps'] or pause:
            val=assess(model,va)
            curve.append(dict(step=k,training=sum(losses)/len(losses),validation=val,seconds=past+time.perf_counter()-t))
            losses=[]
            store(path/'resume.pt',dict(model=model.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),step=k,ident=ident,curve=curve,seconds=past+time.perf_counter()-t))
            write(log/'curve.json',curve)
            if pause:
                (path/'pause').unlink()
                raise SystemExit('Paused')
    torch.cuda.synchronize()
    elapsed=past+time.perf_counter()-t
    allocated=torch.cuda.max_memory_allocated()//1048576
    inputs=int((tr[3][order]+1).sum())
    scores={panel:assess(model,pack,log/(panel+'.json')) for panel,pack in tests.items()}
    record=dict(seed=seed,order_seed=order_seed,arm=arm,params=count,seconds=elapsed,allocated=allocated,steps=cfg['steps'],order=order_sha,
        inputs=inputs,labels=b*cfg['steps'],padded=tr[0].shape[1]*b*cfg['steps'],input_rate=inputs/elapsed,
        metrics=scores,resume=sha(path/'resume.pt'))
    write(log/'done.json',record)
    print(name,round(elapsed,1),count,'pairs out of 192',[v['both'] for v in scores.values()],flush=True)

if __name__=='__main__':
    if not (REP/'previous.json').exists(): write(REP/'previous.json',snapshot())
    init=load_state()
    tr,va=packed('train'),packed('val')
    panels={p:packed(p) for p in cfg['panels']}
    for a,b in [(73,73),(17,17),(41,41),(73,17),(17,73),(41,17),(17,41),(41,73),(73,41)]:
        one('umi',a,b,init,tr,va,panels)
        import gc
        gc.collect()
        torch.cuda.empty_cache()
