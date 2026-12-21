import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base5 import *
from joint5 import build,objective
from train5 import id_for as primary_id
J=P/'Joint'
M=J/'Models';L=J/'Logs'
for f in [M,L]:f.mkdir(exist_ok=True,parents=True)
from encode5 import load_data
import gc
def id_for(a,s):
    smoke=read(R/'smoke.json')
    assert smoke['events']==sha(P/'src/events.py') and smoke['features']==sha(R/'features.json')
    return dict(primary=primary_id(a,s),prior=sha(C/'joint.md'),joint=sha(P/'src/joint5.py'),program=sha(Path(__file__)),arm=a,seed=s,cfg=cfg,features=sha(R/'features.json'),source=sha(source),code={name:sha(P/'src'/(name+'.py')) for name in ['base5','events','train5','encode5']},old=sha(FOUR/'src/reader.py'))
def choose_order(s):
    gen=np.random.default_rng(s)
    w=np.concatenate([gen.permutation(cfg['train_worlds']) for _ in range(cfg['epochs'])]).reshape(-1,cfg['batch']//4)
    return torch.from_numpy(w).cuda(),hashlib.sha256(w.tobytes()).hexdigest()
def optimizer(m):
    return torch.optim.AdamW(m.parameters(),lr=cfg['lr'],betas=(.9,.95),weight_decay=.03,fused=True)
@torch.inference_mode()
def predict(m,bank,pack):
    m.eval()
    out=[]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for i in range(0,len(pack[0]),64):
            y=m(bank,[a[i:i+64] for a in pack[:-1]])
            out.append([v for v in y if v is not None])
    res=[torch.cat(row).float().cpu() for row in zip(*out)]
    m.train()
    return res
def scores(out,y):
    y=y.long().cpu()
    p=out[0]
    assert torch.isfinite(p).all() and torch.allclose(p.sum(-1),torch.ones_like(p[:,0]),atol=1.e-5)
    return dict(accuracy=float((p.argmax(1)==y).float().mean()),nll=float(F.nll_loss(p.clamp_min(1.e-30).log(),y)))
def run_one(a,s,data):
    bank,sets,align,rev=data
    name=f'{a}-{s}'
    log=L/name
    md=M/name
    for d in [log,md]:d.mkdir(exist_ok=True)
    uid=id_for(a,s)
    if (log/'run.json').exists():assert read(log/'run.json')==uid
    else:write(log/'run.json',uid)
    ck=md/'resume.pt'
    if (log/'done.json').exists():
        assert sha(ck)==read(log/'done.json')['checkpoint']
        return
    m=build(a,s)
    opt=optimizer(m)
    order,digest=choose_order(s)
    assert digest==read(P/'Logs'/name/'done.json')['order']
    idx=(order[:,:,None]*4+torch.arange(4,device='cuda')).reshape(len(order),-1)
    n=len(idx)
    start=0; peak=0; past=0.
    curve=[]
    if ck.exists():
        record=torch.load(ck,map_location='cpu',weights_only=True)
        assert record['id']==uid and record['order']==digest
        m.load_state_dict(record['model'])
        opt.load_state_dict(record['opt'])
        torch.set_rng_state(record['rng'])
        torch.cuda.set_rng_state(record['cuda'])
        curve=record['curve']
        start,peak,past=record['step'],record['peak'],record['seconds']
        del record
    append(log/'session.jsonl',dict(from_step=start,time=time.time()))
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    stamp=time.perf_counter()
    labels=sets['val'][-1]
    if start==0:curve.append(dict(step=0,val=scores(predict(m,bank,sets['val']),labels)))
    losses=[];nlls=[]
    for k in range(start+1,n+1):
        opt.param_groups[0]['lr']=lr=cfg['lr']*min(k/cfg['warm'],1)*(.15+.85*(1+math.cos(math.pi*k/n))/2)
        batch=[t.index_select(0,idx[k-1]) for t in sets['train']]
        ix=order[k-1]
        pairs=align.index_select(0,ix)
        changed=rev.index_select(0,ix)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            prediction=m(bank,batch[:-1])
            loss,supervised=objective(a,prediction,batch[-1],pairs,changed)
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
        nlls.append(float(supervised))
        pause=(md/'pause').exists()
        if k%cfg['save']==0 or k==n or pause:
            metrics=scores(predict(m,bank,sets['val']),labels)
            elapsed=past+time.perf_counter()-stamp
            peak=max(peak,torch.cuda.max_memory_allocated()//1048576)
            curve.append(dict(step=k,lr=lr,loss=sum(losses)/len(losses),train_nll=sum(nlls)/len(nlls),val=metrics,seconds=elapsed))
            losses=[];nlls=[]
            store(ck,dict(step=k,id=uid,curve=curve,order=digest,model=m.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),seconds=elapsed,peak=peak))
            write(log/'curve.json',curve)
            if pause:
                (md/'pause').unlink()
                raise SystemExit('Paused')
    outputs={}
    for p in ['val',*cfg['panels']]:
        result=predict(m,bank,sets[p])
        store(log/(p+'.pt'),result)
        outputs[p]=scores(result,sets[p][-1])
    record=dict(checkpoint=sha(ck),seed=s,arm=a,steps=n,training_answers=idx.numel(),inputs=cfg['epochs']*read(R/'data.json')['splits']['train']['inputs'],order=digest,params=sum(z.numel() for z in m.parameters()),seconds=curve[-1]['seconds'],peak=peak,metrics=outputs)
    write(log/'done.json',record)
    print(name,round(record['seconds'],2),round(curve[-1]['train_nll'],4),[round(outputs[p]['accuracy'],3) for p in outputs],flush=True)
def compare(data):
    import events
    bank,sets,_,_=data
    pack=[t[:32] for t in sets['train']]
    m=build('paired',17)
    base=events.build('paired',17)
    assert all(torch.equal(m.state_dict()[k],v) for k,v in base.state_dict().items())
    m.enforce=False
    with torch.no_grad():
        a=m(bank,pack[:-1])
        b=base(bank,pack[:-1])
        diffs=[float((x-y).abs().max()) for x,y in zip(a,b)]
        assert max(diffs)<1.e-5
    m.enforce=True
    opt=optimizer(m)
    losses=[]
    for j in range(32):
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            ans=m(bank,pack[:-1])
            loss,nll=objective('paired',ans,pack[-1],data[2][:8],data[3][:8])
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        losses.append(float(nll))
    assert losses[-1]<losses[0] and torch.allclose(ans[0].sum(1),torch.ones_like(ans[2]),atol=1.e-5)
    print('product test',diffs,'smoke',losses[0],losses[-1],flush=True)
    write(J/'sanity.json',dict(errors=diffs,train=losses))
def main():
    data=load_data()
    compare(data)
    arms=cfg['arms'][1:]
    for j,s in enumerate(cfg['seeds']):
        for a in arms[j:]+arms[:j]:
            run_one(a,s,data)
            gc.collect()
            torch.cuda.empty_cache()
if __name__=='__main__':main()
