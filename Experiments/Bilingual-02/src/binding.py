import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base import *
import torch,time,math
from torch import nn
from torch.nn import functional as F
import numpy as np
from model import build_model
from learn import store
from tasks import bind,cfg,tok
from collections import Counter
digits=[tok.encode(str(j)).ids[0] for j in range(4)]
class Bound(nn.Module):
    def __init__(self,state,arm):
        super().__init__()
        self.model=build_model(state['model_cfg'])
        self.model.load_state_dict(state['model'])
        self.arm=arm
        self.register_buffer('numbers',torch.tensor(digits))
        if arm!='gpt':
            for name in ['Q','K','W']:
                setattr(self,name,nn.Linear(512,cfg['dim'],bias=False))
    def forward(self,ids,cast,start,last):
        rows=torch.arange(len(ids),device=ids.device)
        index=torch.arange(ids.shape[1],device=ids.device)
        m=self.model
        e=m.token(ids)
        h=e+m.position(index)
        for block in m.blocks: h=block(h)
        h=m.final_norm(h)
        final=h[rows,last]
        base=F.linear(final,m.token(self.numbers)).float()
        if self.arm=='gpt': return base
        mask=(index[None,:]>=start[:,None]) & (index[None,:]<=last[:,None])
        a=(self.K(h)*self.Q(final)[:,None,:]).sum(-1).float()/math.sqrt(cfg['dim'])
        a=a.masked_fill(~mask,-torch.inf).softmax(1)
        if self.arm=='umi': c=e[rows[:,None,None],cast]
        else: c=m.position(cast)
        compare=F.normalize(self.W(c.mean(2)).float(),dim=-1)
        values=F.normalize(self.W(e).float(),dim=-1)
        pointer=(a[:,:,None]*values).sum(1)
        return base+cfg['scale']*(compare*pointer[:,None,:]).sum(-1)
def digest_input():
    t=read(REP/'tasks.json')
    for p,meta in t['meta'].items():
        assert sha(bind/(p+'.jsonl'))==meta['sha']
    assert t['cfg']==sha(CFG/'binding.json') and t['protocol']==sha(CFG/'binding.md')
    assert t['names']==sha(REP/'names.json') and t['generator']==sha(P/'src/tasks.py')
    assert digits==[20,21,22,23]
def packed(panel):
    rows=list(lines(bind/(panel+'.jsonl')))
    length=8*math.ceil(max(len(r['ids']) for r in rows)/8)
    ids=[r['ids']+[0]*(length-len(r['ids'])) for r in rows]
    t=lambda a:torch.tensor(a,device='cuda')
    return (t(ids),t([r['cast'] for r in rows]),t([r['start'] for r in rows]),t([len(r['ids'])-1 for r in rows]),t([r['label'] for r in rows]))
def metrics(logits,gold):
    p=logits.softmax(-1)
    good=(p.argmax(-1)==gold).view(-1,2)
    probs=p.max(-1).values
    ece=0.
    for k in range(10):
        use=(probs*10).long().clamp(max=9)==k
        if use.any(): ece+=float(((good.flatten().float()-probs)*use).sum().abs()/len(gold))
    return dict(n=len(gold),correct=int(good.sum()),both=int(good.all(1).sum()),accuracy=float(good.float().mean()),pair=float(good.all(1).float().mean()),nll=float(F.cross_entropy(logits,gold)),brier=float((p-F.one_hot(gold,4)).square().sum(-1).mean()),ece=ece)
@torch.inference_mode()
def assess(model,pack,save=None):
    model.eval()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        logits=torch.cat([model(*[a[s:s+64] for a in pack[:-1]]) for s in range(0,len(pack[0]),64)]).cpu()
    gold=pack[-1].cpu()
    model.train()
    if save:
        write(save,dict(probabilities=logits.softmax(-1).tolist(),y=gold.tolist(),pred=logits.argmax(-1).tolist()))
    return metrics(logits,gold)
def one(arm,seed,initial,tr,va,tests):
    name=f'bind-{arm}-{seed}'
    path=MOD/name
    log=LOG/name
    path.mkdir(exist_ok=True)
    log.mkdir(exist_ok=True)
    ident=dict(arm=arm,seed=seed,initial=read(REP/'selection.json')['sha'],data=sha(REP/'tasks.json'),code=sha(Path(__file__)),cfg=cfg)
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
    g=np.random.default_rng(seed)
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
    record=dict(seed=seed,arm=arm,params=count,seconds=elapsed,allocated=allocated,steps=cfg['steps'],order=order_sha,
        inputs=inputs,labels=b*cfg['steps'],padded=tr[0].shape[1]*b*cfg['steps'],input_rate=inputs/elapsed,
        metrics=scores,resume=sha(path/'resume.pt'))
    write(log/'done.json',record)
    print(name,round(elapsed,1),count,'pairs out of 192',[v['both'] for v in scores.values()],flush=True)
def main():
    sel=read(REP/'selection.json')
    if not sel['gate']: raise RuntimeError('Pending numerical stability')
    digest_input()
    src=MOD/sel['selected']/'best.pt'
    assert sha(src)==sel['sha']
    initial=torch.load(src,map_location='cpu',weights_only=True)
    torch.set_num_threads(3)
    tr=packed('train')
    va=packed('val')
    tests={k:packed(k) for k in cfg['panels']}
    for j,seed in enumerate(cfg['seeds']):
        for arm in cfg['arms'][j:]+cfg['arms'][:j]:
            one(arm,seed,initial,tr,va,tests)
if __name__=='__main__': main()
