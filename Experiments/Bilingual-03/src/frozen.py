import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from mentions import c,Reader,tensorize
from run import validate
from scoring import metrics as lm_metrics
from probes import report,collect
from verify import replay,examine
import gc
def load_head(m,ck):
    m.query.load_state_dict(ck['query'])
    m.keys.load_state_dict(ck['keys'])
def fit(state,arm,seed,tr,va,tests):
    label=f'{arm}-{seed}'
    out=LOG/'frozen'/label
    dest=MOD/'frozen'/label
    for d in [out,dest]:d.mkdir(exist_ok=True,parents=True)
    start_id=read(LOG/f'direction-{arm}-{seed}'/'run.json')
    uid=dict(seed=seed,arm=arm,initial=sha(source),parent=start_id,code=sha(Path(__file__)),protocol=sha(CFG/'frozen.md'))
    if (out/'run.json').exists(): assert read(out/'run.json')==uid
    else: write(out/'run.json',uid)
    path=dest/'resume.pt'
    torch.manual_seed(seed)
    m=Reader(state,arm).cuda()
    m.model.requires_grad_(False)
    head=list(m.keys.parameters())+list(m.query.parameters())
    opt=torch.optim.AdamW(head,lr=c['extra'],betas=(.9,.95),weight_decay=.03,fused=True)
    g=np.random.default_rng(seed)
    idx=np.concatenate([g.permutation(len(tr[0])) for _ in range(2)]).reshape(-1,c['batch'])
    order=hashlib.sha256(idx.tobytes()).hexdigest()
    assert order==read(LOG/f'direction-{arm}-{seed}'/'done.json')['order']
    idx=torch.tensor(idx,device='cuda')
    step=0
    elapsed=0.
    peak=0
    curve=[]
    if path.exists():
        ck=torch.load(path,weights_only=True,map_location='cpu')
        assert ck['uid']==uid
        step,elapsed,curve,peak=ck['step'],ck['seconds'],ck['curve'],ck['peak']
        opt.load_state_dict(ck['opt'])
        load_head(m,ck)
        torch.set_rng_state(ck['rng'])
        torch.cuda.set_rng_state(ck['cuda'])
    append(out/'sessions.jsonl',dict(step=step,wall=time.time()))
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t=time.perf_counter()
    if not step:
        curve=[dict(step=0,val=assess(m,va))]
        parent_start=read(LOG/f'direction-{arm}-{seed}'/'curve.json')[0]['val']
        assert curve[0]['val']==parent_start
    loss_list=[]
    for j in range(step+1,c['steps']+1):
        ratio=min(1,j/c['warm'])*(.2+.8*(1+math.cos(math.pi*j/c['steps']))/2)
        opt.param_groups[0]['lr']=c['extra']*ratio
        b=[a.index_select(0,idx[j-1]) for a in tr]
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss=F.cross_entropy(m(*b[:-1]),b[-1])
        loss.backward()
        nn.utils.clip_grad_norm_(head,1.,error_if_nonfinite=True)
        opt.step()
        loss_list.append(float(loss.detach()))
        pause=(dest/'pause').exists()
        if j%c['save']==0 or pause or j==c['steps']:
            vals=assess(m,va)
            curve.append(dict(step=j,loss=sum(loss_list)/len(loss_list),val=vals,seconds=elapsed+time.perf_counter()-t))
            loss_list=[]
            peak=max(peak,int(torch.cuda.max_memory_allocated()//1048576))
            store(path,dict(uid=uid,query=m.query.state_dict(),keys=m.keys.state_dict(),opt=opt.state_dict(),
                step=j,curve=curve,seconds=curve[-1]['seconds'],peak=peak,rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state()))
            write(out/'curve.json',curve)
            if pause:
                (dest/'pause').unlink()
                raise SystemExit('Paused')
    assert all(torch.equal(p.cpu(),state['model'][k]) for k,p in m.model.state_dict().items())
    ck=torch.load(path,weights_only=True,map_location='cpu')
    assert ck['step']==512 and len(ck['opt']['state'])==2
    assert all(int(q['step'])==512 for q in ck['opt']['state'].values())
    opt.load_state_dict(ck['opt'])
    torch.cuda.synchronize()
    dur=elapsed+time.perf_counter()-t if step<512 else elapsed
    raw={p:assess(m,b,out/(p+'.json')) for p,b in tests.items()}
    fresh=Reader(state,arm).cuda()
    load_head(fresh,ck)
    for p,pack in tests.items():
        examine(out/(p+'.json'),pack[-1].cpu().numpy(),raw[p],replay(fresh,pack))
    d=dict(name=label,order=order,inputs=int((tr[-2][idx]+1).sum()),labels=idx.numel(),steps=512,metrics=raw,seconds=dur,
        peak=peak,sha=sha(path),updated=sum(x.numel() for x in head),backbone_equal=True,checked=True)
    assert d['inputs']==1136724 and d['updated']==262144
    write(out/'done.json',d)
    print(label,round(dur,1),[q['both'] for q in raw.values()],flush=True)
    if arm=='join' and seed==17:
        val=lm_metrics(fresh.model)
        assert read(REP/'free.json')['results']['mix']['val']==val
        output=report(fresh.model,collect())
        assert output==read(LOG/'free/mix.json')
        write(out/'unchanged.json',dict(val=val,identical_generations=len(output)))
    return d
def main():
    validate()
    state=load_state()
    tr=tensorize('direction')
    va=tensorize('val')
    tests={p:tensorize(p) for p in c['panels']}
    rows=[]
    for j,s in enumerate(c['seeds']):
        for arm in c['arms'][j:]+c['arms'][:j]:
            rows.append(fit(state,arm,s,tr,va,tests))
            gc.collect()
            torch.cuda.empty_cache()
    avg={a:[sum(r['metrics'][p]['both'] for r in rows if r['name'].startswith(a+'-'))/480 for p in c['panels']] for a in c['arms']}
    print(avg)
    assert read(REP/'previous.json')==snapshot()
    write(REP/'frozen.json',dict(means=avg,runs=rows,original_files_unchanged=True))
if __name__=='__main__':main()
