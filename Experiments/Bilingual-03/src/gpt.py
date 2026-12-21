import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from mentions import c,tensorize
# Additional matched ordinary GPT control. Same loop as run.py, forward = 02 GPT.
class GPT(old.Bound):
    def forward(self,ids,loc,member,source,rel,last):
        return super().forward(ids,None,None,last)
import gc
def validate():
    inp=read(REP/'inputs.json')
    audit=read(REP/'audit.json')
    assert audit['inputs']==sha(REP/'inputs.json') and audit['reader']==sha(P/'src/mentions.py')
    assert inp['config']==sha(CFG/'plan.json') and inp['protocol']==sha(CFG/'plan.md')
    for p,v in audit['records'].items():
        assert v['file']==sha(DATA/(p+'.npz')) and inp['splits'][p]['sha']==sha(DATA/(p+'.jsonl'))
def runone(initial,arm,seed,diet,train,val,tests):
    name=f'{diet}-{arm}-{seed}'
    folder=LOG/name
    folder.mkdir(exist_ok=True)
    path=MOD/name
    path.mkdir(exist_ok=True)
    iden=dict(arm=arm,seed=seed,diet=diet,config=c,initial=sha(source),audit=sha(REP/'audit.json'),trainer=sha(Path(__file__)),common=sha(P/'src/common.py'))
    if (folder/'run.json').exists(): assert iden==read(folder/'run.json')
    else: write(folder/'run.json',iden)
    checkpoint=path/'resume.pt'
    if (folder/'done.json').exists():
        assert sha(checkpoint)==read(folder/'done.json')['sha']
        return
    torch.manual_seed(seed)
    assert arm=="gpt" and diet=="direction"
    m=GPT(initial,arm).cuda()
    opt=torch.optim.AdamW([dict(params=list(m.model.parameters()),peak=c['lr'])],lr=c['lr'],betas=(.9,.95),weight_decay=.03,fused=True)
    b=c['batch']
    gen=np.random.default_rng(seed)
    indices=np.concatenate([gen.permutation(len(train[0])) for _ in range(2)]).reshape(-1,b)
    order=hashlib.sha256(indices.tobytes()).hexdigest()
    assert order==read(OLD/'Logs'/f'bind-umi-{seed}'/'done.json')['order']
    indices=torch.tensor(indices,device='cuda')
    start=0
    past=0.
    curve=[]
    if checkpoint.exists():
        st=torch.load(checkpoint,map_location='cpu',weights_only=True)
        assert st['id']==iden
        m.load_state_dict(st['model'])
        opt.load_state_dict(st['opt'])
        torch.set_rng_state(st['rng'])
        torch.cuda.set_rng_state(st['cuda'])
        start,past,curve=st['step'],st['seconds'],st['curve']
        del st
    append(folder/'sessions.jsonl',dict(step=start,wall=time.time()))
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t=time.perf_counter()
    if not start: curve.append(dict(step=0,val=assess(m,val)))
    losses=[]
    k=start
    for k in range(start+1,c['steps']+1):
        ratio=min(1,k/c['warm'])*(.2+.8*(1+math.cos(math.pi*k/c['steps']))/2)
        for group in opt.param_groups: group['lr']=group['peak']*ratio
        batch=[x.index_select(0,indices[k-1]) for x in train]
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=m(*batch[:-1])
            loss=F.cross_entropy(logits,batch[-1])
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
        pause=(path/'pause').exists()
        if pause or k%c['save']==0 or k==c['steps']:
            v=assess(m,val)
            curve.append(dict(step=k,loss=sum(losses)/len(losses),val=v,seconds=past+time.perf_counter()-t))
            losses=[]
            store(checkpoint,dict(id=iden,step=k,model=m.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),curve=curve,seconds=past+time.perf_counter()-t))
            write(folder/'curve.json',curve)
            if pause:
                (path/'pause').unlink()
                raise SystemExit('Paused on request')
    torch.cuda.synchronize()
    elapsed=past+time.perf_counter()-t
    mem=torch.cuda.max_memory_allocated()//1048576
    raw={p:assess(m,pack,folder/(p+'.json')) for p,pack in tests.items()}
    trials=int((train[-2][indices]+1).sum())
    write(folder/'done.json',dict(seconds=elapsed,peak_mib=mem,params=sum(p.numel() for p in m.parameters()),steps=k,order=order,inputs=trials,padded=indices.numel()*train[0].shape[1],labels=indices.numel(),metrics=raw,sha=sha(checkpoint)))
    print(name,round(elapsed,2),[r['both'] for r in raw.values()],flush=True)
def main():
    validate()
    state=load_state()
    train=tensorize('direction')
    val=tensorize('val')
    tests={p:tensorize(p) for p in c['panels']}
    for seed in c['seeds']:
        runone(state,'gpt',seed,'direction',train,val,tests)
        gc.collect()
        torch.cuda.empty_cache()
if __name__=='__main__':main()
