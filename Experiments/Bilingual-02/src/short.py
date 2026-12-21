import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base import *
from scoring import metrics,objective,dialog,summary
from pairs import SFT
from learn import torch,build_model,optimizer_for,cosine,store,F
import time,numpy as np
from collections import Counter
cfg=read(CFG/'short.json')
path=MOD/'short'
log=LOG/'short'
def dev_score(rows):
    v=[r for r in rows if r['hit'] is not None]
    assert len(v)==10
    s=summary(rows)
    return sum(r['hit'] and r['end'] and r['repeat4']<.10 for r in v)/len(v)+.25*s['end']-s['repeat4']
def train():
    sel=read(REP/'selection.json')
    src=MOD/sel['selected']/'best.pt'
    assert sha(src)==sel['sha']
    torch.set_num_threads(3)
    torch.manual_seed(cfg['seed'])
    log.mkdir(exist_ok=True)
    path.mkdir(exist_ok=True)
    data=SFT(cfg)
    counts=Counter()
    pool=[]
    for i,r in enumerate(data.rows):
        if len(r['ids'])-r['start']>cfg['limit'] or len(r['ids'])>141: continue
        srcname=r['src']
        if srcname in ('old_practice','old_tatoeba') and i%7: continue
        if srcname in ('arithmetic','word','old_practice','old_tatoeba'): copies=1
        elif srcname in ('short','old_written'): copies=4
        else: copies=2 if srcname in ('old_oasst','information-seeking') else 1
        pool.extend([i]*copies)
        counts[srcname]+=1
    data.pool=np.asarray(pool)
    ident=dict(cfg=cfg,initial=sel['sha'],data=sha(REP/'curriculum.json'),protocol=sha(CFG/'short.md'),code=sha(Path(__file__)),examples=dict(counts),weighted=len(pool))
    if (log/'run.json').exists(): assert ident==read(log/'run.json')
    else: write(log/'run.json',ident)
    if (log/'done.json').exists(): return
    state=torch.load(src,map_location='cpu',weights_only=True)
    model=build_model(state['model_cfg'])
    model.load_state_dict(state['model'])
    model.cuda()
    opt=optimizer_for(model,cfg['lr'],cfg['decay'])
    curve=[]
    n=raw=slots=0
    elapsed=0.
    start=0
    if (path/'resume.pt').exists():
        r=torch.load(path/'resume.pt',weights_only=True,map_location='cpu')
        assert r['ident']==ident
        opt.load_state_dict(r['optimizer'])
        model.load_state_dict(r['model'])
        torch.set_rng_state(r['rng'])
        torch.cuda.set_rng_state(r['cuda_rng'])
        curve=r['curve']
        n,raw,slots,start,elapsed=r['status']
        del r
    append(log/'sessions.jsonl',dict(start=start,wall=time.time()))
    t=time.perf_counter()
    def weights(k):
        return dict(phase='short',model=model.state_dict(),model_cfg=state['model_cfg'],step=k,tokenizer=state['tokenizer'],source=sel['sha'])
    sums=targets=0
    for k in range(start+1 if curve else 0,cfg['steps']+1):
        if k:
            for g in opt.param_groups: g['lr']=cosine(cfg,k)
            x,y,num,used,replay=data.batch(k-1)
            model.train()
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=F.cross_entropy(model(x).flatten(0,1),y.flatten(),ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            sums+=float(loss.detach())*num
            n+=num
            targets+=num
            raw+=replay
            slots+=used
        pause=(path/'pause').exists()
        if k%cfg['period']==0 or pause:
            val=metrics(model)
            cases=dialog(model)
            entry=dict(step=k,loss=sums/targets if k else None,val=val,score=objective(val,'qa'),dev=summary(cases),quality=dev_score(cases),trained=n,inputs=slots,seconds=elapsed+time.perf_counter()-t)
            curve.append(entry)
            write(log/'curve.json',curve)
            write(log/f'dev-{k:05}.json',cases)
            print('Short',k,round(entry['score'],4),round(entry['quality'],3))
            targets=sums=0
            if k:
                if k%cfg['period']==0:
                    store(path/f'val-{k:05}.pt',weights(k))
                store(path/'resume.pt',dict(ident=ident,model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),status=(n,raw,slots,k,elapsed+time.perf_counter()-t),curve=curve))
                if pause:
                    (path/'pause').unlink()
                    raise SystemExit('Short stage paused')
    candidates=[r for r in curve[1:] if r['step']%cfg['period']==0]
    safe=[r for r in candidates if r['score']<=curve[0]['score']+cfg['guard']]
    best=max(safe or candidates,key=lambda r:r['quality'])
    promote=bool(safe and best['quality']>=curve[0]['quality']+cfg['improve'])
    shutil.copyfile(path/f"val-{best['step']:05}.pt",path/'best.pt')
    seconds=elapsed+time.perf_counter()-t
    info=dict(beststep=best['step'],steps=cfg['steps'],promote=promote,weights_sha256=sha(path/'best.pt'),resume_sha256=sha(path/'resume.pt'),targets_s=n/seconds,trained=n,replayed=raw,inputs=slots,elapsed_s=seconds,peak=torch.cuda.max_memory_allocated()//1048576)
    write(log/'done.json',info)
    write(REP/'serving.json',dict(selected='short',sha=info['weights_sha256']) if promote else dict(selected=sel['selected'],sha=sel['sha']))
    print('SHORT',info)
def final():
    from assess import answerbank
    bank=answerbank()
    state=torch.load(path/'best.pt',map_location='cpu',weights_only=True)
    model=build_model(state['model_cfg'])
    model.load_state_dict(state['model'])
    model.cuda().eval()
    report=dict(sha=sha(path/'best.pt'),step=state['step'],metrics=metrics(model,'test',True))
    for mode,temp in [('greedy',0.),('sample',.50)]:
        cases=dialog(model,'heldout',temp)
        for row in cases:
            n=norm(row['text'])
            row['match']=sorted(bank.get(n,[])) if n else []
        report[mode]=dict(summary=summary(cases),exact_matches=sum(bool(r['match']) for r in cases),cases=cases)
    write(REP/'short-evaluation.json',report)
if __name__=='__main__':
    if '--wait' in sys.argv:
        for _ in range(300):
            if (LOG/'finished').exists(): break
            time.sleep(3)
        else: raise TimeoutError('Finish main branches first')
    train()
    final()
