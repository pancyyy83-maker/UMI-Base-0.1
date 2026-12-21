import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base import *
from scoring import metrics,dialog,summary,objective
from model import build_model,optimizer_for
from streams import WindowDeck
from torch.nn import functional as F
import numpy as np
import math,torch,time,argparse
class Deck:
    def __init__(self,c):
        assert sum(c['mixture'].values())==c['batch']
        self.rows=[WindowDeck((OLD if name.endswith('_train') else P)/'Data/tokens'/f'{name}.bin',256,count,c['seed']+i) for i,(name,count) in enumerate(c['mixture'].items())]
    def batch(self,step):
        a=np.concatenate([d.get(step)[0] for d in self.rows]).astype('int64')
        t=torch.from_numpy(a).to('cuda')
        return t[:,:-1],t[:,1:],t.shape[0]*256,t.shape[0]*256,0
def store(path,obj):
    tmp=path.with_suffix('.pending')
    torch.save(obj,tmp)
    tmp.replace(path)
def cosine(c,k):
    if k<=c['warm']: return c['lr']*k/c['warm']
    t=(k-c['warm'])/(c['steps']-c['warm'])
    return c['minimum']+(c['lr']-c['minimum'])*(1+math.cos(t*math.pi))/2
def require_inputs(stage):
    for name,h in read(REP/'frozen.json').items():
        if name.endswith(('.md','.txt','.json')): assert sha(CFG/name)==h,name
    for name,h in read(REP/'data.json')['files'].items():
        assert sha(P/name)==h,name
    for name,h in read(REP/'before.json').items():
        if name.startswith(('Data/tokens/','Data/sft/','src/','Models/pretrain/best','Models/sft/best')): assert sha(OLD/name)==h,name
    if stage!='continue':
        assert sha(MOD/'continue/best.pt')==read(LOG/'continue/done.json')['weights_sha256']
def run(stage,stop=None):
    c=read(CFG/(stage+'.json'))
    assert stage==c['name']
    path=MOD/stage
    log=LOG/stage
    for d in (path,log): d.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    torch.manual_seed(c['seed'])
    assert torch.cuda.is_available()
    require_inputs(stage)
    src=['learn','base','scoring']+([] if stage=='continue' else ['pairs'])
    identity=dict(cfg=c,inputs=sha(REP/'data.json'),origin=sha(P/c['start']),code={n:sha(P/'src'/(n+'.py')) for n in src},gpu=torch.cuda.get_device_name(),torch=str(torch.__version__))
    if stage!='continue': identity['curriculum']=sha(REP/'curriculum.json')
    if (log/'run.json').exists():
        if identity!=read(log/'run.json'): raise ValueError('Changed run')
    else: write(log/'run.json',identity)
    if (log/'done.json').exists():
        assert sha(path/'best.pt')==read(log/'done.json')['weights_sha256']
        print('Complete',stage)
        return
    state=torch.load(P/c['start'],map_location='cpu',weights_only=True)
    cfg=state['model_cfg']
    assert state['tokenizer']==sha(DATA/'tokens/tokenizer.json')
    model=build_model(cfg)
    model.load_state_dict(state['model'])
    model.cuda()
    assert sum(t.numel() for t in model.parameters())==31605760
    opt=optimizer_for(model,c['lr'],c['decay'])
    if stage=='continue': data=Deck(c)
    else:
        from pairs import SFT
        data=SFT(c)
    resume=path/'resume.pt'
    step0=last=beststep=total=slots=raw=0
    elapsed=0.
    best=1e9
    trajectory=[]
    if resume.exists():
        r=torch.load(resume,map_location='cpu',weights_only=True)
        assert r['identity']==identity
        model.load_state_dict(r['model'])
        opt.load_state_dict(r['optimizer'])
        torch.set_rng_state(r['rng'])
        torch.cuda.set_rng_state(r['cuda_rng'])
        step0=last=r['step']
        elapsed,total,slots,raw,best,beststep,trajectory=r['record']
        del r
    print('Start',stage,'at',step0,identity['origin'][:16])
    start=time.perf_counter()
    time_at=lambda:elapsed+time.perf_counter()-start
    append(log/'sessions.jsonl',dict(start=step0,wall=time.time(),total=total,elapsed=elapsed))
    bestpath=path/'best.pt'
    def weights(k):
        return dict(model=model.state_dict(),model_cfg=cfg,tokenizer=state['tokenizer'],phase=stage,step=k,seed=c['seed'],source=identity['origin'])
    loss_total=0.
    n_targets=0
    for k in range(step0 if not resume.exists() else step0+1,c['steps']+1):
        if k:
            x,y,num,inputs,replace=data.batch(k-1)
            lr=cosine(c,k)
            for g in opt.param_groups: g['lr']=lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=model(x)
                loss=F.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=-100)
            loss.backward()
            del logits
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
            opt.step()
            total+=num
            n_targets+=num
            slots+=inputs
            raw+=replace
            loss_total+=float(loss.detach())*num
        ev=k%c['period']==0 or k==c['steps']
        pause=k==stop or (path/'pause').exists()
        save=k>0 and (ev or pause or k%c['save']==0)
        if k%50 and not (ev or save): continue
        row=dict(step=k,trained=total,inputs=slots,replayed=raw,lr=lr if k else 0,loss=loss_total/n_targets if k else None,window=n_targets,grad=float(norm) if k else None)
        loss_total=n_targets=0
        if ev:
            val=metrics(model)
            samples=dialog(model)
            score=objective(val,stage)
            row.update(val=val,dev=summary(samples),score=score)
            write(log/f'dev-{k:05}.json',samples)
            if k and score<best:
                best,beststep=score,k
                store(path/f'val-{k:05}.pt',weights(k))
            model.train()
        torch.cuda.synchronize()
        row.update(sec=time_at(),allocated=torch.cuda.max_memory_allocated()//1048576,reserved=torch.cuda.max_memory_reserved()//1048576)
        trajectory.append(row)
        if save:
            store(resume,dict(identity=identity,step=k,model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),record=(time_at(),total,slots,raw,best,beststep,trajectory)))
            last=k
        row.update(sec=time_at(),targets_s=total/max(time_at(),.001))
        write(log/'curve.json',trajectory)
        if ev or save or k%250==0: print(stage,k,round(row['sec'],1),round(row['targets_s']),round(row.get('score',0),4),beststep)
        if pause and k<c['steps']:
            if (path/'pause').exists(): (path/'pause').unlink()
            print('Checkpoint paused',k)
            return
    store(path/'last.pt',weights(c['steps']))
    shutil.copyfile(path/f'val-{beststep:05}.pt',bestpath)
    wall=time_at()
    out=dict(steps=c['steps'],best=best,beststep=beststep,trained=total,inputs=slots,replayed=raw,elapsed_s=wall,targets_s=total/wall,weights_sha256=sha(bestpath),last_sha256=sha(path/'last.pt'),resume_sha256=sha(resume))
    write(log/'done.json',out)
    print(stage,'DONE',out)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['continue','pure','mix'])
    p.add_argument('--stop',type=int)
    a=p.parse_args()
    run(a.stage,a.stop)
