"""Train the preregistered role-binding controls on the local CUDA GPU."""
import argparse
import contextlib
import datetime as dt
import gc
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import psutil
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from batches import Sampler,encode_records
from round_common import ROOT,make_model,read_json,save_state,sha,tokenizer,weights_hash,write_json


def lr_at(step,cfg,steps):
    if step<=cfg['warmup']:
        return cfg['lr']*step/cfg['warmup']
    phase=(step-cfg['warmup'])/(steps-cfg['warmup'])
    return cfg['min_lr']+.5*(cfg['lr']-cfg['min_lr'])*(1+math.cos(math.pi*phase))


def make_optimizer(model,cfg):
    decay=[p for p in model.parameters() if p.ndim>=2]; other=[p for p in model.parameters() if p.ndim<2]
    return torch.optim.AdamW([{'params':decay,'weight_decay':cfg['weight_decay']},{'params':other,'weight_decay':0.}],
                             lr=cfg['lr'],betas=tuple(cfg['betas']),fused=True)


def train_gradients(model,batch,stats,role_weight,lookup_only,micro):
    x,y,marks=batch
    boosted=stats['lookup_digits'] if lookup_only else stats['role_digits']
    denominator=stats['tokens']+(role_weight-1)*boosted
    metrics=torch.zeros(4,device='cuda')
    for first in range(0,len(x),micro):
        stop=first+micro; flags=marks[first:stop]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=model(x[first:stop]); shape=y[first:stop].shape
            losses=F.cross_entropy(logits.flatten(0,1),y[first:stop].reshape(-1),ignore_index=-100,reduction='none').reshape(shape)
        plain=losses.sum(); role=(losses*(flags==1)).sum(); lookup=(losses*(flags==2)).sum()
        objective=(plain+(role_weight-1)*(lookup if lookup_only else role))/denominator
        objective.backward()
        metrics+=torch.stack([plain,role,lookup,objective]).detach()
    return metrics


def update(model,opt,batch,stats,role_weight,lookup_only,micro,lr,clip):
    model.train(); batch=tuple(t.to('cuda') for t in batch)
    for group in opt.param_groups:
        group['lr']=lr
    while True:
        opt.zero_grad(set_to_none=True)
        try:
            metrics=train_gradients(model,batch,stats,role_weight,lookup_only,micro)
            break
        except torch.OutOfMemoryError:
            if micro==1:
                raise
            micro=max(1,micro//2)
        opt.zero_grad(set_to_none=True); gc.collect(); torch.cuda.empty_cache()
    grad=torch.nn.utils.clip_grad_norm_(model.parameters(),clip,error_if_nonfinite=True)
    opt.step(); total,roles,lookups,objective=metrics.tolist()
    return {'loss':objective,'token_nll':total/stats['tokens'],
            'role_digit_nll':roles/stats['role_digits'] if stats['role_digits'] else None,
            'lookup_digit_nll':lookups/stats['lookup_digits'],'grad_norm':grad.item(),'micro_max':micro,'lr':lr},micro


@torch.inference_mode()
def validation(model,records,tok):
    model.eval(); eos=tok.token_to_id('<eos>'); pad=tok.token_to_id('<pad>')
    digits=torch.tensor([tok.encode(str(i)).ids[0] for i in range(4)],device='cuda')
    by_task={t:[0,0,0.] for t in ('actor','patient','lookup')}
    for first in range(0,len(records),64):
        group=records[first:first+64]; maxlen=max(rec.label_index for rec in group)+1
        x=np.full((len(group),maxlen),pad,dtype=np.int64); last=[]; gold=[]
        for i,rec in enumerate(group):
            # Training prefixes begin with EOS; apply the identical input contract in inference.
            n=rec.label_index; x[i,0]=eos; x[i,1:n+1]=rec.tokens[:n]; last.append(n); gold.append(rec.tokens[n])
        logits=model(torch.from_numpy(x).to('cuda'))[torch.arange(len(group),device='cuda'),torch.tensor(last,device='cuda')].float()
        relevant=logits.index_select(1,digits); truth=torch.tensor(gold,device='cuda'); class_idx=(truth[:,None]==digits).long().argmax(-1)
        ok=(relevant.argmax(-1)==class_idx).tolist(); nll=F.cross_entropy(relevant,class_idx,reduction='none').tolist()
        for rec,is_right,loss in zip(group,ok,nll):
            row=by_task[rec.task]; row[0]+=is_right; row[1]+=1; row[2]+=loss
    return {k:{'correct':v[0],'total':v[1],'accuracy':v[0]/v[1],'nll':v[2]/v[1]} for k,v in by_task.items() if v[1]}


@torch.inference_mode()
def natural_validation(model,cfg):
    model.eval(); ids=np.memmap(ROOT/'Data/natural_val.bin',dtype='<u2',mode='r')
    boundaries=read_json(ROOT/'Data/base-source.json')['natural_validation_chapter_offsets']
    length=cfg['context']; blocks=[ids[i:min(i+length+1,b)] for a,b in zip(boundaries,boundaries[1:]) for i in range(a,b-1,length)]
    total=0.; count=0
    for first in range(0,len(blocks),32):
        group=blocks[first:first+32]; x=np.zeros((len(group),length),dtype=np.int64); y=np.full_like(x,-100)
        for i,block in enumerate(group):
            n=len(block)-1; x[i,:n]=block[:-1]; y[i,:n]=block[1:]; count+=n
        logits=model(torch.from_numpy(x).to('cuda')).float()
        total+=F.cross_entropy(logits.flatten(0,1),torch.from_numpy(y).to('cuda').flatten(),reduction='sum',ignore_index=-100).item()
    return {'targets':count,'nll':total/count,'ppl':math.exp(total/count)}


@contextlib.contextmanager
def telemetry(path):
    with path.open('a',encoding='utf-8') as f:
        cmd=['nvidia-smi','--query-gpu=timestamp,power.draw,utilization.gpu,memory.used,temperature.gpu','--format=csv,noheader,nounits','-lms','500']
        proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        try:
            yield
        finally:
            proc.terminate(); proc.wait(timeout=10)


def check_seal():
    path=ROOT/'Experiments/freeze.json'; receipt=read_json(path)
    for name,digest in receipt['files'].items():
        if sha(ROOT/name)!=digest:
            raise ValueError(f'Frozen dependency changed: {name}')
    return sha(path)


def run(kind,recipe,seed,cfg,records,valid,tok,seal):
    lookup_only=recipe=='lookup-only'; cut=recipe.startswith('cut-')
    role_weight=32 if lookup_only or recipe.endswith('w32') else 1
    steps=512 if lookup_only else cfg['steps']; tag=f'{kind}-{recipe}-s{seed}'
    folder=ROOT/'Experiments/runs'/tag; folder.mkdir(parents=True,exist_ok=True)
    logs=ROOT/'Logs';logs.mkdir(exist_ok=True); weights=ROOT/'Models'/f'{tag}.pt'; resume=folder/'resume.pt'
    receipt={'id':tag,'kind':kind,'seed':seed,'recipe':recipe,'steps':steps,'seal_sha256':seal,'cfg':cfg,
             'tokenizer_sha256':sha(ROOT/'Data/tokenizer.json'),'data_sha256':sha(ROOT/'Data/train.jsonl')}
    config_path=folder/'configuration.json'; summary_path=folder/'summary.json'
    if config_path.exists() and read_json(config_path)!=receipt:
        raise ValueError(f'Existing run differs from frozen configuration: {tag}')
    write_json(config_path,receipt)
    if summary_path.exists():
        summary=read_json(summary_path)
        if sha(weights)!=summary['weights_sha256']:
            raise ValueError('Stored weights differ')
        return summary
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model=make_model(cfg,kind).cuda(); opt=make_optimizer(model,cfg); initial=weights_hash(model)
    sampler=Sampler(records,cfg,seed,lookup_only); pad=tok.token_to_id('<pad>'); eos=tok.token_to_id('<eos>')
    history=[]; curves=[]; earlier_wall=0.; earlier_cpu=0.; micro=64
    if resume.exists():
        saved=torch.load(resume,map_location='cpu',weights_only=True)
        if saved['seal_sha256']!=seal:
            raise ValueError('Restore point belongs to another freeze')
        model.load_state_dict(saved['model']); opt.load_state_dict(saved['optimizer'])
        history=saved['history']; curves=saved['curves']; earlier_wall=saved['wall']; earlier_cpu=saved['cpu']; micro=saved['micro']; del saved
    torch.cuda.reset_peak_memory_stats(); tic=time.perf_counter(); proc=psutil.Process(); cpu=sum(proc.cpu_times()[:2]); started=dt.datetime.now(dt.timezone.utc).isoformat()
    with telemetry(logs/f'{tag}-gpu.csv'),(logs/f'{tag}.jsonl').open('w',encoding='utf-8') as log:
        for row in history:
            log.write(json.dumps(row)+'\n')
        if not curves:
            curves.append({'step':0,'validation':validation(model,valid,tok)})
        for index in range(len(history),steps):
            step=index+1; torch.cuda.synchronize(); start=time.perf_counter()
            batch,stats=sampler.build(sampler.select(index),cut,eos,pad)
            measured,micro=update(model,opt,batch,stats,role_weight,lookup_only,micro,lr_at(step,cfg,steps),cfg['clip'])
            torch.cuda.synchronize(); seconds=time.perf_counter()-start
            row={'step':step,**stats,**measured,'train_s':seconds,'cuda_allocated_peak':torch.cuda.max_memory_allocated(),
                 'cuda_reserved_peak':torch.cuda.max_memory_reserved(),'rss':proc.memory_info().rss}
            history.append(row); log.write(json.dumps(row)+'\n')
            if step%cfg['log_interval']==0:
                log.flush()
            if step in (384,768,1152,steps):
                curves.append({'step':step,'validation':validation(model,valid,tok)})
                write_json(folder/'validation.json',curves)
            if step%cfg['save_interval']==0 or step==steps:
                save_state(resume,{'model':model.state_dict(),'optimizer':opt.state_dict(),'history':history,'curves':curves,
                                   'wall':earlier_wall+time.perf_counter()-tic,'cpu':earlier_cpu+sum(proc.cpu_times()[:2])-cpu,
                                   'micro':micro,'seal_sha256':seal,'step':step})
        natural=natural_validation(model,cfg); final=weights_hash(model)
        save_state(weights,{'config':cfg,'model':model.state_dict(),'kind':kind,'tag':tag,'seed':seed,'step':steps,
                            'tokenizer_sha256':receipt['tokenizer_sha256'],'seal_sha256':seal})
    if final==initial:
        raise RuntimeError('Unchanged model after training')
    total=lambda k:sum(r[k] for r in history)
    combined=lambda k:hashlib.sha256(''.join(r[k] for r in history).encode('ascii')).hexdigest()
    done={'id':tag,'kind':kind,'recipe':recipe,'seed':seed,'steps':steps,'params':sum(p.numel() for p in model.parameters()),
          'init_sha256':initial,'final_sha256':final,'weights_sha256':sha(weights),'seal_sha256':seal,
          'targets':total('tokens'),'natural_targets':total('natural_tokens'),'role_digits':total('role_digits'),'lookup_digits':total('lookup_digits'),
          'reset_records':total('reset_records'),'reset_roles':total('reset_roles'),'target_hash':combined('target_hash'),'schedule_hash':combined('schedule_hash'),
          'train_s':total('train_s'),'tokens_per_s':total('tokens')/total('train_s'),'run_s':earlier_wall+time.perf_counter()-tic,
          'cpu_s':earlier_cpu+sum(proc.cpu_times()[:2])-cpu,'cuda_peak':max(r['cuda_allocated_peak'] for r in history),
          'cuda_reserved_peak':max(r['cuda_reserved_peak'] for r in history),'rss_peak':max(r['rss'] for r in history),
          'initial_validation':curves[0]['validation'],'final_validation':curves[-1]['validation'],'natural_validation':natural,
          'final32_train_nll':sum(r['token_nll'] for r in history[-32:])/32,'started_or_resumed_utc':started,
          'completed_utc':dt.datetime.now(dt.timezone.utc).isoformat()}
    write_json(summary_path,done)
    print(f"{tag}: {done['targets']:,} targets, {done['run_s']:.2f}s, validation actor {done['final_validation']['actor']['accuracy']:.3f}",flush=True)
    return done


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['gpt','transfer','lookup-only']); args=parser.parse_args()
    cfg=read_json(ROOT/'configs/round2.json'); seal=check_seal()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Recorded local CUDA BF16 runtime required')
    torch.set_num_threads(2); torch.set_float32_matmul_precision('highest'); torch.backends.cudnn.allow_tf32=False
    tok=tokenizer(); records=encode_records(ROOT/'Data/train.jsonl',tok); valid=encode_records(ROOT/'Data/validation.jsonl',tok)
    recipes=cfg['recipe_priority']
    if args.stage=='gpt':
        for i,seed in enumerate(cfg['seeds']):
            for recipe in recipes[i:]+recipes[:i]:
                run('gpt',recipe,seed,cfg,records,valid,tok,seal)
    else:
        decision=read_json(ROOT/'Experiments/gate-decision.json')
        if args.stage=='lookup-only':
            if not decision['lookup_diagnostic']:
                raise RuntimeError('Isolated lookup branch not indicated')
            run('gpt','lookup-only',17,cfg,records,valid,tok,seal)
        elif decision['passing_recipe']:
            for i,seed in enumerate(cfg['seeds']):
                for kind in (('candidate','ablation') if i%2==0 else ('ablation','candidate')):
                    run(kind,decision['passing_recipe'],seed,cfg,records,valid,tok,seal)
        else:
            raise RuntimeError('No GPT recipe passed the preregistered gate')


if __name__=='__main__':
    main()
