"""Local GPU pilot, matched training matrix, and recovery from atomic checkpoints."""
import argparse
import contextlib
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_factory import LanguageModel
from streams import ROOT, TOKEN_DIR, TrainStream, boundaries, corpus_score, read_json, sha256, write_json

ROUND = ROOT/'Experiments/round1'


def atomic_save(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix('.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


def fingerprint(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode()); digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def setup(seed):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')


def make_optimizer(model, cfg):
    weights, other = [], []
    for p in model.parameters():
        (weights if p.ndim >= 2 else other).append(p)
    return torch.optim.AdamW([{'params':weights,'weight_decay':cfg['weight_decay']},
                              {'params':other,'weight_decay':0.}],
                             lr=cfg['lr'],betas=tuple(cfg['betas']), fused=True)


def learning_rate(step,cfg):
    if step <= cfg['warmup']:
        return cfg['lr'] * step / cfg['warmup']
    phase = (step-cfg['warmup'])/(cfg['steps']-cfg['warmup'])
    return cfg['min_lr'] + 0.5*(cfg['lr']-cfg['min_lr'])*(1+math.cos(math.pi*phase))


def update(model, optimizer, rows, cfg, step):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for group in optimizer.param_groups:
        group['lr'] = learning_rate(step,cfg)
    parts = rows.split(cfg['microbatch'])
    losses = []
    for part in parts:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(part[:,:-1]); y = part[:,1:]
            loss = F.cross_entropy(logits.reshape(-1,logits.shape[-1]), y.reshape(-1))
        (loss*(len(part)/len(rows))).backward()
        losses.append(loss.detach()*(len(part)/len(rows)))
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['clip'], error_if_nonfinite=True)
    optimizer.step()
    return torch.stack(losses).sum().item(), norm.item()


def memory_probe(cfg, kind):
    setup(808)
    model = LanguageModel(cfg,kind).cuda()
    opt = make_optimizer(model,cfg)
    rows = torch.randint(cfg['vocab_size'],(cfg['batch'],cfg['context']+1),device='cuda')
    update(model,opt,rows,cfg,1)
    torch.cuda.synchronize()


def select_config(base, kinds, path):
    if path.exists():
        record = read_json(path)
        if record['base_digest'] != sha256(ROOT/'configs/round1.json'):
            raise RuntimeError('Configuration changed; choose a new experiment directory')
        return record['actual']
    import gc
    cfg = dict(base); attempts = []
    for width, context in [(base['width'],base['context']), (base['width'],96), (96,64), (64,48)]:
        cfg.update(width=width,context=context,ff_gpt=4*width+8,ff_slot=4*width)
        for micro in [32,16,8,4,2,1]:
            cfg.update(microbatch=micro,accumulation=base['batch']//micro)
            success = True
            for kind in kinds:
                try:
                    memory_probe(cfg,kind)
                except torch.OutOfMemoryError:
                    success = False
                gc.collect(); torch.cuda.empty_cache()
                attempts.append({'kind':kind,'microbatch':micro,'width':width,'context':context,'fits':success})
                if not success:
                    break
            if success:
                write_json(path,{'base_digest':sha256(ROOT/'configs/round1.json'),'attempts':attempts,'actual':cfg})
                return cfg
    raise RuntimeError('No matched candidate geometry fits available GPU memory')


def data_identity(fraction):
    label = 'full' if fraction == 1.0 else 'half'
    names = ['tokenizer.json','natural_val.bin','control_val.bin',f'natural_{label}_train.bin',f'control_{label}_train.bin']
    return {name:sha256(TOKEN_DIR/name) for name in names}


def validate(model, cfg, spans):
    return {d:corpus_score(model, TOKEN_DIR/f'{d}_val.bin',cfg['context'],cfg['microbatch'],spans[d])
            for d in ('natural','control')}


@contextlib.contextmanager
def telemetry(path):
    with path.open('a',encoding='utf-8') as f:
        cmd = ['nvidia-smi','--query-gpu=timestamp,power.draw,utilization.gpu,memory.used,temperature.gpu',
               '--format=csv,noheader,nounits','-lms','500']
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        try:
            yield
        finally:
            proc.terminate(); proc.wait(timeout=10)


def run(cfg, kind, seed, fraction, pilot=False):
    label = 'full' if fraction==1.0 else 'half'
    tag = ('pilot-' if pilot else '')+f'{kind}-{label}-s{seed}'
    folder = ROOT/'Experiments/runs'/tag
    folder.mkdir(parents=True,exist_ok=True)
    model_path = ROOT/'Models'/f'{tag}.pt'
    log_path = ROOT/'Logs'/f'{tag}.jsonl'; log_path.parent.mkdir(exist_ok=True)
    steps = cfg['pilot_steps'] if pilot else cfg['steps']
    code_files=['network.py','train.py','streams.py','model_factory.py']
    if kind!='gpt':
        code_files.append('candidate.py')
    config = {'id':tag,'kind':kind,'seed':seed,'fraction':fraction,'actual':cfg,'steps_to_run':steps,
              'data':data_identity(fraction),'model_version':cfg['version'],
              'source':{f:sha256(ROOT/'src'/f) for f in code_files},
              'protocol':sha256(ROUND/'protocol.md'), 'torch':str(torch.__version__), 'cuda':torch.version.cuda}
    if (folder/'config.json').exists() and read_json(folder/'config.json') != config:
        raise RuntimeError(f'Stale experiment config or source: {tag}')
    write_json(folder/'config.json', config)
    if (folder/'summary.json').exists():
        result = read_json(folder/'summary.json')
        if result['weights_sha256']!=sha256(model_path):
            raise RuntimeError(f'Broken checkpoint: {tag}')
        return result
    setup(seed)
    model=LanguageModel(cfg,kind).cuda(); optimizer=make_optimizer(model,cfg)
    initial = fingerprint(model)
    train_stream = TrainStream(cfg,fraction,seed)
    eos = Tokenizer.from_file(str(TOKEN_DIR/'tokenizer.json')).token_to_id('<eos>')
    if eos is None:
        raise ValueError('Missing EOS token')
    spans={d:boundaries(TOKEN_DIR/f'{d}_val.bin',eos) for d in ('natural','control')}
    resume_path = folder/'resume.pt'; history=[]; curves=[]; previous_wall=0.; previous_cpu=0.
    if resume_path.exists():
        record = torch.load(resume_path, weights_only=True, map_location='cpu')
        model.load_state_dict(record['model']); optimizer.load_state_dict(record['optimizer'])
        history,curves,previous_wall,previous_cpu = (record[k] for k in ('history','validation','wall','cpu'))
        del record
    started = time.perf_counter(); process=psutil.Process(); cpu_start=sum(process.cpu_times()[:2]); tokens_per_step=cfg['batch']*cfg['context']
    torch.cuda.reset_peak_memory_stats(); started_utc=dt.datetime.now(dt.timezone.utc).isoformat()
    with telemetry(ROOT/'Logs'/f'{tag}-gpu.csv'), log_path.open('w',encoding='utf-8',buffering=1) as log:
        for row in history:
            log.write(json.dumps(row)+'\n')
        if not curves:
            curves.append({'step':0,**validate(model,cfg,spans)})
        for index in range(len(history),steps):
            step = index+1
            torch.cuda.synchronize(); tic=time.perf_counter()
            rows, signature = train_stream.get(index)
            loss, norm = update(model,optimizer,rows,cfg,step)
            torch.cuda.synchronize(); elapsed=time.perf_counter()-tic
            row={'step':step,'tokens_seen':step*tokens_per_step,'loss':loss,'grad_norm':norm,
                 'lr':learning_rate(step,cfg),'batch_hash':signature,'train_s':elapsed,
                 'tokens_per_s':tokens_per_step/elapsed,'peak_allocated':torch.cuda.max_memory_allocated(),
                 'peak_reserved':torch.cuda.max_memory_reserved(),'rss':process.memory_info().rss}
            if not math.isfinite(loss):
                raise FloatingPointError(f'Non-finite loss at {tag} step {step}')
            history.append(row); log.write(json.dumps(row)+'\n')
            if step in cfg['validation_steps'] or step==steps:
                curves.append({'step':step,**validate(model,cfg,spans)})
                write_json(folder/'validation.json',curves)
                atomic_save(resume_path,{'model':model.state_dict(),'optimizer':optimizer.state_dict(),
                            'history':history,'validation':curves,'wall':previous_wall+time.perf_counter()-started,
                            'cpu':previous_cpu+sum(process.cpu_times()[:2])-cpu_start})
        final = fingerprint(model)
        atomic_save(model_path,{'model':model.state_dict(),'config':cfg,'kind':kind,'seed':seed,
                                'tag':tag,'step':steps,'tokenizer_sha256':config['data']['tokenizer.json']})
    if final==initial:
        raise RuntimeError('Weights did not change')
    train_s = sum(row['train_s'] for row in history)
    result={'id':tag,'kind':kind,'fraction':fraction,'seed':seed,'started_or_resumed_utc':started_utc,
            'completed_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'params':sum(p.numel() for p in model.parameters()),
            'init_sha256':initial,'final_tensor_sha256':final,'weights_sha256':sha256(model_path),
            'steps':steps,'tokens':steps*tokens_per_step,'natural_tokens':steps*cfg['context']*(cfg['batch']-cfg['control_per_batch']),
            'control_tokens':steps*cfg['context']*cfg['control_per_batch'],'train_seconds':train_s,
            'run_wall_seconds':previous_wall+time.perf_counter()-started,'cpu_seconds':previous_cpu+sum(process.cpu_times()[:2])-cpu_start,
            'tokens_per_second':steps*tokens_per_step/train_s,'peak_allocated_bytes':max(torch.cuda.max_memory_allocated(),max(r['peak_allocated'] for r in history)),
            'peak_reserved_bytes':max(torch.cuda.max_memory_reserved(),max(r['peak_reserved'] for r in history)),
            'peak_sampled_rss_bytes':max(r['rss'] for r in history),'first8_train_loss':sum(r['loss'] for r in history[:8])/8,
            'last8_train_loss':sum(r['loss'] for r in history[-8:])/8,'validation':curves,
            'batch_sequence_sha256':hashlib.sha256(''.join(r['batch_hash'] for r in history).encode()).hexdigest()}
    if pilot and (curves[-1]['natural']['nll']>=curves[0]['natural']['nll'] or result['first8_train_loss']<=result['last8_train_loss']):
        write_json(folder/'failed-pilot.json',result); raise RuntimeError('GPT pilot did not improve')
    write_json(folder/'summary.json',result)
    print(f"{tag} {steps} steps, {result['tokens']} tokens, val {curves[-1]['natural']['nll']:.4f}, {result['tokens_per_second']:.0f} tok/s",flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['pilot','matrix'])
    args=parser.parse_args(); cfg=read_json(ROOT/'configs/round1.json')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('This round requires the local CUDA BF16 environment recorded in Reports/hardware.json')
    if args.stage=='pilot':
        actual=select_config(cfg,['gpt'],ROUND/'pilot-runtime.json')
        run(actual,'gpt',cfg['pilot_seed'],1.,pilot=True)
    else:
        pilot=ROOT/'Experiments/runs'/f"pilot-gpt-full-s{cfg['pilot_seed']}"/'summary.json'
        if not pilot.exists():
            raise RuntimeError('Complete GPT pilot first')
        kinds=['gpt','candidate','ablation']
        actual=select_config(cfg,kinds,ROUND/'matrix-runtime.json')
        for fraction in cfg['fractions']:
            for index,seed in enumerate(cfg['seeds']):
                # Rotate run order across seeds to spread thermal and clock drift.
                for kind in kinds[index:]+kinds[:index]:
                    run(actual,kind,seed,fraction)


if __name__=='__main__':
    main()
