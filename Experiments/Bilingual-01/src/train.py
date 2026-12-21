"""Local scratch pretraining and answer-only SFT. Timed pilot, restartable on Windows."""
import argparse
from contextlib import contextmanager
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
from torch.nn import functional as F
from model import build_model, geometry, optimizer_for
from streams import ROOT, TOKEN_DIR, WindowDeck, boundaries, corpus_score, read_json, sha256, write_json

BASE = dict(model=geometry(), seed=506083, batch=32, micro=32, zh_rows=20, weight_decay=0.1,
            peak_lr=0.0008, min_lr=0.00008, clip=1.0, log_every=25, eval_every=500)
LANGS = ('zh','en')


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def schedule(cfg, step):
    if step <= cfg['warmup']:
        return cfg['peak_lr']*step/cfg['warmup']
    phase = (step-cfg['warmup'])/(cfg['steps']-cfg['warmup'])
    return cfg['min_lr'] + (cfg['peak_lr']-cfg['min_lr'])*(1+math.cos(math.pi*phase))/2


def save_torch(path, state):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    os.replace(tmp,path)


def signature(model):
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class PretrainBatches:
    def __init__(self, cfg):
        self.cfg = cfg
        rows = (cfg['zh_rows'],cfg['batch']-cfg['zh_rows'])
        self.decks = [WindowDeck(TOKEN_DIR / f'{lang}_train.bin', cfg['model']['context'], n,
                                 cfg['seed']+idx+17) for idx,(lang,n) in enumerate(zip(LANGS,rows))]

    def get(self, index):
        windows = np.concatenate([deck.get(index)[0] for deck in self.decks])
        batch = torch.from_numpy(windows.astype(np.int64)).to('cuda')
        return batch[:,:-1], batch[:,1:]


@torch.inference_mode()
def heldout(model, cfg, part='val', limit=49152):
    scores = {}
    for lang in LANGS:
        path = TOKEN_DIR / f'{lang}_{part}.bin'
        spans = boundaries(path, 1)
        if limit:
            spans = [(a,min(b,limit)) for a,b in spans if a+1 < limit]
        scores[lang] = corpus_score(model,path,cfg['model']['context'],min(cfg['micro'],16),spans)
    return scores


def train_step(model, opt, inputs, labels, cfg, step, micro):
    model.train()
    lr = schedule(cfg,step)
    for group in opt.param_groups:
        group['lr'] = lr
    supervised = (labels != -100).sum()
    total_loss = torch.zeros((),device='cuda')
    opt.zero_grad(set_to_none=True)
    for x,y in zip(inputs.split(micro),labels.split(micro)):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred = model(x)
            loss = F.cross_entropy(pred.flatten(0,1),y.reshape(-1),ignore_index=-100,reduction='sum')
        del pred
        (loss/supervised).backward()
        total_loss += loss.detach()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['clip'],error_if_nonfinite=True)
    opt.step()
    return torch.stack((total_loss,supervised.float(),norm.detach()))


@contextmanager
def single_writer(folder):
    import msvcrt
    with (folder/'writer.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)


@contextmanager
def telemetry(folder):
    cmd = ['nvidia-smi','--query-gpu=timestamp,power.draw,utilization.gpu,memory.used,temperature.gpu',
           '--format=csv,noheader,nounits','-l','3']
    with (folder/'gpu.csv').open('a',encoding='utf8') as f:
        proc = subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            yield
        finally:
            proc.terminate()
            proc.wait(timeout=12)


def fingerprints(sft):
    names = ['network.py','model.py','streams.py','train.py']
    paths = [TOKEN_DIR/'tokenizer.json',TOKEN_DIR/'manifest.json']
    manifest = read_json(TOKEN_DIR/'manifest.json')
    assert sha256(paths[0]) == manifest['tokenizer_sha256']
    for lang in LANGS:
        for part in ('train','val','test'):
            key = f'{lang}_{part}'
            if sha256(TOKEN_DIR/(key+'.bin')) != manifest[key]['sha256']:
                raise ValueError(f'Changed input {key}')
    if sft:
        names.extend(['sft_data.py','dialog.py'])
        paths.extend([ROOT/'Models/pretrain/best.pt',ROOT/'Data/sft/manifest.json'])
    paths.extend(ROOT/'src'/name for name in names)
    return {p.relative_to(ROOT).as_posix():sha256(p) for p in paths}


def evaluate(model, cfg, sft):
    if sft:
        from sft_data import evaluate_sft
        return evaluate_sft(model,cfg,part='val',limit=512)
    return heldout(model,cfg)


def log_line(path, record):
    with path.open('a',encoding='utf8') as stream:
        stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')


def restore_log(path, step):
    if not path.exists():
        return
    valid = []
    for line in path.read_text(encoding='utf8').splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            break
        if row['step'] <= step:
            valid.append(line)
    rewrite = path.with_suffix('.recover')
    rewrite.write_text('\n'.join(valid)+'\n',encoding='utf8')
    rewrite.replace(path)


def run(cfg, stop):
    phase = cfg['phase']
    sft = phase == 'sft'
    folder = ROOT/'Models'/phase
    logs = ROOT/'Logs'/phase
    folder.mkdir(exist_ok=True,parents=True)
    logs.mkdir(exist_ok=True,parents=True)
    with single_writer(folder), telemetry(logs):
        execute(cfg,folder,logs,sft,stop)


def execute(cfg, folder, logs, sft, stop):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Local CUDA BF16 required for this training recipe')
    source = fingerprints(sft)
    identity = dict(cfg=cfg, fingerprints=source)
    status = logs/'run.json'
    if status.exists() and read_json(status) != identity:
        raise RuntimeError('Configuration, training code or inputs changed. Use a new run name.')
    write_json(status,identity)
    torch.manual_seed(cfg['seed'])
    torch.cuda.manual_seed_all(cfg['seed'])
    torch.set_num_threads(2)
    model = build_model(cfg['model'])
    random_hash = signature(model)
    if sft:
        origin = torch.load(ROOT/'Models/pretrain/best.pt',map_location='cpu',weights_only=True)
        if origin['phase']!='pretrain' or origin['model_cfg']!=cfg['model'] or origin['tokenizer']!=source['Data/tokens/tokenizer.json']:
            raise ValueError('Incompatible local pretraining artifact')
        model.load_state_dict(origin['model'],strict=True)
        from sft_data import InstructionBatches
        batches = InstructionBatches(cfg)
        del origin
    else:
        batches = PretrainBatches(cfg)
    model = model.cuda()
    opt = optimizer_for(model, cfg['peak_lr'],cfg['weight_decay'])
    resume = folder/'resume.pt'
    best_path = folder/'best.pt'
    curve = logs/'curve.jsonl'
    start_step, best_step, best, elapsed, trained, micro = 0,0,math.inf,0.,0,cfg['micro']
    if resume.exists():
        state = torch.load(resume,map_location='cpu',weights_only=True)
        if state['identity']!=identity or state['random_hash']!=random_hash:
            raise RuntimeError('Checkpoint is from a different run')
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['cpu_rng'])
        torch.cuda.set_rng_state(state['cuda_rng'])
        start_step,best_step,best,elapsed,trained,micro = (state[k] for k in ('step','best_step','best','elapsed_s','trained','micro'))
        del state
        restore_log(curve,start_step)
        if best_step and not best_path.exists():
            raise FileNotFoundError('Missing best model for ongoing run')
    elif curve.exists():
        restore_log(curve,-1)
    print(json.dumps(dict(run=cfg['phase'],resuming_at=start_step,params=sum(p.numel() for p in model.parameters()),
                          random_sha256=random_hash,seed=cfg['seed'],device=torch.cuda.get_device_name())),flush=True)
    if start_step >= cfg['steps'] or stop and start_step >= stop:
        return
    limit = min(stop or cfg['steps'],cfg['steps'])
    log_line(logs/'sessions.jsonl',dict(time=now(),start_step=start_step,limit=limit,micro=micro))
    started = time.perf_counter()
    if start_step==0:
        initial = evaluate(model,cfg,sft)
        log_line(curve,dict(step=0,time=now(),val=initial,tokens=0,elapsed_s=0))
        print('initial',initial,flush=True)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    window = time.perf_counter()
    interval = []
    for step in range(start_step+1,limit+1):
        inputs,labels = batches.get(step-1)
        while True:
            try:
                values = train_step(model,opt,inputs,labels,cfg,step,micro)
                break
            except torch.cuda.OutOfMemoryError:
                if micro==1 or len(opt.state)==0 and step==1 and micro<=2:
                    raise
                micro = max(1,micro//2)
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                log_line(logs/'sessions.jsonl',dict(time=now(),step=step,oom_retry_micro=micro))
        interval.append((values,inputs.numel()))
        must_save = step%cfg['eval_every']==0 or step==limit or (folder/'pause.request').exists()
        if step%cfg['log_every'] and not must_save:
            continue
        stats = torch.stack([v[0] for v in interval])
        loss_sum, targets, norm = stats.sum(dim=0).tolist()
        duration = time.perf_counter()-window
        trained += int(targets)
        row = dict(step=step, time=now(), train_nll=loss_sum/targets, supervised=int(targets),
                   tokens=trained, lr=schedule(cfg,step), grad_norm=norm/len(interval),
                   tokens_s=round(targets/duration), compute_s=duration,
                   positions=sum(v[1] for v in interval), micro=micro,
                   allocated_mib=round(torch.cuda.max_memory_allocated()/2**20),
                   reserved_mib=round(torch.cuda.max_memory_reserved()/2**20))
        interval.clear()
        if must_save:
            val = evaluate(model,cfg,sft)
            score = sum(v['nll'] for v in val.values())/len(val)
            row['val'] = val
            if score<best and (step%cfg['eval_every']==0 or step==cfg['steps']):
                best,best_step=score,step
                save_torch(best_path,dict(model=model.state_dict(),model_cfg=cfg['model'],phase=cfg['phase'],
                                          step=step,tokenizer=source['Data/tokens/tokenizer.json'],seed=cfg['seed'],
                                          random_hash=random_hash,validation=val,inputs=source))
            row['best_step'] = best_step
        row['elapsed_s'] = elapsed + time.perf_counter()-started
        log_line(curve,row)
        if must_save:
            save_torch(resume,dict(identity=identity,step=step,best_step=best_step,best=best,
                                   model=model.state_dict(),optimizer=opt.state_dict(),
                                   cuda_rng=torch.cuda.get_rng_state(),cpu_rng=torch.get_rng_state(),
                                   random_hash=random_hash,trained=trained,elapsed_s=row['elapsed_s'],micro=micro))
            print(json.dumps(row),flush=True)
            if (folder/'pause.request').exists():
                (folder/'pause.request').unlink()
                return
        window = time.perf_counter()
    if limit==cfg['steps']:
        final = dict(completed=now(),steps=limit,targets=trained,elapsed_s=elapsed+time.perf_counter()-started,
                     best_step=best_step,best_mean_nll=best,weights_sha256=sha256(best_path),
                     parameters=sum(p.numel() for p in model.parameters()),final_state=signature(model),
                     random_state=random_hash)
        write_json(logs/'done.json',final)
        print(json.dumps(final),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('config',type=Path)
    parser.add_argument('--stop-at',type=int)
    args=parser.parse_args()
    run(read_json(args.config),args.stop_at)
