"""Train the paired final-answer readouts on the local GPU."""
import argparse
import contextlib
from datetime import datetime, timezone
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from project import ROOT, Examples, Schedule, codec, read, rows, save_json, save_weights, sha, tensor_sha, verify_freeze
from readouts import MatchModel


def lr_at(step, steps, cfg):
    if step <= cfg['warmup']:
        return cfg['lr'] * step / cfg['warmup']
    phase = (step - cfg['warmup']) / (steps - cfg['warmup'])
    return cfg['min_lr'] + (cfg['lr']-cfg['min_lr']) * (1 + math.cos(math.pi * phase)) / 2


def optimizer(model, cfg):
    decay = [p for p in model.parameters() if p.ndim >= 2]
    other = [p for p in model.parameters() if p.ndim < 2]
    return torch.optim.AdamW([{'params': decay, 'weight_decay': cfg['weight_decay']},
        {'params': other, 'weight_decay': 0.}], lr=cfg['lr'], betas=tuple(cfg['betas']), fused=True)


@contextlib.contextmanager
def gpu_log(path):
    cmd = ['nvidia-smi', '--query-gpu=timestamp,power.draw,utilization.gpu,memory.used,temperature.gpu',
           '--format=csv,noheader,nounits', '-lms', '500']
    with path.open('a', encoding='utf-8') as f:
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        try:
            yield
        finally:
            proc.terminate()
            proc.wait(timeout=10)


def precision():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32 = False


@torch.inference_mode()
def validation(model, arm, data):
    model.eval()
    results = {k: [0, 0, 0.] for k, idx in data.groups.items() if idx}
    for start in range(0, len(data.items), 64):
        indices = np.arange(start, min(start + 64, len(data.items)))
        args, ix = data.take(indices)
        out = model(*args, data.digits)
        selected = out.index_select(1, data.digits) if arm == 'vocab' else out
        gold = data.targets[ix]
        correct = (selected.argmax(1) == gold).tolist()
        losses = F.cross_entropy(selected.float(), gold, reduction='none').tolist()
        for row, hit, loss in zip(indices, correct, losses):
            part = results[data.items[row]['task']]
            part[0] += int(hit)
            part[1] += 1
            part[2] += loss
    return {k: {'correct': v[0], 'total': v[1], 'accuracy': v[0]/v[1], 'nll': v[2]/v[1]} for k,v in results.items()}


def gradients(model, arm, data, indices, micro):
    n = len(indices)
    accumulated = torch.zeros(2, device=data.device)
    for start in range(0, n, micro):
        args, ix = data.take(indices[start:start+micro])
        gold = data.targets[ix]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            scores = model(*args, data.digits)
            actual = data.digits[gold] if arm == 'vocab' else gold
            loss = F.cross_entropy(scores.float(), actual, reduction='sum') / n
        loss.backward()
        selected = scores.detach().index_select(1, data.digits) if arm == 'vocab' else scores.detach()
        accumulated += torch.stack((loss.detach(), (selected.argmax(1) == gold).sum()/n)).float()
    return accumulated


def update(model, opt, arm, data, indices, micro, lr, clip):
    model.train()
    for group in opt.param_groups:
        group['lr'] = lr
    while True:
        opt.zero_grad(set_to_none=True)
        try:
            values = gradients(model, arm, data, indices, micro)
            break
        except torch.OutOfMemoryError:
            if micro == 1:
                raise
            micro = max(1, micro // 2)
        opt.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
    opt.step()
    loss, acc = values.tolist()
    return loss, acc, float(norm), micro


def run(stage, arm, seed, cfg, train, val, seal):
    tag = f'{stage}-{arm}-s{seed}'
    folder = ROOT / 'Experiments/runs' / tag
    folder.mkdir(parents=True, exist_ok=True)
    steps, counts = cfg[stage+'_steps'], cfg[stage+'_batch']
    weights = ROOT / 'Models' / (tag+'.pt')
    resume = folder / 'resume.pt'
    summary = folder / 'summary.json'
    parent = ROOT / 'Models' / f'lookup-{arm}-s{seed}.pt' if stage == 'event' else None
    parent_sha = sha(parent) if parent else None
    config = {'tag': tag, 'stage': stage, 'arm': arm, 'seed': seed, 'steps': steps,
              'parent_weights_sha256': parent_sha, 'seal_sha256': seal, 'cfg': cfg,
              'train_sha256': sha(ROOT/'Data'/f'{stage}_train.jsonl'), 'val_sha256': sha(ROOT/'Data'/f'{stage}_val.jsonl')}
    config_path = folder/'configuration.json'
    if config_path.exists() and read(config_path) != config:
        raise ValueError(f'Configuration changed for {tag}')
    save_json(config_path, config)
    if summary.exists():
        info = read(summary)
        if sha(weights) != info['weights_sha256']:
            raise ValueError(f'Weights changed for {tag}')
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = MatchModel(cfg, arm)
    if parent:
        saved = torch.load(parent, map_location='cpu', weights_only=True)
        if saved['seal_sha256'] != seal or (saved['arm'],saved['seed'],saved['stage']) != (arm,seed,'lookup'):
            raise ValueError('Incompatible lookup parent')
        model.load_state_dict(saved['model'], strict=True)
        del saved
    initial, initial_backbone = tensor_sha(model.state_dict()), tensor_sha(model.backbone.state_dict())
    model.cuda()
    opt = optimizer(model, cfg)
    selection = Schedule(train.groups, counts, seed)
    history, curves, micro = [], [], sum(counts.values())
    previous_wall = previous_cpu = 0.
    if resume.exists():
        state = torch.load(resume, map_location='cpu', weights_only=True)
        if state['seal_sha256'] != seal or state['tag'] != tag:
            raise ValueError('Wrong recovery point')
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        history, curves, micro = state['history'], state['curves'], state['micro']
        previous_wall, previous_cpu = state['wall_s'], state['cpu_s']
        del state
    torch.cuda.reset_peak_memory_stats()
    process = psutil.Process()
    cpu0 = sum(process.cpu_times()[:2])
    wall0 = time.perf_counter()
    began = datetime.now(timezone.utc).isoformat()
    logs = ROOT / 'Logs'
    logs.mkdir(exist_ok=True)
    with gpu_log(logs/(tag+'-gpu.csv')), (logs/(tag+'.jsonl')).open('w', encoding='utf-8') as stream:
        for row in history:
            stream.write(json.dumps(row)+'\n')
        if not curves:
            curves.append({'step': 0, 'tasks': validation(model, arm, val)})
        for idx in range(len(history), steps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            step = idx + 1
            selected = selection.at(idx)
            lr = lr_at(step, steps, cfg)
            loss, acc, norm, micro = update(model, opt, arm, train, selected, micro, lr, cfg['clip'])
            torch.cuda.synchronize()
            order = hashlib.sha256(selected.astype('<i8',copy=False).tobytes()).hexdigest()
            row = {'step': step, 'examples': len(selected), 'prompt_tokens': int(train.length[selected].sum()),
                   'ordering_sha256': order, 'lr': lr, 'loss': loss, 'accuracy': acc, 'grad_norm': norm,
                   'microbatch': micro, 'train_s': time.perf_counter()-t0,
                   'cuda_peak': torch.cuda.max_memory_allocated(), 'reserved_peak': torch.cuda.max_memory_reserved(),
                   'rss': process.memory_info().rss}
            history.append(row)
            stream.write(json.dumps(row, allow_nan=False)+'\n')
            if step % 128 == 0:
                stream.flush()
            if step % cfg['validate_every'] == 0 or step == steps:
                curves.append({'step': step, 'tasks': validation(model, arm, val)})
                save_json(folder/'validation.json', curves)
            if step % cfg['save_every'] == 0 or step == steps:
                save_weights(resume, {'tag': tag, 'step': step, 'seal_sha256': seal, 'model': model.state_dict(),
                    'optimizer': opt.state_dict(), 'history': history, 'curves': curves, 'micro': micro,
                    'wall_s': previous_wall+time.perf_counter()-wall0, 'cpu_s': previous_cpu+sum(process.cpu_times()[:2])-cpu0})
        final, final_backbone = tensor_sha(model.state_dict()), tensor_sha(model.backbone.state_dict())
        save_weights(weights, {'stage': stage, 'arm': arm, 'seed': seed, 'model': model.state_dict(),
            'step': steps, 'config': cfg, 'seal_sha256': seal, 'tokenizer_sha256': sha(ROOT/'Data/tokenizer.json')})
    if initial == final:
        raise RuntimeError(f'No weights changed in {tag}')
    examples = sum(x['examples'] for x in history)
    tokens = sum(x['prompt_tokens'] for x in history)
    seconds = sum(x['train_s'] for x in history)
    result = {'tag': tag, 'stage': stage, 'arm': arm, 'seed': seed, 'steps': steps, 'examples': examples,
              'prompt_tokens': tokens, 'parent_weights_sha256': parent_sha, 'initial_sha256': initial,
              'initial_backbone_sha256': initial_backbone, 'final_sha256': final, 'final_backbone_sha256': final_backbone,
              'weights_sha256': sha(weights), 'seal_sha256': seal,
              'schedule_sha256': hashlib.sha256(''.join(v['ordering_sha256'] for v in history).encode('ascii')).hexdigest(),
              'parameters': sum(p.numel() for p in model.parameters()), 'backbone_params': sum(p.numel() for p in model.backbone.parameters()),
              'train_s': seconds, 'run_s': previous_wall+time.perf_counter()-wall0, 'cpu_s': previous_cpu+sum(process.cpu_times()[:2])-cpu0,
              'examples_per_s': examples/seconds, 'tokens_per_s': tokens/seconds, 'cuda_peak': max(r['cuda_peak'] for r in history),
              'reserved_peak': max(r['reserved_peak'] for r in history), 'rss_peak': max(r['rss'] for r in history),
              'loss_first32': sum(r['loss'] for r in history[:32])/32, 'loss_last32': sum(r['loss'] for r in history[-32:])/32,
              'initial_val': curves[0]['tasks'], 'final_val': curves[-1]['tasks'],
              'started_or_resumed_utc': began, 'ended_utc': datetime.now(timezone.utc).isoformat()}
    save_json(summary, result)
    print(f"{tag}: {examples:,} labels in {seconds:.2f}s, validation {[(k, v['correct'], v['total']) for k,v in result['final_val'].items()]}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('lookup','event'))
    stage = parser.parse_args().stage
    cfg = read(ROOT/'configs/round3.json')
    seal = verify_freeze()
    if stage == 'event' and not read(ROOT/'Experiments/lookup-decision.json')['passing_arms']:
        raise RuntimeError('Lookup gate did not pass')
    if not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise RuntimeError('The local BF16 CUDA runtime is required')
    precision()
    tok = codec()
    train, val = [Examples(rows(ROOT/'Data'/f'{stage}_{split}.jsonl'),tok,'cuda',cfg['context']) for split in ('train','val')]
    for rotation, seed in enumerate(cfg['seeds']):
        arms = cfg['arms']
        for arm in arms[rotation:] + arms[:rotation]:
            run(stage, arm, seed, cfg, train, val, seal)


if __name__ == '__main__':
    main()
