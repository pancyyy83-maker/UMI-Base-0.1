"""Commit predictions from public text without loading answer keys."""
import argparse
import gzip
import io
import json
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from project import ROOT, Examples, codec, read, rows, save_json, sha, verify_freeze
from readouts import MatchModel
from train import precision


def load_model(path, device):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['tokenizer_sha256'] != sha(ROOT/'Data/tokenizer.json'):
        raise ValueError('Tokenizer hash differs from checkpoint')
    model = MatchModel(state['config'], state['arm'])
    model.load_state_dict(state['model'], strict=True)
    return model.to(device).eval(), state['arm']


@torch.inference_mode()
def batch_predict(model, arm, data, indices):
    args, _ = data.take(indices)
    output, full = model(*args, data.digits, return_aux=True)
    chosen = output.index_select(1, data.digits) if arm == 'vocab' else output
    if chosen.dtype != torch.float32 or not torch.isfinite(chosen).all():
        raise ValueError('Expected four finite FP32 scores')
    cond = chosen.double().softmax(1)
    masses = full.double().softmax(1).index_select(1,data.digits).sum(1).clamp_max(1).tolist() if full is not None else [None]*len(indices)
    unrestricted = full.argmax(1).tolist() if full is not None else [None]*len(indices)
    return cond.tolist(), masses, unrestricted


def commit(stage, arm, seed, data, path, input_sha, seal, device):
    training_stage = 'lookup' if stage == 'lookup' else 'event'
    checkpoint = ROOT/'Models'/f'{training_stage}-{arm}-s{seed}.pt'
    signature = {'stage': stage, 'training_stage':training_stage, 'arm':arm,'seed':seed,
                 'inputs_sha256':input_sha, 'weights_sha256':sha(checkpoint), 'seal_sha256':seal,
                 'weights_file':checkpoint.name, 'tokenizer_sha256':sha(ROOT/'Data/tokenizer.json'),
                 'predictor_sha256':sha(Path(__file__)), 'digit_token_ids':data.digits.tolist(),
                 'count':len(data.ids), 'device':device}
    out = ROOT/'Experiments'/stage/f'{arm}-s{seed}'
    out.mkdir(parents=True, exist_ok=True)
    receipt, dest = out/'receipt.json', out/'blind.jsonl.gz'
    if receipt.exists():
        recorded = read(receipt)
        if any(recorded.get(k) != val for k,val in signature.items()) or sha(dest) != recorded['blind_sha256']:
            raise ValueError(f'Previously committed predictions differ in {out}')
        return
    start = time.perf_counter()
    model, which = load_model(checkpoint, device)
    if which != arm:
        raise ValueError('Wrong checkpoint')
    digit_lookup = {v:i for i,v in enumerate(signature['digit_token_ids'])}
    predictions = []
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(0, len(data.items), 64):
        ids = np.arange(i, min(i+64,len(data.items)))
        probabilities, mass, unrestricted = batch_predict(model, arm, data, ids)
        for index, p, m, u in zip(ids, probabilities, mass, unrestricted):
            predictions.append({'id':data.ids[index], 'probs':p, 'valid_mass':m, 'unrestricted_token':u,
                                'unrestricted_digit':digit_lookup.get(u)})
    torch.cuda.synchronize()
    prediction_s = time.perf_counter() - t0
    # Latency at batch one is diagnostic only and uses public prompts in a fixed ID order.
    pick = np.argsort(data.ids)[:min(32,len(data.ids))]
    latencies = []
    for index in pick:
        torch.cuda.synchronize()
        tic = time.perf_counter()
        batch_predict(model, arm, data, [int(index)])
        torch.cuda.synchronize()
        latencies.append((time.perf_counter()-tic)*1000)
    predictions.sort(key=lambda x:x['id'])
    tmp = dest.with_name(dest.name+'.tmp')
    with tmp.open('wb') as binary, gzip.GzipFile(filename='', mode='wb', fileobj=binary, mtime=0) as gz:
        with io.TextIOWrapper(gz, encoding='utf-8', newline='\n') as stream:
            for row in predictions:
                stream.write(json.dumps(row, separators=(',',':'), allow_nan=False)+'\n')
    os.replace(tmp,dest)
    if sha(path) != input_sha or sha(checkpoint) != signature['weights_sha256']:
        raise ValueError('Public data or trained weights changed during inference')
    save_json(receipt, {**signature,'blind_sha256':sha(dest),'timings':{'batch_prediction_s':prediction_s,
              'batch1_median_ms':statistics.median(latencies),'batch1_samples':len(latencies),
              'model_load_to_commit_s':time.perf_counter()-start},'cuda_peak':torch.cuda.max_memory_allocated()})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('lookup','event','transfer'))
    stage = cli.parse_args().stage
    precision()
    cfg = read(ROOT/'configs/round3.json')
    seal = verify_freeze()
    if stage != 'lookup':
        first = set(read(ROOT/'Experiments/lookup-decision.json')['passing_arms'])
        if not first or (stage == 'transfer' and not first.intersection(read(ROOT/'Experiments/event-decision.json')['passing_arms'])):
            raise ValueError(f'{stage} not triggered')
    path = ROOT/'Data'/f'{stage}_inputs.jsonl'
    input_sha = sha(path)
    data = Examples(rows(path),codec(),'cuda',cfg['context'])
    if data.targets is not None:
        raise ValueError('Labeled input supplied to blind inference')
    for seed in cfg['seeds']:
        for arm in cfg['arms']:
            commit(stage,arm,seed,data,path,input_sha,seal,'cuda')
    print(stage, 'committed',len(data.ids)*len(cfg['arms'])*len(cfg['seeds']),'public predictions',flush=True)


if __name__ == '__main__':
    main()
