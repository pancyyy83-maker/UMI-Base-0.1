"""Frozen-model blind readout, independent book scoring, decoding latency and generations."""
import argparse
import gzip
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate import continue_text, load_checkpoint, predict_next
from streams import ROOT, TOKEN_DIR, boundaries, corpus_score, read_json, sha256, write_json


@torch.inference_mode()
def blind_panel(model, tok, input_path, out, *, bf16=True):
    with input_path.open(encoding='utf-8') as f:
        public=[json.loads(line) for line in f if line.strip()]
    assert len({row['id'] for row in public})==len(public)
    if any(set(row)-{'id','prompt','choices'} for row in public):
        raise ValueError('Blind input unexpectedly contains additional fields')
    digit_ids={str(i):tok.encode(str(i),add_special_tokens=False).ids for i in range(10)}
    if not all(len(v)==1 for v in digit_ids.values()):
        raise ValueError('Answer codes need one token each')
    batches=[]
    for row in public:
        ids=tok.encode(row['prompt'],add_special_tokens=False).ids
        if not 0<len(ids)<=model.cfg['context']:
            raise ValueError(f"Prompt length {len(ids)} for {row['id']}")
        for choice in row['choices']:
            if tok.encode(row['prompt']+choice,add_special_tokens=False).ids != ids+digit_ids[choice]:
                raise ValueError('Tokenization changes at response boundary')
        batches.append((len(ids),row,ids))
    batches.sort(key=lambda item:item[0]); pad=tok.token_to_id('<pad>')
    tmp=out.with_suffix('.tmp')
    with gzip.open(tmp,'wt',encoding='utf-8') as writer:
        for i in range(0,len(batches),64):
            part=batches[i:i+64]; length=part[-1][0]
            tokens=torch.tensor([ids+[pad]*(length-n) for n,_,ids in part],device='cuda')
            last=torch.tensor([n-1 for n,_,_ in part],device='cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=bf16):
                logits=model(tokens)[torch.arange(len(part),device='cuda'),last].float()
            all_probs=logits.softmax(-1).cpu().numpy()
            for j,(_,row,_) in enumerate(part):
                used=np.array([digit_ids[d][0] for d in row['choices']])
                vals=all_probs[j,used].astype(np.float64); mass=float(vals.sum())
                pred={'id':row['id'],'choices':row['choices'],'probs':(vals/mass).tolist(),
                      'valid_mass':mass,'unrestricted_id':int(all_probs[j].argmax())}
                writer.write(json.dumps(pred,separators=(',',':'))+'\n')
    tmp.replace(out)
    return {'rows':len(batches),'min_prompt_tokens':batches[0][0],'max_prompt_tokens':batches[-1][0],
            'input_sha256':sha256(input_path),'predictions_sha256':sha256(out)}


@torch.inference_mode()
def latency(model, ids):
    length=min(96,model.cfg['context'])
    x=torch.tensor([ids[:length]],device='cuda',dtype=torch.long)
    samples=[]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for i in range(60):
            torch.cuda.synchronize(); start=time.perf_counter()
            model(x)[0,-1].argmax()
            torch.cuda.synchronize(); ms=(time.perf_counter()-start)*1000
            if i>=10:
                samples.append(ms)
    return {'batch':1,'context_tokens':length,'warmups':10,'measurements':len(samples),
            'p50_ms':statistics.median(samples),'p95_ms':float(np.quantile(samples,.95)),
            'mean_ms':statistics.mean(samples),'raw_ms':samples,'kv_cache':False}


def ngram_stats(ids):
    def fractions(n):
        grams=list(zip(*(ids[k:] for k in range(n))))
        return len(set(grams))/len(grams) if grams else None
    d2=fractions(2); d4=fractions(4)
    return {'generated_tokens':len(ids),'distinct_bigram_ratio':d2,
            'repeated_4gram_fraction':None if d4 is None else 1-d4}


def one(weights, panel, prompts):
    tag=weights.stem; target=ROOT/'Experiments/evaluation'/tag; target.mkdir(exist_ok=True,parents=True)
    model,tok=load_checkpoint(weights); cfg=model.cfg
    torch.cuda.reset_peak_memory_stats(); begin=time.perf_counter()
    test=TOKEN_DIR/'natural_test.bin'; eos=tok.token_to_id('<eos>')
    spans=boundaries(test,eos)
    per_chapter=[corpus_score(model,test,cfg['context'],cfg['microbatch'],[span]) for span in spans]
    count=sum(c['tokens'] for c in per_chapter)
    nll=sum(c['tokens']*c['nll'] for c in per_chapter)/count
    natural={'nll':nll,'ppl':float(np.exp(nll)),'tokens':count,
             'top1':sum(c['tokens']*c['top1'] for c in per_chapter)/count,'per_chapter':per_chapter}
    timed=latency(model,np.memmap(test,dtype='<u2',mode='r').astype(np.int64).tolist())
    samples=[]
    for i,prompt in enumerate(prompts):
        for mode,temp in [('greedy',0.),('sample',cfg['generation_temperature'])]:
            ts=time.perf_counter()
            result=continue_text(model,tok,prompt,cfg['generation_tokens'],cfg['generation_seed']+i,temp,cfg['generation_top_k'])
            result.update(mode=mode,seed=cfg['generation_seed']+i,temperature=temp,
                          top_k=cfg['generation_top_k'],elapsed_s=time.perf_counter()-ts,
                          **ngram_stats(result['ids']))
            samples.append(result)
    write_json(target/'generations.json',samples)
    panel_stats=blind_panel(model,tok,panel,target/'blind.jsonl.gz')
    summary={'run':tag,'weights_sha256':sha256(weights),'natural_test':natural,'test_chapters':len(spans),
             'latency':timed,'next_token_example':predict_next(model,tok,prompts[0]),'panel':panel_stats,
             'wall_seconds':time.perf_counter()-begin,'peak_allocated_bytes':torch.cuda.max_memory_allocated()}
    write_json(target/'language.json',summary)
    print(f"{tag}: test book NLL {natural['nll']:.4f}, {panel_stats['rows']} blind predictions",flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--checkpoint',type=Path,help='Defaults to all formal checkpoints')
    args=cli.parse_args(); cfg=read_json(ROOT/'configs/round1.json')
    paths=[args.checkpoint] if args.checkpoint else [ROOT/'Models'/f'{k}-{f}-s{s}.pt'
        for f in ('full','half') for s in cfg['seeds'] for k in ('gpt','candidate','ablation')]
    if any(not p.exists() for p in paths):
        raise RuntimeError('Complete the requested training matrix before evaluation')
    panel=ROOT/'Data/panel/inputs.jsonl'; prompts=read_json(ROOT/'configs/generation-prompts.json')
    for path in paths:
        one(path,panel,prompts)


if __name__=='__main__':
    main()
