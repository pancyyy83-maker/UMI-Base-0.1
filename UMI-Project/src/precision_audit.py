"""Post-hoc precision sensitivity: score the same frozen full-data checkpoints at FP32."""
import collections
import csv
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from evaluate import blind_panel
from generate import load_checkpoint
from score_structure import read_jsonl, score_panel, write_outputs
from streams import ROOT, read_json, write_json
from train import telemetry


def main():
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32=False
    root=ROOT/'Experiments/precision_audit'; root.mkdir(exist_ok=True,parents=True)
    hard='new_name_new_syntax'; public=ROOT/'Data/panel/inputs.jsonl'; cfg=read_json(ROOT/'configs/round1.json')
    tags=[f'{kind}-full-s{seed}' for kind in ('gpt','candidate','ablation') for seed in cfg['seeds']]
    start=time.perf_counter(); torch.cuda.reset_peak_memory_stats()
    with telemetry(root/'gpu.csv'):
        # Stage all outputs from public prompts before joining the key on the CPU.
        for tag in tags:
            folder=root/tag; folder.mkdir(exist_ok=True)
            model,tok=load_checkpoint(ROOT/'Models'/f'{tag}.pt')
            blind_panel(model,tok,public,folder/'blind.jsonl.gz',bf16=False)
        inferred=time.perf_counter()-start
        key=list(read_jsonl(ROOT/'Data/panel/key.jsonl'))
        ids={r['id'] for r in key if r['field']=='answer' and r['quadrant']==hard}
        rows=[]
        for tag in tags:
            folder=root/tag; official=ROOT/'Experiments/evaluation'/tag
            preds=list(read_jsonl(folder/'blind.jsonl.gz')); result=score_panel(key,preds); write_outputs(folder,*result)
            summaries=[read_json(official/'summary.json'),result[0]]
            old=list(read_jsonl(official/'blind.jsonl.gz'))
            rows_for_precision=[]
            for precision,entries,summary in zip(('BF16','FP32'),(old,preds),summaries):
                subset={r['id']:r for r in entries if r['id'] in ids}
                decisions={i:r['choices'][r['probs'].index(max(r['probs']))] for i,r in subset.items()}
                tied=sum(r['probs'].count(max(r['probs']))>1 for r in subset.values())
                group=summary['by_quadrant'][hard]
                row={'run':tag,'precision':precision,'ties':tied,'worlds':group['worlds'],
                     'complete_correct':group['structure']['correct'],'pair_correct':group['pair_both']['correct'],
                     'pairs':group['pair_both']['total'],'answer_accuracy':group['answer']['accuracy'],
                     'answer_nll':group['answer']['nll']}
                rows_for_precision.append((row,decisions))
            old_decisions=rows_for_precision[0][1]
            for row,decisions in rows_for_precision:
                row['different_from_bf16']=sum(old_decisions[k]!=v for k,v in decisions.items()); rows.append(row)
    with (ROOT/'Reports/precision-audit.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    write_json(root/'receipt.json',{'post_hoc':True,'training_tokens':0,'matmul_precision':torch.get_float32_matmul_precision(),
               'runs':len(tags),'blind_predictions':len(tags)*len(key),'inference_wall_s':inferred,'inference_and_scoring_wall_s':time.perf_counter()-start,
               'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated()})
    print('Full-data paired precision audit completed:',len(tags),'models;',len(rows),'paired summary rows')


if __name__=='__main__':
    main()
