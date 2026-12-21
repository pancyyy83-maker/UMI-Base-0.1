"""Cross-check stored experiments without retraining or contacting any service."""
import json
from pathlib import Path
import sys
import math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from model import build_model
from train import signature, fingerprints, schedule
from streams import ROOT,sha256,read_json


def check(phase):
    folder=ROOT/'Logs'/phase
    model_dir=ROOT/'Models'/phase
    identity=read_json(folder/'run.json')
    cfg=identity['cfg']
    done=read_json(folder/'done.json')
    assert cfg==read_json(ROOT/'configs'/f'{phase}.json')
    assert identity['fingerprints']==fingerprints(phase=='sft')
    assert done['weights_sha256']==sha256(model_dir/'best.pt')
    torch.manual_seed(cfg['seed'])
    random_model=build_model(cfg['model'])
    assert signature(random_model)==done['random_state']
    assert sum(p.numel() for p in random_model.parameters())==done['parameters']==31_605_760
    rows=[json.loads(line) for line in (folder/'curve.jsonl').read_text().splitlines() if line.strip()]
    assert rows[0]['step']==0 and rows[-1]['step']==done['steps']==cfg['steps']
    for prev,row in zip(rows,rows[1:]):
        assert row['step']>prev['step'] and row['tokens']==prev['tokens']+row['supervised']
        assert abs(row['lr']-schedule(cfg,row['step']))<1e-12
        assert math.isfinite(row['train_nll']) and math.isfinite(row['grad_norm'])
    if phase!='sft':
        assert rows[-1]['tokens']==cfg['steps']*cfg['batch']*cfg['model']['context']
    else:
        assert identity['fingerprints']['Models/pretrain/best.pt']==read_json(ROOT/'Logs/pretrain/done.json')['weights_sha256']
    selected=min((sum(r['val'][k]['nll'] for k in ('zh','en'))/2,r['step']) for r in rows[1:]
                 if 'val' in r and (r['step']%cfg['eval_every']==0 or r['step']==cfg['steps']))
    assert selected==(done['best_mean_nll'],done['best_step'])
    best=torch.load(model_dir/'best.pt',weights_only=True,map_location='cpu')
    assert best['step']==done['best_step'] and best['random_hash']==done['random_state']
    random_model.load_state_dict(best['model'])
    assert signature(random_model)!=done['random_state']
    resume=torch.load(model_dir/'resume.pt',weights_only=True,map_location='cpu')
    assert resume['step']==done['steps'] and resume['identity']==identity and resume['optimizer']['state']
    random_model.load_state_dict(resume['model'])
    assert signature(random_model)==done['final_state']
    print(phase,'verified',done['steps'],'steps',done['targets'],'targets. Best',done['best_step'])


def main():
    for phase in ('pilot','pretrain','sft'):
        check(phase)
    manifest=read_json(ROOT/'Data/sft/manifest.json')
    for path,stamp in manifest['inputs'].items():
        assert sha256(ROOT/path)==stamp
    for part,data in manifest['splits'].items():
        assert sha256(ROOT/'Data/sft'/f'{part}.jsonl')==data['sha256']
    source=read_json(ROOT/'configs/sources.json')
    for name,rec in source.items():
        assert sha256(ROOT/'Data/raw'/name)==rec[-1]
    for key,data in read_json(ROOT/'Data/tokens/manifest.json').items():
        if isinstance(data,dict):
            assert sha256(ROOT/'Data/documents'/f'{key}.jsonl')==data['documents_sha256']
    report=read_json(ROOT/'Reports/evaluation.json')
    for phase in ('pretrain','sft'):
        assert report[phase]['weights_sha256']==sha256(ROOT/'Models'/phase/'best.pt')
        for part in ('val','test'):
            for lang in ('zh','en'):
                metric=report[phase]['article_'+part][lang]
                assert abs(math.exp(metric['nll'])-metric['ppl'])<1e-6
                stats=report[phase]['assistant_'+part][lang]
                assert stats['all']['tokens']==sum(v['tokens'] for k,v in stats.items() if k!='all')
    test=read_json(ROOT/'Reports/dialogue.json')
    assert len(test['examples'])==len(read_json(ROOT/'configs/dialogue_eval.json'))==28
    assert test['prompt_sha256']==sha256(ROOT/'configs/dialogue_eval.json')
    print('Verified all source, model, optimizer, tokenizer, full split, protocol and evaluation identities.')


if __name__=='__main__':
    main()
