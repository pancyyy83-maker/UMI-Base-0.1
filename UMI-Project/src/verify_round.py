"""Verify archive, data, every checkpoint and optimizer, scores, and a sampled continuation."""
import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from generate import continue_text, load_checkpoint
from model_factory import LanguageModel
from streams import ROOT, TOKEN_DIR, read_json, sha256, write_json
from train import fingerprint, make_optimizer, setup


def check_archive(source):
    with (ROOT/'Research/archive-files.csv').open(encoding='utf-8-sig',newline='') as f:
        expected={r['archive_relative_path']:r for r in csv.DictReader(f)}
    actual={p.relative_to(source).as_posix():p for p in source.rglob('*') if p.is_file()}
    assert expected.keys()==actual.keys(), 'Historical archive file list changed'
    for name, path in actual.items():
        assert sha256(path)==expected[name]['sha256'], name
    return len(actual)


def run():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--archive',type=Path,help='Optionally recheck every historical byte and path')
    args=cli.parse_args(); checks={}; seal=read_json(ROOT/'Experiments/round1/freeze.json')
    for f in seal['files']:
        assert sha256(ROOT/f['path'])==f['sha256'], f['path']
    checks['frozen_files']=len(seal['files'])
    if args.archive:
        checks['unchanged_archive_files']=check_archive(args.archive)
    data=read_json(ROOT/'Data/data_manifest.json')
    for entry in [*data['streams'].values(),data['tokenizer'],data['chapter_file']]:
        assert sha256(ROOT/'Data'/entry['path'])==entry['sha256']
    for book in data['sources']:
        assert sha256(ROOT/'Data'/book['raw_path'])==book['raw_sha256']
    checks['streams']=len(data['streams']); checks['verified_raw_books']=len(data['sources'])
    cfg=read_json(ROOT/'configs/round1.json')
    required={f'{model}-{f}-s{seed}' for model in ('gpt','candidate','ablation')
              for f in ('full','half') for seed in cfg['seeds']}
    required.add('pilot-gpt-full-s101')
    assert {p.stem for p in (ROOT/'Models').glob('*.pt')}==required
    tokens=0; predictions=0; generations=0; checkpoints=[]
    for tag in sorted(required):
        folder=ROOT/'Experiments/runs'/tag; profile=read_json(folder/'config.json')
        summary=read_json(folder/'summary.json'); kind=profile['kind']; actual=profile['actual']
        for name,digest in profile['source'].items():
            assert sha256(ROOT/'src'/name)==digest,(tag,name)
        for name,digest in profile['data'].items():
            assert sha256(TOKEN_DIR/name)==digest,(tag,name)
        weights=ROOT/'Models'/f'{tag}.pt'; assert sha256(weights)==summary['weights_sha256']
        setup(profile['seed']); fresh=LanguageModel(actual,kind)
        assert fingerprint(fresh)==summary['init_sha256'], tag
        final,tok=load_checkpoint(weights,'cpu')
        assert fingerprint(final)==summary['final_tensor_sha256']!=summary['init_sha256'], tag
        resume=torch.load(folder/'resume.pt',map_location='cpu',weights_only=True)
        fresh.load_state_dict(resume['model'],strict=True)
        assert all(torch.equal(a,b) for a,b in zip(final.parameters(),fresh.parameters())),tag
        optimizer=make_optimizer(fresh,actual); optimizer.load_state_dict(resume['optimizer'])
        steps=summary['steps']
        assert len(optimizer.state)==len(list(fresh.parameters()))
        assert all(int(s['step'].item())==steps and torch.isfinite(s['exp_avg']).all() for s in optimizer.state.values())
        rows=[json.loads(line) for line in (ROOT/'Logs'/f'{tag}.jsonl').read_text().splitlines()]
        assert len(rows)==steps and rows==resume['history'] and resume['validation']==summary['validation']
        assert rows[-1]['tokens_seen']==summary['tokens'] and summary['steps']==profile['steps_to_run']
        checkpoints.append(tag)
        if tag.startswith('pilot-'):
            continue
        tokens+=summary['tokens']; ev=ROOT/'Experiments/evaluation'/tag
        language=read_json(ev/'language.json'); score=read_json(ev/'summary.json')
        assert language['weights_sha256']==sha256(weights)
        assert language['panel']['predictions_sha256']==sha256(ev/'blind.jsonl.gz')
        assert language['panel']['input_sha256']==sha256(ROOT/'Data/panel/inputs.jsonl')
        assert language['natural_test']['tokens']==30766 and score['all']['worlds']==640
        with gzip.open(ev/'blind.jsonl.gz','rt',encoding='utf-8') as f:
            ids={json.loads(line)['id'] for line in f}
        assert len(ids)==5760; predictions+=len(ids)
        samples=read_json(ev/'generations.json'); assert len(samples)==8
        for sample in samples:
            assert tok.decode(sample['ids'],skip_special_tokens=False)==sample['continuation']
        generations+=len(samples)
    oracle=read_json(ROOT/'Experiments/evaluation/oracle/summary.json')['all']
    assert oracle['structure']['correct']==640 and oracle['pair_both']['correct']==320
    comparison=read_json(ROOT/'Reports/comparison.json')
    assert comparison['matched_design']['passed'] and comparison['formal_totals']['tokens']==tokens==23592960
    tag='candidate-full-s17'; model,tok=load_checkpoint(ROOT/'Models'/f'{tag}.pt')
    example=read_json(ROOT/'Experiments/evaluation'/tag/'generations.json')[1]
    reproduced=continue_text(model,tok,example['prompt'],cfg['generation_tokens'],example['seed'],example['temperature'],example['top_k'])
    assert reproduced['ids']==example['ids'],'Sampled GPU continuation changed'
    checks.update(checkpoints_with_random_init_final_and_restored_optimizer=checkpoints,formal_training_tokens=tokens,
                  unique_predictions_counted_per_run=predictions,generated_continuations_decoded=generations,
                  reproduced_gpu_sample_tokens=len(example['ids']),oracle_complete=oracle['structure']['correct'],
                  fair_batch_and_initialization_checks=comparison['matched_design']['passed'])
    precision_root=ROOT/'Experiments/precision_audit'
    if precision_root.exists():
        with (ROOT/'Reports/precision-audit.csv').open(encoding='utf-8-sig',newline='') as f:
            precision_rows=list(csv.DictReader(f))
        assert len(precision_rows)==18
        for row in precision_rows:
            base=precision_root if row['precision']=='FP32' else ROOT/'Experiments/evaluation'
            hard=read_json(base/row['run']/'summary.json')['by_quadrant']['new_name_new_syntax']
            assert hard['pair_both']['correct']==int(row['pair_correct'])
            assert hard['structure']['correct']==int(row['complete_correct'])
        checks['precision_audit_runs']=read_json(precision_root/'receipt.json')['runs']
    write_json(ROOT/'Reports/verification.json',checks)
    print(f'OK: {len(checkpoints)} weight/optimizer pairs, {tokens} formal tokens, {predictions} blind predictions, {generations} generations, GPU continuation reproduced')


if __name__=='__main__':
    run()
