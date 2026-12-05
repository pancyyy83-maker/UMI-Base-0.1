"""Run matched blind assessments sequentially in one Python interpreter."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round_common import ROOT, read_json
from binding_eval import run_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['gate', 'transfer', 'lookup-only'])
    args = parser.parse_args()
    cfg = read_json(ROOT / 'configs/round2.json')
    if args.stage == 'gate':
        work = [('gate', f'gpt-{recipe}-s{seed}') for seed in cfg['seeds'] for recipe in cfg['recipe_priority']]
    else:
        decision = read_json(ROOT / 'Experiments/gate-decision.json')
        if args.stage == 'lookup-only':
            if not decision['lookup_diagnostic']:
                raise ValueError('Lookup-only diagnostic was not triggered')
            work = [('gate', 'gpt-lookup-only-s17')]
        else:
            recipe = decision['passing_recipe']
            if not recipe:
                raise ValueError('No recipe passed all gate seeds')
            work = [(stage, f'{kind}-{recipe}-s{seed}') for seed in cfg['seeds']
                    for kind in ('gpt', 'candidate', 'ablation') for stage in
                    (('transfer',) if kind == 'gpt' else ('gate', 'transfer'))]
    for stage, tag in work:
        print(f'Assessing {stage} {tag}', flush=True)
        result = run_checkpoint(stage, ROOT / 'Models' / f'{tag}.pt', device='cuda')
        print({p: d['pair_correct'] for p, d in result['panels'].items()}, flush=True)


if __name__ == '__main__':
    main()
