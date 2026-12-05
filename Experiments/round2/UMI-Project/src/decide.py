"""Apply the locked GPT gate and verify the paired budgets before routing any follow-up."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round_common import ROOT, read_json, write_json


def main():
    cfg = read_json(ROOT / 'configs/round2.json')
    recipes = cfg['recipe_priority']
    paired_keys = ('targets', 'natural_targets', 'role_digits', 'lookup_digits', 'steps',
                   'init_sha256', 'target_hash', 'schedule_hash', 'seal_sha256')
    result = {recipe: [] for recipe in recipes}
    matched = {}
    for seed in cfg['seeds']:
        reference = None
        for recipe in recipes:
            tag = f'gpt-{recipe}-s{seed}'
            run = read_json(ROOT / 'Experiments/runs' / tag / 'summary.json')
            score = read_json(ROOT / 'Experiments/gate' / tag / 'summary.json')['panels']['gate']
            if (score['pairs'], score['lookup_total']) != (cfg['gate_pairs'], 2 * cfg['gate_pairs']):
                raise ValueError(f'Incomplete gate for {tag}')
            fingerprints = {key: run[key] for key in paired_keys}
            if reference is not None and reference != fingerprints:
                raise ValueError(f'Unmatched optimization budget or initialization in {tag}')
            reference = fingerprints
            roles_pass = score['pair_correct'] >= cfg['gate_required']
            lookup_pass = score['lookup_correct'] >= cfg['lookup_reliable']
            result[recipe].append({'seed': seed, 'pair_correct': score['pair_correct'],
                                   'lookup_correct': score['lookup_correct'], 'roles_pass': roles_pass,
                                   'lookup_pass': lookup_pass, 'probe_eligible': lookup_pass and not roles_pass})
        matched[str(seed)] = reference
    passing = [r for r in recipes if all(x['roles_pass'] for x in result[r])]
    eligible = {r: sum(x['probe_eligible'] for x in result[r]) for r in recipes}
    probe = max(recipes, key=eligible.get)
    if not eligible[probe]:
        probe = None
    decision = {'passing_recipe': passing[0] if passing else None, 'all_passing_recipes': passing,
                'probe_recipe': probe, 'lookup_diagnostic': not passing and probe is None,
                'gate': result, 'paired_training': matched}
    path = ROOT / 'Experiments/gate-decision.json'
    if path.exists() and read_json(path) != decision:
        raise RuntimeError('A recorded gate decision differs from this independent calculation')
    write_json(path, decision)
    print({key: decision[key] for key in ('passing_recipe', 'probe_recipe', 'lookup_diagnostic')})


if __name__ == '__main__':
    main()
