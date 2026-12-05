"""Score all committed round-three predictions and apply the preregistered gates on CPU."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile


ROOT = Path(__file__).resolve().parents[1]
ARMS = ('vocab', 'digits', 'content', 'position')
SEEDS = (17, 41, 73)
DIGITS = tuple('0123')
TASKS = ('actor', 'patient', 'lookup')
PANELS = {'lookup': ('lookup', 'permuted', 'remapped'), 'event': ('active',),
          'transfer': ('old_active', 'new_active', 'old_passive', 'new_passive', 'old_focus', 'new_focus')}
BOOTSTRAP_SEED, BOOTSTRAP_N = 20261203, 10000
VERBS = {'helped': 'help', 'called': 'call', 'followed': 'follow'}
NAME = r"[A-Za-z][A-Za-z'-]*(?: [A-Za-z][A-Za-z'-]*)*"
STORIES = (
    ('passive', r'(?P<patient>.+?) was (?P<verb>helped|called|followed) by (?P<actor>.+?)\.'),
    ('focus', r'It was (?P<patient>.+?) that (?P<actor>.+?) (?P<verb>helped|called|followed)\.'),
    ('active', r'(?P<actor>.+?) (?P<verb>helped|called|followed) (?P<patient>.+?)\.'),
)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def file_sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def json_bytes(value, compact=False):
    options = {'separators': (',', ':')} if compact else {'indent': 2}
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, **options) + '\n').encode('utf-8')


def atomic_write(path, blob):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.'+path.name+'-', delete=False) as tmp:
        name = Path(tmp.name)
        try:
            tmp.write(blob)
        except BaseException:
            tmp.close()
            name.unlink(missing_ok=True)
            raise
    try:
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)
    return digest(blob)


def write_rows(path, rows):
    raw = b''.join(json_bytes(r, compact=True) for r in rows)
    if path.suffix == '.gz':
        out = io.BytesIO()
        with gzip.GzipFile(fileobj=out, filename='', mode='wb', mtime=0) as stream:
            stream.write(raw)
        raw = out.getvalue()
    return atomic_write(path, raw)


def parse_rows(blob):
    return [json.loads(line) for line in blob.decode('utf-8-sig').splitlines()]


def id_index(items, label):
    by_id = {r['id']: r for r in items}
    check(len(by_id) == len(items) and items and all(isinstance(i, str) and i for i in by_id), f'{label}: empty/duplicate ID')
    return by_id


def parse_prompt(prompt):
    lines = prompt.split('\n')
    check(len(lines) in (2, 3) and lines[0].startswith('Cast: ') and lines[0].endswith('.'), 'Invalid cast header')
    display, by_digit = [], {}
    for entry in lines[0][6:-1].split(', '):
        match = re.fullmatch(f'([0-3]) ({NAME})', entry)
        check(match is not None, f'Invalid displayed cast entry {entry!r}')
        d, name = match.groups()
        check(d not in by_digit and name not in by_digit.values(), 'Repeated cast number or name')
        display.append(d)
        by_digit[d] = name
    check(set(by_digit) == set(DIGITS), 'All four printed numbers are required')
    actor = patient = verb = story = None
    syntax = 'lookup'
    if len(lines) == 3:
        check(lines[1].startswith('Story: '), 'Invalid story line')
        story = lines[1][7:]
        for syntax, pattern in STORIES:
            match = re.fullmatch(pattern, story)
            if match:
                actor, patient, verb = match['actor'], match['patient'], VERBS[match['verb']]
                break
        check(actor in by_digit.values() and patient in by_digit.values() and actor != patient, f'Invalid event {story!r}')
    question = lines[-1]
    if question == 'First actor? 0-3 cast=' or question == 'First patient? 0-3 cast=':
        task = question[6:question.index('?')]
        check(story is not None, 'Role question lacks an event')
        target = actor if task == 'actor' else patient
    else:
        match = re.fullmatch(f'Number of ({NAME})\\? 0-3 cast=', question)
        check(match is not None and match[1] in by_digit.values(), f'Invalid lookup query {question!r}')
        task, target = 'lookup', match[1]
    cast = [by_digit[d] for d in DIGITS]
    return {'answer': str(cast.index(target)), 'task': task, 'cast': cast, 'display_order': display,
            'target_name': target, 'actor': actor, 'patient': patient, 'story': story, 'verb': verb, 'syntax': syntax}


def ordered_names(row):
    return [row['cast'][int(d)] for d in row['display_order']]


def match_meta(a, b, keys, context):
    for k in keys:
        check(a[k] == b[k], f'{context}: inconsistent {k}')


def audit_question_set(stage, public, keys, case_count):
    check(set(public) == set(keys), 'Sealed key/public IDs differ')
    records, cases, balance = {}, defaultdict(dict), defaultdict(Counter)
    for ident, k in keys.items():
        prompt = public[ident]
        check(set(prompt) == {'id', 'prompt'} and isinstance(prompt['prompt'], str), f'{ident}: public fields')
        parsed = parse_prompt(prompt['prompt'])
        for field, value in parsed.items():
            if field in k or field in ('answer', 'task'):
                check(k[field] == value, f'{ident}: public parse disagrees with key {field}')
        panel, case, member = k['panel'], k['case_id'], k['member']
        check(panel in PANELS[stage] and isinstance(case, str) and case and type(member) is int and member in (0, 1), ident)
        task = parsed['task']
        expected_syntax = 'lookup' if stage == 'lookup' else panel.split('_')[-1]
        check(parsed['syntax'] == expected_syntax, f'{ident}: panel/syntax discrepancy')
        if stage == 'lookup':
            check(task == 'lookup' and member == 0, f'{ident}: invalid pure lookup')
        case_rows = cases[panel, case]
        check((member, task) not in case_rows, f'{ident}: duplicate case member/task')
        row = {'id': ident, 'prompt': prompt['prompt'], 'panel': panel, 'case_id': case, 'member': member, **parsed}
        case_rows[member, task] = row
        records[ident] = row
        slot = str(parsed['display_order'].index(parsed['answer']))
        balance[panel, member, task][parsed['answer'], slot] += 1
    case_sets = {p: {case for panel, case in cases if p == panel} for p in PANELS[stage]}
    check(all(len(c) == case_count for c in case_sets.values()) and len({frozenset(c) for c in case_sets.values()}) == 1,
          'Panel case identities/counts differ')
    diagnostics = {}
    for (panel, member, task), cross in sorted(balance.items()):
        digits = {d: sum(cross[d, s] for s in DIGITS) for d in DIGITS}
        positions = {s: sum(cross[d, s] for d in DIGITS) for s in DIGITS}
        # The fixture-sized cases are allowed to differ by one, as are any integer marginals.
        for counts in (digits, positions):
            check(sum(counts.values()) == case_count and max(counts.values()) - min(counts.values()) <= 1,
                  f'{panel}/{member}/{task}: unbalanced target digits or display positions')
        cells = [cross[d, s] for d in DIGITS for s in DIGITS]
        check(max(cells)-min(cells) <= 1, f'{panel}/{member}/{task}: imbalanced digit by display position')
        diagnostics[f'{panel}/{member}/{task}'] = {'digits': digits, 'display_positions': positions,
                'digit_by_display_position': [[cross[d, s] for s in DIGITS] for d in DIGITS]}
    mapping, reverse_mapping = {}, {}
    for case in sorted(next(iter(case_sets.values()))):
        if stage == 'lookup':
            base, perm, remap = [cases[p, case][0, 'lookup'] for p in PANELS[stage]]
            match_meta(base, perm, ('cast', 'target_name', 'answer'), 'display permutation')
            check(all(a != b for a, b in zip(base['display_order'], perm['display_order'])), 'Display permutation has a fixed point')
            match_meta(base, remap, ('target_name',), 'number remap')
            check(ordered_names(base) == ordered_names(remap) and all(a != b for a, b in zip(base['cast'], remap['cast'])),
                  'Remap must change every number while preserving displayed names')
            for row in (base, perm, remap):
                if 'lookup_name' in keys[row['id']]:
                    check(keys[row['id']]['lookup_name'] == row['target_name'], 'Incorrect lookup_name')
            continue
        for panel in PANELS[stage]:
            world = cases[panel, case]
            check(set(world) == {(m, t) for m in (0, 1) for t in TASKS}, 'Incomplete event pair')
            for m in (0, 1):
                witness = world[m, 'lookup']
                for task in TASKS:
                    row = world[m, task]
                    match_meta(row, witness, ('cast', 'display_order', 'actor', 'patient', 'verb', 'syntax', 'story'), 'world')
                    if 'lookup_name' in keys[row['id']]:
                        check(keys[row['id']]['lookup_name'] == witness['target_name'], 'Incorrect world lookup_name')
            a, b = world[0, 'lookup'], world[1, 'lookup']
            match_meta(a, b, ('cast', 'display_order', 'verb', 'target_name'), 'counterfactual')
            check(a['actor'] == b['patient'] and a['patient'] == b['actor'], 'Counterfactual roles did not reverse')
            check(Counter(re.findall(r'\w+|[^\w\s]', a['story'])) == Counter(re.findall(r'\w+|[^\w\s]', b['story'])),
                  'Counterfactual word or punctuation multiset differs')
            if stage == 'transfer':
                for key, current in world.items():
                    base = cases['old_active', case][key]
                    match_meta(current, base, ('display_order', 'verb', 'answer'), 'matched transfer design')
                    if panel.startswith('old_'):
                        match_meta(current, base, ('cast', 'actor', 'patient', 'target_name'), 'old-name transfers')
                    else:
                        for before, after in zip(base['cast'], current['cast']):
                            check(before != after and mapping.setdefault(before, after) == after
                                  and reverse_mapping.setdefault(after, before) == before, 'Inconsistent transfer name bijection')
                        check(all(mapping[base[f]] == current[f] for f in ('actor', 'patient', 'target_name')), 'Transfer role identity mismatch')
    return records, cases, {'independently_parsed_questions': len(records), 'cases_per_panel': case_count,
                           'target_balance': diagnostics, 'old_to_new_name_map': dict(sorted(mapping.items()))}


def probability(p):
    return type(p) in (float, int) and math.isfinite(p) and 0 <= p <= 1


def validate_blind(predictions, public, token_ids):
    check(predictions.keys() == public.keys(), 'Blind and public ID sets differ')
    for ident, pred in predictions.items():
        v = pred['probs']
        check(isinstance(v, list) and len(v) == 4 and all(probability(p) for p in v)
              and abs(math.fsum(v)-1) <= 2e-6, f'{ident}: invalid four-option distribution')
        mass = pred.get('valid_mass')
        check(mass is None or probability(mass), f'{ident}: invalid four-option vocabulary mass')
        full = pred.get('unrestricted_token')
        check(full is None or type(full) is int and full >= 0 or isinstance(full, str), f'{ident}: invalid unrestricted token')
        if 'unrestricted_digit' in pred:
            d = pred['unrestricted_digit']
            check(d is None or type(d) in (int, str) and str(d) in DIGITS, f'{ident}: invalid unrestricted digit')
            if full is not None:
                expected = {v: s for s, v in token_ids.items()}.get(full) if type(full) is int else (full if full in DIGITS else None)
                check(expected == (str(d) if d is not None else None), f'{ident}: inconsistent full-vocabulary argmax')


def prepare_blinds(root, stage, public, public_sha, token_ids, common_hashes):
    """This phase has no scoring key argument and opens no private input."""
    committed = {}
    train_stage = 'lookup' if stage == 'lookup' else 'event'
    for arm in ARMS:
        for seed in SEEDS:
            tag = f'{arm}-s{seed}'
            folder = root / 'Experiments' / stage / tag
            weights = root / 'Models' / f'{train_stage}-{tag}.pt'
            receipt_blob = (folder / 'receipt.json').read_bytes()
            receipt = json.loads(receipt_blob)
            frozen_blind = (folder / 'blind.jsonl.gz').read_bytes()
            hashes = {'blind_sha256': digest(frozen_blind), 'weights_sha256': file_sha(weights), 'inputs_sha256': public_sha}
            for name, expected in hashes.items():
                check(receipt[name] == expected, f'{stage}/{tag}: committed {name} differs')
            metadata = {**common_hashes, 'stage': stage, 'training_stage': train_stage, 'arm': arm, 'seed': seed,
                        'count': len(public), 'weights_file': weights.name, 'digit_token_ids': [token_ids[d] for d in DIGITS]}
            for name, expected in metadata.items():
                if name in receipt:
                    check(receipt[name] == expected, f'{stage}/{tag}: {name} differs from the actual committed input')
            pred = id_index(parse_rows(gzip.decompress(frozen_blind)), 'blind ' + tag)
            validate_blind(pred, public, token_ids)
            committed[arm, seed] = (pred, {**hashes, 'receipt_sha256': digest(receipt_blob), 'train_stage': train_stage,
                                           'checkpoint': weights.relative_to(root).as_posix()})
    return committed


def read_item(row, pred, token_ids):
    ps = pred['probs']
    # max across the fixed 0,1,2,3 order keeps the smallest printed number in an exact tie.
    i = max(range(4), key=ps.__getitem__)
    gold = int(row['answer'])
    confidence, second = sorted(ps, reverse=True)[:2]
    full = pred.get('unrestricted_token')
    full_digit = {v: d for d, v in token_ids.items()}.get(full) if type(full) is int else (full if full in DIGITS else None)
    if full is None and pred.get('unrestricted_digit') is not None:
        full_digit = str(pred['unrestricted_digit'])
    full_available = full is not None or full_digit is not None
    mass = pred.get('valid_mass')
    p_gold = ps[gold]
    nll = -math.log(p_gold) if p_gold > 0 else None
    raw_nll = nll - math.log(mass) if nll is not None and mass is not None and mass > 0 else None
    return {**row, 'predicted': str(i), 'predicted_name': row['cast'][i], 'correct': i == gold,
            'gold_display_position': row['display_order'].index(row['answer']),
            'predicted_display_position': row['display_order'].index(str(i)), 'probs': ps, 'valid_mass': mass,
            'unrestricted_token': full, 'unrestricted_digit': full_digit, 'unrestricted_available': full_available,
            'unrestricted_correct': (full_digit == row['answer']) if full_available else None,
            'gold_probability': p_gold, 'nll_nats': nll, 'raw_vocabulary_nll_nats': raw_nll,
            'brier': math.fsum((p - int(j == gold))**2 for j, p in enumerate(ps)), 'confidence': confidence,
            'margin': confidence-second, 'tied_argmax': sum(p == confidence for p in ps) > 1,
            'within_0_05_of_uniform': max(abs(p-.25) for p in ps) <= .05 + 1e-15}


def calibration(items):
    n = len(items)
    check(n > 0, 'Cannot score empty group')
    hist = [[0, 0, 0.] for _ in range(10)]
    confusion = [[0]*4 for _ in DIGITS]
    for item in items:
        confidence = item['confidence']
        b = hist[min(9, int(10*confidence))]
        b[0] += 1
        b[1] += item['correct']
        b[2] += confidence
        confusion[int(item['answer'])][int(item['predicted'])] += 1
    bins = [{'low': i/10, 'high': (i+1)/10, 'count': count, 'correct': right,
             'accuracy': right/count if count else None, 'mean_confidence': conf/count if count else None}
            for i, (count, right, conf) in enumerate(hist)]
    mean = lambda key: math.fsum(v[key] for v in items) / n
    zeros = sum(v['gold_probability'] == 0 for v in items)
    nll = None if zeros else mean('nll_nats')
    brier = mean('brier')
    full = [v for v in items if v['unrestricted_available']]
    mass = [v for v in items if v['valid_mass'] is not None]
    raw_zeros = sum(v['raw_vocabulary_nll_nats'] is None for v in mass)
    return {'total': n, 'correct': sum(v['correct'] for v in items), 'accuracy': mean('correct'),
            'nll_nats': nll, 'zero_gold_probability_count': zeros,
            'nll_minus_uniform': nll-math.log(4) if nll is not None else None,
            'brier': brier, 'brier_minus_uniform': brier-.75, 'ece_10': math.fsum(abs(right-conf) for _, right, conf in hist)/n,
            'calibration_bins': bins, 'mean_confidence': mean('confidence'), 'mean_top_two_margin': mean('margin'),
            'near_uniform_fraction': mean('within_0_05_of_uniform'), 'tie_count': sum(v['tied_argmax'] for v in items),
            'mean_gold_probability': mean('gold_probability'), 'confusion_gold_rows': confusion,
            'unrestricted_count': len(full), 'unrestricted_correct': sum(v['unrestricted_correct'] for v in full),
            'unrestricted_accuracy': sum(v['unrestricted_correct'] for v in full)/len(full) if full else None,
            'valid_mass_count': len(mass), 'mean_valid_mass': math.fsum(v['valid_mass'] for v in mass)/len(mass) if mass else None,
            'raw_zero_gold_count': raw_zeros, 'raw_vocab_nll_nats': math.fsum(v['raw_vocabulary_nll_nats'] for v in mass)/len(mass) if mass and not raw_zeros else None}


def summaries(stage, parsed_cases, items):
    cases = []
    for (panel, case), group in sorted(parsed_cases.items()):
        scored = {key: items[v['id']] for key, v in group.items()}
        if stage == 'lookup':
            row = scored[0, 'lookup']
            cases.append({'panel': panel, 'case_id': case, 'correct': row['correct'], 'answer': row['answer'],
                          'predicted': row['predicted'], 'predicted_name': row['predicted_name'], 'id': row['id']})
            continue
        members = []
        for m in (0, 1):
            a, p, lookup = [scored[m, t] for t in TASKS]
            members.append({'member': m, 'item_ids': {t: scored[m, t]['id'] for t in TASKS},
                            'gold_digits': {t: scored[m, t]['answer'] for t in TASKS},
                            'predicted_digits': {t: scored[m, t]['predicted'] for t in TASKS},
                            'actor_correct': a['correct'], 'patient_correct': p['correct'], 'lookup_correct': lookup['correct'],
                            'world_both_correct': a['correct'] and p['correct'],
                            'same_person_error': a['predicted_name'] == p['predicted_name'],
                            'swapped_roles_error': a['predicted_name'] == p['target_name'] and p['predicted_name'] == a['target_name']})
        zero, one = [m['predicted_digits'] for m in members]
        complete = all(m['world_both_correct'] for m in members)
        cases.append({'panel': panel, 'case_id': case, 'correct': complete, 'pair_correct': complete, 'members': members,
                      'correct_role_fields': sum(int(m['actor_correct']) + int(m['patient_correct']) for m in members),
                      'lookup_both_correct': all(m['lookup_correct'] for m in members),
                      'swaps_distinct_predictions': zero['actor'] == one['patient'] and zero['patient'] == one['actor'] and zero['actor'] != zero['patient'],
                      'unchanged_role_predictions': all(zero[t] == one[t] for t in ('actor', 'patient'))})
    panels = {}
    for panel in PANELS[stage]:
        rows = [v for v in items.values() if v['panel'] == panel]
        group = [v for v in cases if v['panel'] == panel]
        task_names = ('lookup',) if stage == 'lookup' else TASKS
        stats = {'cases': len(group), 'items': len(rows), 'all_items': calibration(rows), 'tasks': {}}
        for task in task_names:
            metrics = calibration([v for v in rows if v['task'] == task])
            stats['tasks'][task] = metrics
            stats[task+'_correct'], stats[task+'_total'] = metrics['correct'], metrics['total']
        if stage != 'lookup':
            members = [m for c in group for m in c['members']]
            stats.update({'pairs': len(group), 'pair_correct': sum(c['correct'] for c in group), 'worlds': len(members),
                          'world_both_correct': sum(m['world_both_correct'] for m in members),
                          'same_person_errors': sum(m['same_person_error'] for m in members),
                          'swapped_role_errors': sum(m['swapped_roles_error'] for m in members),
                          'pairs_with_distinct_reversal': sum(c['swaps_distinct_predictions'] for c in group),
                          'pairs_with_unchanged_role_predictions': sum(c['unchanged_role_predictions'] for c in group),
                          'roles': calibration([v for v in rows if v['task'] != 'lookup'])})
            stats['pair_accuracy'] = stats['pair_correct']/stats['pairs']
            stats['world_both_accuracy'] = stats['world_both_correct']/stats['worlds']
        panels[panel] = stats
    return panels, cases


def lookup_changes(parsed_cases, items):
    comparisons = []
    for _, case in sorted(k for k in parsed_cases if k[0] == 'lookup'):
        compared = {p: items[parsed_cases[p, case][0, 'lookup']['id']] for p in PANELS['lookup']}
        base = compared['lookup']
        row = {'case_id': case, 'ids': {p: r['id'] for p, r in compared.items()},
               'all_three_correct': all(r['correct'] for r in compared.values())}
        for panel in ('permuted', 'remapped'):
            other = compared[panel]
            mapped = str(other['cast'].index(base['predicted_name']))
            row[panel] = {'base_gold': base['answer'], 'intervention_gold': other['answer'], 'base_choice': base['predicted'],
                          'intervention_choice': other['predicted'], 'correct_under_both': base['correct'] and other['correct'],
                          'same_selected_name': base['predicted_name'] == other['predicted_name'], 'mapped_base_choice': mapped,
                          'tracks_printed_mapping': mapped == other['predicted'], 'gold_digit_changes': base['answer'] != other['answer'],
                          'selected_digit_changes': base['predicted'] != other['predicted'],
                          'keeps_display_position': base['predicted_display_position'] == other['predicted_display_position']}
        row['tracks_both_mappings'] = all(row[p]['tracks_printed_mapping'] for p in ('permuted', 'remapped'))
        comparisons.append(row)
    stats = {'cases': len(comparisons), 'all_three_correct': sum(c['all_three_correct'] for c in comparisons),
             'tracks_both_mappings': sum(c['tracks_both_mappings'] for c in comparisons)}
    for p in ('permuted', 'remapped'):
        stats[p] = {key: sum(c[p][key] for c in comparisons) for key in ('correct_under_both', 'same_selected_name',
                    'tracks_printed_mapping', 'gold_digit_changes', 'selected_digit_changes', 'keeps_display_position')}
    return stats, comparisons


def examples(cases, items):
    collected = []
    for panel in sorted({c['panel'] for c in cases}):
        chosen = {}
        for case in sorted((c for c in cases if c['panel'] == panel), key=lambda c: digest(c['case_id'].encode())):
            reasons = ['fully_correct' if case['correct'] else 'incorrect']
            if 'members' in case:
                if any(m['same_person_error'] for m in case['members']):
                    reasons.append('same_person')
                if any(m['swapped_roles_error'] for m in case['members']):
                    reasons.append('exchanged_roles')
                if not case['lookup_both_correct']:
                    reasons.append('incorrect_lookup')
            for reason in reasons:
                chosen.setdefault(reason, case)
        for cid in sorted({c['case_id'] for c in chosen.values()}):
            reasons = [r for r, c in chosen.items() if c['case_id'] == cid]
            case = chosen[reasons[0]]
            ids = [i for m in case['members'] for i in m['item_ids'].values()] if 'members' in case else [case['id']]
            collected.append({'panel': panel, 'case_id': cid, 'reasons': reasons, 'items': [items[i] for i in ids]})
    return collected


def primary_score(stage, panel_scores, cfg):
    if stage == 'transfer':
        return None
    panel, metric, count = ('lookup', 'lookup_correct', 'lookup_total') if stage == 'lookup' else ('active', 'pair_correct', 'pairs')
    stats = panel_scores[panel]
    required, total = cfg[f'{stage}_required'], stats[count]
    check(total == cfg[f'{stage}_count'], 'Primary panel denominator')
    return {'panel': panel, 'metric': metric, 'correct': stats[metric], 'total': total, 'required': required, 'passed': stats[metric] >= required}


def passing_arms(stage, results):
    if stage == 'transfer':
        return []
    return [arm for arm in ARMS if all(results[arm, seed]['primary']['passed'] for seed in SEEDS)]


def paired_intervals(outcomes, panels, seeds=SEEDS, draws=BOOTSTRAP_N):
    import numpy as np
    all_stats = {}
    for panel in panels:
        ids = sorted(outcomes['content', seeds[0]][panel])
        check(ids, 'No cases for paired uncertainty')
        for arm in ARMS:
            for seed in seeds:
                check(set(ids) == outcomes[arm, seed][panel].keys(), f'{panel}: unpaired prediction cases')
        matrix = lambda arm: np.asarray([[outcomes[arm, seed][panel][c] for c in ids] for seed in seeds], dtype=np.float64)
        reference = matrix('content')
        # One draw resamples entire case clusters. A cluster contains the same three seeds for both arms.
        ix = np.random.default_rng(BOOTSTRAP_SEED).integers(len(ids), size=(draws, len(ids)))
        compared = {}
        for other in ('vocab', 'digits', 'position'):
            paired = reference-matrix(other)
            estimates = paired.mean(axis=0)[ix].mean(axis=1)*100
            bounds = np.quantile(estimates, [.025, .975], method='linear').tolist()
            compared['content_minus_'+other] = {'estimate_pp': float(paired.mean()*100), 'percentile95_pp': bounds,
                    'seed_difference_pp': {str(seed): float(gap*100) for seed, gap in zip(seeds, paired.mean(axis=1))}}
        all_stats[panel] = {'cases': len(ids), 'comparisons': compared}
    return {'unit': 'case_id, retaining every paired seed in both arms; percentile interval conditional on these seeds',
            'measure': 'lookup correctness or all four event-role fields correct; differences in percentage points',
            'rng_seed': BOOTSTRAP_SEED, 'draws': draws, 'seeds': list(seeds), 'panels': all_stats}


CSV_FIELDS = ('stage', 'arm', 'seed', 'training_stage', 'panel', 'cases', 'items', 'lookup_correct', 'lookup_total',
              'actor_correct', 'actor_total', 'patient_correct', 'patient_total', 'pair_correct', 'pairs', 'world_both_correct',
              'worlds', 'same_person_errors', 'swapped_role_errors', 'all_accuracy', 'all_nll_nats', 'all_brier', 'all_ece_10',
              'all_mean_confidence', 'all_mean_top_two_margin', 'all_near_uniform_fraction', 'all_unrestricted_correct',
              'all_unrestricted_count', 'all_mean_valid_mass', 'all_raw_vocab_nll_nats', 'primary_passed')


def scores_csv(root, stage, summaries):
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, fieldnames=CSV_FIELDS, lineterminator='\n')
    writer.writeheader()
    for (arm, seed), summary in summaries.items():
        for panel, stats in summary['panels'].items():
            row = {k: stats[k] for k in CSV_FIELDS if k in stats}
            for field, val in stats['all_items'].items():
                if 'all_'+field in CSV_FIELDS:
                    row['all_'+field] = val
            primary = summary['primary']
            writer.writerow({**row, 'stage': stage, 'arm': arm, 'seed': seed, 'training_stage': summary['train_stage'],
                             'panel': panel, 'primary_passed': primary['passed'] if primary and primary['panel'] == panel else None})
    return atomic_write(root / 'Reports' / f'{stage}-scores.csv', out.getvalue().encode('utf-8'))


def prerequisites(root, stage):
    if stage == 'lookup':
        return True, [], {}
    prior = {}
    for name in ('lookup', 'event') if stage == 'transfer' else ('lookup',):
        path = root / 'Experiments' / (name+'-decision.json')
        # An absent event decision is legitimate for a lookup failure if the caller went directly to transfer.
        if name == 'event' and not prior['lookup']['passing_arms'] and not path.exists():
            continue
        blob = path.read_bytes()
        obj = json.loads(blob)
        check(obj['stage'] == name and obj['status'] in ('scored', 'skipped_by_gate'), 'Invalid previous stage decision')
        check(isinstance(obj['passing_arms'], list) and len(set(obj['passing_arms'])) == len(obj['passing_arms']) and
              set(obj['passing_arms']) <= set(ARMS), 'Invalid previous passing arms')
        prior[name] = {'sha256': digest(blob), 'passing_arms': obj['passing_arms']}
    earlier = prior['lookup']['passing_arms']
    joint = [a for a in ARMS if a in earlier and a in prior.get('event', {}).get('passing_arms', [])]
    return bool(earlier) if stage == 'event' else bool(joint), joint, prior


def run_stage(root, stage):
    cfg = json.loads((root/'configs/round3.json').read_bytes())
    check(tuple(cfg['arms']) == ARMS and tuple(cfg['seeds']) == SEEDS, 'Unexpected configured arms/seeds')
    triggered, joint, prior = prerequisites(root, stage)
    train_stage = 'lookup' if stage == 'lookup' else 'event'
    path = root/'Experiments'/f'{stage}-decision.json'
    if not triggered:
        skipped_blinds = list((root/'Experiments'/stage).glob('*/blind.jsonl.gz'))
        weights = sorted(p.name for p in (root/'Models').glob(f'{train_stage}-*.pt'))
        check(not skipped_blinds and (stage != 'event' or not weights), 'Untriggered stage has blind predictions or newly trained event models')
        decision = {'stage': stage, 'status': 'skipped_by_gate', 'passing_arms': [], 'joint_eligible_arms': joint, 'prerequisites': prior,
                    'reason': 'No lookup arm passed all three seeds.' if stage == 'event' else 'No common arm passed both gates in all three seeds.',
                    'training': {'source_stage': train_stage, 'new_models': 0, 'available_checkpoints': weights},
                    'evaluation': {'runs_scored': 0, 'public_rows_scored': 0}, 'csv_sha256': scores_csv(root, stage, {})}
        atomic_write(path, json_bytes(decision))
        return decision
    seal_path = root/'Experiments/freeze.json'
    seal = json.loads(seal_path.read_bytes())['files']
    tok_path = root/'Data/tokenizer.json'
    token_vocab = json.loads(tok_path.read_bytes())['model']['vocab']
    token_ids = {d: token_vocab[d] for d in DIGITS}
    check(len(set(token_ids.values())) == 4, 'Four distinct single-digit token IDs are required')
    public_name, key_name = (f'Data/{stage}_{k}.jsonl' for k in ('inputs', 'key'))
    pblob = (root/public_name).read_bytes()
    public = id_index(parse_rows(pblob), 'public inputs')
    check(all(set(r) == {'id', 'prompt'} and isinstance(r['prompt'], str) for r in public.values()), 'Labeled or invalid blind inputs')
    hashes = {'tokenizer_sha256': file_sha(tok_path), 'seal_sha256': file_sha(seal_path), 'predictor_sha256': file_sha(root/'src/predict.py')}
    scorer_hash = file_sha(Path(__file__))
    for file, checksum in ((public_name, digest(pblob)), ('Data/tokenizer.json', hashes['tokenizer_sha256']),
                           ('src/score_round.py', scorer_hash), ('src/predict.py', hashes['predictor_sha256']),
                           ('configs/round3.json', file_sha(root/'configs/round3.json'))):
        check(seal[file] == checksum, 'Frozen file mismatch: '+file)
    # All twelve blind receipts and actual prediction/weight bytes must agree before any access to the private key.
    frozen = prepare_blinds(root, stage, public, digest(pblob), token_ids, hashes)
    kblob = (root/key_name).read_bytes()
    khash = digest(kblob)
    check(seal[key_name] == khash, 'Frozen key differs')
    keys = id_index(parse_rows(kblob), 'sealed answers')
    count = cfg['lookup_count' if stage == 'lookup' else 'event_count']
    records, design, data_checks = audit_question_set(stage, public, keys, count)
    all_results, case_outcomes, summary_hashes = {}, {}, {}
    for (arm, seed), (pred, receipt) in frozen.items():
        tag = f'{arm}-s{seed}'
        folder = root/'Experiments'/stage/tag
        items = {i: read_item(records[i], pred[i], token_ids) for i in sorted(records)}
        panel_scores, cases = summaries(stage, design, items)
        primary = primary_score(stage, panel_scores, cfg)
        artifacts = {'items.jsonl.gz': write_rows(folder/'items.jsonl.gz', items.values()),
                     'cases.jsonl.gz': write_rows(folder/'cases.jsonl.gz', cases),
                     'examples.json': atomic_write(folder/'examples.json', json_bytes(examples(cases, items)))}
        diagnostics = None
        if stage == 'lookup':
            diagnostics, changes = lookup_changes(design, items)
            artifacts['lookup_changes.jsonl.gz'] = write_rows(folder/'lookup_changes.jsonl.gz', changes)
        summary = {'stage': stage, 'arm': arm, 'seed': seed, 'run': tag, **receipt, 'key_sha256': khash,
                   'scorer_sha256': scorer_hash, 'panels': panel_scores, 'primary': primary, 'lookup_interventions': diagnostics,
                   'artifact_sha256': artifacts}
        if file_sha(folder/'receipt.json') != receipt['receipt_sha256'] or file_sha(folder/'blind.jsonl.gz') != receipt['blind_sha256']:
            raise ValueError(f'{tag}: committed predictions changed during scoring')
        summary_hashes[tag] = atomic_write(folder/'summary.json', json_bytes(summary))
        all_results[arm, seed] = summary
        case_outcomes[arm, seed] = {p: {r['case_id']: r['correct'] for r in cases if r['panel'] == p} for p in PANELS[stage]}
    passed = passing_arms(stage, all_results)
    if stage == 'event':
        joint = [a for a in passed if a in prior['lookup']['passing_arms']]
    checksums = {**hashes, 'inputs_sha256': digest(pblob), 'key_sha256': khash, 'scorer_sha256': scorer_hash,
                 'csv_sha256': scores_csv(root, stage, all_results), 'summary_sha256': summary_hashes}
    paired = paired_intervals(case_outcomes, PANELS[stage])
    check(file_sha(root/public_name) == digest(pblob) and file_sha(root/key_name) == khash, 'Scoring data changed during the join')
    decision = {'stage': stage, 'status': 'scored', 'passing_arms': passed, 'joint_eligible_arms': joint, 'prerequisites': prior,
                'training': {'source_stage': train_stage, 'new_models': 0 if stage == 'transfer' else len(frozen),
                             'available_checkpoints': [v[1]['checkpoint'] for v in frozen.values()]},
                'evaluation': {'runs_scored': len(frozen), 'public_rows_per_run': len(records), 'public_rows_scored': len(records)*len(frozen)},
                'primary_by_run': {f'{a}-s{s}': v['primary'] for (a, s), v in all_results.items()},
                'data_checks': data_checks, 'paired_case_comparisons': paired, **checksums,
                'definitions': {'lookup': 'Four printed numbers ranked by their conditional probability. Ties favor the smallest printed digit.',
                                'event': 'One case succeeds when actor and patient are correct in both counterfactual members.',
                                'lookup_interventions': 'Tracks the printed mapping when the selected identity remains the same after the intervention; this includes stable incorrect choices.',
                                'calibration': 'Conditional four-digit NLL (nats), unscaled multiclass Brier sum, top-label ECE in ten equal-width bins, upper endpoint inclusive only for confidence 1. Uniform NLL=ln(4), Brier=0.75. A missing NLL with zero gold probabilities denotes positive infinity.',
                                'near_uniform': 'Every option probability is within 0.05 of 0.25.',
                                'examples': 'Smallest SHA-256(case_id) per outcome class within each panel; all other cases remain in the case file.'}}
    atomic_write(path, json_bytes(decision))
    return decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=tuple(PANELS))
    decision = run_stage(ROOT, parser.parse_args().stage)
    print(json.dumps({k: decision[k] for k in ('stage', 'status', 'passing_arms', 'joint_eligible_arms')}))


if __name__ == '__main__':
    main()
