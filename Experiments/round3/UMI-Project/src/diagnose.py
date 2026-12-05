"""Describe surface-order and name-choice errors in the completed round-three assessments."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_round as scoring


ROLES = ('actor', 'patient')
FIELDS = (*ROLES, 'lookup')
SENTENCE = ('semantic_correct', 'fully_reversed', 'same_person', 'other')
PAIR = ('both_semantic_correct', 'both_fully_reversed', 'other')
SYNTAX = ('active', 'passive', 'focus')
ROOT = Path(__file__).resolve().parents[1]


def check(value, message):
    if not value:
        raise ValueError(message)


def count_rate(correct, total):
    return {'count': correct, 'total': total, 'fraction': correct/total if total else None}


def table(counts, row_values, col_values):
    return {r: {c: counts[r, c] for c in col_values} for r in row_values}


def argument_order(story, cast, true_actor, true_patient):
    # Match only the body of the source sentence. Printed cast entries and the questions are excluded.
    alternatives = '|'.join(re.escape(name) for name in sorted(cast, key=len, reverse=True))
    matches = re.finditer(r'(?<![A-Za-z])(?:'+alternatives+r')(?![A-Za-z])', story)
    names = list(dict.fromkeys(match.group() for match in matches))
    check(len(names) == 2 and set(names) == {true_actor, true_patient}, f'Cannot recover both arguments in {story!r}')
    return names


def role_category(called, truth):
    if called == truth:
        return 'semantic_correct'
    if called == truth[::-1]:
        return 'fully_reversed'
    if called[0] == called[1]:
        return 'same_person'
    return 'other'


def audit_items(records, items):
    check(items.keys() == records.keys(), 'Saved scored items do not cover the public prompts')
    for ident, original in records.items():
        row = items[ident]
        for key in ('prompt', 'panel', 'case_id', 'member', 'cast', 'display_order', 'story', 'syntax', 'task',
                    'answer', 'target_name', 'actor', 'patient', 'verb'):
            check(row[key] == original[key], f'{ident}: item does not match its original {key}')
        probs = row['probs']
        check(isinstance(probs, list) and len(probs) == 4 and all(scoring.probability(v) for v in probs), ident+' probabilities')
        chosen = max(range(4), key=probs.__getitem__)
        check(str(chosen) == row['predicted'] and row['predicted_name'] == original['cast'][chosen]
              and row['correct'] == (row['predicted_name'] == original['target_name']), f'{ident}: inconsistent digit/name prediction')


def member_readout(group, member, items):
    decisions = {task: items[group[member, task]['id']] for task in FIELDS}
    source = group[member, 'actor']
    gold = tuple(source[t] for t in ROLES)
    called = tuple(decisions[t]['predicted_name'] for t in ROLES)
    surface = argument_order(source['story'], source['cast'], *gold)
    lookup = decisions['lookup']
    return {'member': member, 'story': source['story'], 'cast_by_digit': source['cast'], 'display_order': source['display_order'],
            'source_argument_order': surface, 'item_ids': {t: decisions[t]['id'] for t in FIELDS},
            'gold_digits': {t: decisions[t]['answer'] for t in FIELDS}, 'predicted_digits': {t: decisions[t]['predicted'] for t in FIELDS},
            'gold_names': {t: decisions[t]['target_name'] for t in FIELDS}, 'predicted_names': {t: decisions[t]['predicted_name'] for t in FIELDS},
            'semantic_category': role_category(called, gold), 'matches_surface_rule': list(called) == surface,
            'actor_matches_first': called[0] == surface[0], 'patient_matches_second': called[1] == surface[1],
            'distractor_choices': sum(n not in gold for n in called), 'lookup_correct': lookup['correct'],
            'lookup_target_type': next((t for t in ROLES if source[t] == lookup['target_name']), 'distractor')}


def categorize_cases(stage, design, items, saved_cases):
    saved = {(r['panel'], r['case_id']): r for r in saved_cases}
    check(len(saved) == len(saved_cases) and saved.keys() == design.keys(), 'Incomplete or duplicate case outcomes')
    result = {p: {} for p in scoring.PANELS[stage]}
    for (panel, case), group in design.items():
        prev = saved[panel, case]
        if stage == 'lookup':
            row = items[group[0, 'lookup']['id']]
            check(all(row[f] == prev[f] for f in ('id', 'answer', 'predicted', 'predicted_name', 'correct')), 'Lookup case/item disagreement')
            result[panel][case] = {'correct': row['correct']}
            continue
        members = [member_readout(group, m, items) for m in (0, 1)]
        prior_members = {m['member']: m for m in prev['members']}
        check(len(prev['members']) == 2 and set(prior_members) == {0, 1}, 'Missing official member')
        for member, row in enumerate(members):
            p = prior_members[member]
            category = row['semantic_category']
            check(all(row[k] == p[k] for k in ('item_ids', 'predicted_digits', 'gold_digits', 'lookup_correct'))
                  and p['world_both_correct'] == (category == 'semantic_correct')
                  and p['same_person_error'] == (category == 'same_person')
                  and p['swapped_roles_error'] == (category == 'fully_reversed'), f'{case}/{member}: official score disagrees')
        labels = [r['semantic_category'] for r in members]
        pair = ('both_semantic_correct' if labels == ['semantic_correct']*2 else
                'both_fully_reversed' if labels == ['fully_reversed']*2 else 'other')
        check(prev['pair_correct'] == (pair == 'both_semantic_correct'), 'Pair and field outcomes disagree')
        result[panel][case] = {'members': members, 'pair_category': pair}
    return result


def panel_summary(stage, cases):
    n = len(cases)
    if stage == 'lookup':
        return {'cases': n, 'lookup': count_rate(sum(c['correct'] for c in cases.values()), n),
                'sentences': None, 'pairs': None, 'surface_rule': None}
    members = [m for c in cases.values() for m in c['members']]
    size = len(members)
    category = Counter(m['semantic_category'] for m in members)
    pair_category = Counter(c['pair_category'] for c in cases.values())
    by_lookup = Counter((m['semantic_category'], 'correct' if m['lookup_correct'] else 'wrong') for m in members)
    lookup_type = {}
    for kind in ('actor', 'patient', 'distractor'):
        subset = [m for m in members if m['lookup_target_type'] == kind]
        lookup_type[kind] = count_rate(sum(m['lookup_correct'] for m in subset), len(subset))
    return {'cases': n, 'sentences': {k: count_rate(category[k], size) for k in SENTENCE},
            'pairs': {k: count_rate(pair_category[k], n) for k in PAIR},
            'surface_rule': {'both_role_answers': count_rate(sum(m['matches_surface_rule'] for m in members), size),
                             'actor_answer_is_first_mention': count_rate(sum(m['actor_matches_first'] for m in members), size),
                             'patient_answer_is_second_mention': count_rate(sum(m['patient_matches_second'] for m in members), size),
                             'both_members_follow_rule': count_rate(sum(all(m['matches_surface_rule'] for m in c['members']) for c in cases.values()), n)},
            'distractor_role_answers': count_rate(sum(m['distractor_choices'] for m in members), 2*size),
            'lookup': {**count_rate(sum(m['lookup_correct'] for m in members), size), 'by_target': lookup_type},
            'sentence_category_by_lookup_correctness': table(by_lookup, SENTENCE, ('correct','wrong'))}


def matched_transition(left, right, canonical):
    check(left.keys() == right.keys() == canonical.keys(), 'Transfer cases are not matched')
    changes, pair_changes, identity = Counter(), Counter(), Counter()
    for cid in left:
        a, b = left[cid], right[cid]
        pair_changes[a['pair_category'], b['pair_category']] += 1
        for index in (0, 1):
            one, two = a['members'][index], b['members'][index]
            check(one['member'] == two['member'] == index, 'Transfer counterfactual member mismatch')
            anchor = canonical[cid]['members'][index]['cast_by_digit']
            # A printed digit represents the same underlying person across matched conditions.
            # Include both distractors in the old-active reference identities.
            map_a = dict(zip(one['cast_by_digit'], anchor))
            map_b = dict(zip(two['cast_by_digit'], anchor))
            same = {}
            for t in FIELDS:
                check(map_a[one['gold_names'][t]] == map_b[two['gold_names'][t]], 'Matched semantic target differs')
                same[t] = map_a[one['predicted_names'][t]] == map_b[two['predicted_names'][t]]
                identity[t] += same[t]
            identity['both_roles'] += same['actor'] and same['patient']
            changes[one['semantic_category'], two['semantic_category']] += 1
    worlds = 2*len(left)
    return {'matched_cases': len(left), 'matched_members': worlds,
            'same_predicted_identity': {k: count_rate(identity[k], worlds) for k in (*FIELDS, 'both_roles')},
            'sentence_transition_counts': table(changes, SENTENCE, SENTENCE), 'pair_transition_counts': table(pair_changes, PAIR, PAIR)}


def transfer_comparisons(cases):
    comparisons = [(f'old_{syntax}', f'new_{syntax}') for syntax in SYNTAX]
    for names in ('old', 'new'):
        comparisons += [(f'{names}_{a}', f'{names}_{b}') for a,b in (('active','passive'), ('active','focus'), ('passive','focus'))]
    return {a+'_to_'+b: matched_transition(cases[a], cases[b], cases['old_active']) for a, b in comparisons}


def stable_examples(cases):
    ids = sorted(cases['old_active'], key=lambda c: (scoring.digest(c.encode('utf-8')), c))
    eligible = {'active_pair_correct_and_both_other_syntax_pairs_fully_reversed': [],
                'active_pair_correct_and_neither_member_semantically_correct_in_either_other_syntax': [],
                'active_pair_correct_and_neither_other_syntax_pair_complete': [], 'unconditional': ids}
    for case in ids:
        if cases['old_active'][case]['pair_category'] != 'both_semantic_correct':
            continue
        others = [cases[s][case] for s in ('old_passive', 'old_focus')]
        if all(c['pair_category'] == 'both_fully_reversed' for c in others):
            eligible['active_pair_correct_and_both_other_syntax_pairs_fully_reversed'].append(case)
        if all(m['semantic_category'] != 'semantic_correct' for c in others for m in c['members']):
            eligible['active_pair_correct_and_neither_member_semantically_correct_in_either_other_syntax'].append(case)
        if all(c['pair_category'] != 'both_semantic_correct' for c in others):
            eligible['active_pair_correct_and_neither_other_syntax_pair_complete'].append(case)
    condition, pool = next((name, values) for name, values in eligible.items() if values)
    chosen = dict.fromkeys((ids[0], pool[0]))
    return {'outcome_independent_case': ids[0], 'first_applicable_condition': condition, 'conditional_case': pool[0],
            'condition_counts': {name: len(values) for name, values in eligible.items()},
            'cases': {c: {'case_id_sha256': scoring.digest(c.encode()),
                          'panels': {p: cases[p][c] for p in scoring.PANELS['transfer']}} for c in chosen}}


def active_examples(cases):
    ordered = sorted(cases, key=lambda c: (scoring.digest(c.encode('utf-8')), c))
    groups = {'unconditional': ordered}
    for category in PAIR:
        groups[category] = [c for c in ordered if cases[c]['pair_category'] == category]
    for category in SENTENCE:
        groups['member_'+category] = [c for c in ordered if any(m['semantic_category'] == category for m in cases[c]['members'])]
    selections = {k: v[0] if v else None for k,v in groups.items()}
    return {'rule': 'Smallest SHA-256(case_id) unconditionally and within each nonempty pair or member category.',
            'case_count_by_filter': {k: len(v) for k,v in groups.items()}, 'case_id_by_filter': selections,
            'cases': {c: {'case_id_sha256': scoring.digest(c.encode()), **cases[c]} for c in sorted(set(selections.values())-{None})}}


def load_verified(path, expected, compressed=False):
    blob = path.read_bytes()
    check(scoring.digest(blob) == expected, f'Fingerprint mismatch: {path}')
    return gzip.decompress(blob) if compressed else blob


def stage_report(root, stage, decision, freeze, cfg):
    public_name, key_name = [f'Data/{stage}_{suffix}.jsonl' for suffix in ('inputs','key')]
    for filename, field in ((public_name, 'inputs_sha256'), (key_name, 'key_sha256')):
        check(decision[field] == freeze[filename], 'Frozen source and decision differ: '+filename)
    public = scoring.id_index(scoring.parse_rows(load_verified(root/public_name, decision['inputs_sha256'])), 'public')
    key = scoring.id_index(scoring.parse_rows(load_verified(root/key_name, decision['key_sha256'])), 'gold')
    qty = cfg['lookup_count' if stage == 'lookup' else 'event_count']
    records, design, _ = scoring.audit_question_set(stage, public, key, qty)
    model_runs = {}
    expected_runs = {f'{a}-s{s}' for a in scoring.ARMS for s in scoring.SEEDS}
    check(set(decision['summary_sha256']) == expected_runs, 'Incomplete official stage summaries')
    for arm in scoring.ARMS:
        for seed in scoring.SEEDS:
            tag = f'{arm}-s{seed}'
            folder = root/'Experiments'/stage/tag
            summary_sha = decision['summary_sha256'][tag]
            summary = json.loads(load_verified(folder/'summary.json', summary_sha))
            check(summary['stage'] == stage and summary['arm'] == arm and summary['seed'] == seed
                  and summary['inputs_sha256'] == decision['inputs_sha256'] and summary['key_sha256'] == decision['key_sha256'],
                  'Invalid provenance for '+tag)
            filenames = ('items.jsonl.gz', 'cases.jsonl.gz')
            artefacts = summary['artifact_sha256']
            raw_items, saved_cases = [scoring.parse_rows(load_verified(folder/n, artefacts[n], compressed=True)) for n in filenames]
            items = scoring.id_index(raw_items, 'scored fields')
            audit_items(records, items)
            cases = categorize_cases(stage, design, items, saved_cases)
            panels = {p: panel_summary(stage, cases[p]) for p in scoring.PANELS[stage]}
            for pname, report in panels.items():
                official = summary['panels'][pname]
                check(report['lookup']['count'] == official['lookup_correct'] and report['lookup']['total'] == official['lookup_total'], 'Official lookup totals differ')
                if stage != 'lookup':
                    check(official['cases'] == report['cases'] and report['pairs']['both_semantic_correct']['count'] == official['pair_correct']
                          and all(report['sentences'][k]['count'] == official[f] for k, f in [('semantic_correct','world_both_correct'),
                                  ('same_person','same_person_errors'),('fully_reversed','swapped_role_errors')]), 'Official semantic totals differ')
            model_runs[tag] = {'arm': arm, 'seed': seed, 'panels': panels,
                               'transfer_comparisons': transfer_comparisons(cases) if stage == 'transfer' else None,
                               'matched_examples': stable_examples(cases) if stage == 'transfer' else None,
                               'event_examples': active_examples(cases['active']) if stage == 'event' else None,
                               'verified_sha256': {'summary.json': summary_sha, **{name: artefacts[name] for name in filenames}}}
    return {'status': 'scored', 'public_inputs_sha256': decision['inputs_sha256'], 'scoring_key_sha256': decision['key_sha256'], 'runs': model_runs}


def build_report(root):
    cfg = json.loads((root/'configs/round3.json').read_bytes())
    freeze_path = root/'Experiments/freeze.json'
    frozen = json.loads(freeze_path.read_bytes())['files']
    stages = {}
    passing = {}
    for stage in scoring.PANELS:
        expected = stage == 'lookup' or (stage == 'event' and bool(passing.get('lookup'))) or (
            stage == 'transfer' and bool(set(passing.get('lookup', ())) & set(passing.get('event', ()))))
        path = root/'Experiments'/f'{stage}-decision.json'
        if not expected and not path.exists():
            stages[stage] = {'status':'skipped_by_gate','runs': None, 'decision_sha256': None}
            continue
        metadata = path.read_bytes()
        decision = json.loads(metadata)
        check(decision['stage'] == stage and ((expected and decision['status'] == 'scored') or
              (not expected and decision['status'] == 'skipped_by_gate' and not decision['passing_arms'])), 'Stage decision/gate status differs: '+stage)
        passing[stage] = decision['passing_arms']
        stages[stage] = stage_report(root, stage, decision, frozen, cfg) if expected else {'status': 'skipped_by_gate', 'runs': None}
        stages[stage]['decision_sha256'] = scoring.digest(metadata)
    return {'classification': 'Post hoc descriptive error analysis of fixed scored predictions.',
            'source_freeze_sha256': scoring.file_sha(freeze_path), 'analysis_script_sha256': scoring.file_sha(Path(__file__)),
            'definitions': {
                'sentence_categories': 'Two true distinct roles. Semantic_correct means both match. Fully_reversed means both exchanged. Same_person means identical answers. Other includes every remaining assignment.',
                'pair_categories': 'Both counterfactual members semantic_correct, both fully_reversed, or the remaining combinations.',
                'surface_rule': 'First distinct cast name in the original story body predicts actor; second predicts patient. Count both matches and each field separately.',
                'distractor': 'Either of the two cast identities absent from the original story.',
                'lookup': 'Scored independently of role accuracy; event counts can also be broken down by what the prompt asks to look up.',
                'transitions': 'Same case and counterfactual member; matrices run from source rows to destination columns. Full names including distractors map by the matched old-to-new bijection before checking identity retention.',
                'examples': 'One unconditional SHA-256(case_id) minimum across all conditions and runs. A second minimum is selected by the first nonempty prespecified outcome filter, with every candidate count shown. Each displayed case includes both members and all six panels.',
                'scope': 'Counts describe these stored predictions. There is no additional model fit, seed selection or promotion test.'},
            'stages': stages}


def self_test():
    import tempfile
    from test_score import StageFilesTests, fixture, scored

    overrides = {}
    for name in ('old','new'):
        for syntax in ('passive','focus'):
            for m in (0, 1):
                overrides[f'{name}_{syntax}-{m}-actor'] = str(1-m)
                overrides[f'{name}_{syntax}-{m}-patient'] = str(m)
    overrides.update({'new_active-0-actor':'2','new_active-0-patient':'2','new_active-1-actor':'3'})
    _, saved, items, design, _ = scored('transfer', overrides)
    p, k = fixture('transfer')
    records, _, _ = scoring.audit_question_set('transfer', p, k, 1)
    audit_items(records, items)
    c = categorize_cases('transfer', design, items, saved)
    for panel in ('old_active', 'old_passive', 'old_focus'):
        a = panel_summary('transfer', c[panel])
        check(a['surface_rule']['both_role_answers']['count'] == 2, 'Surface rule fixture')
        category = 'semantic_correct' if panel == 'old_active' else 'fully_reversed'
        check(a['sentences'][category]['count'] == 2 and a['pairs']['both_'+category]['count'] == 1, 'Complementary sentence/pair fixture')
        check(a['lookup']['count'] == 2, 'Lookup independence fixture')
    a = panel_summary('transfer', c['new_active'])
    check(a['sentences']['same_person']['count'] == a['sentences']['other']['count'] == 1, 'All four exclusive categories')
    t = transfer_comparisons(c)
    check(t['old_active_to_old_passive']['sentence_transition_counts']['semantic_correct']['fully_reversed'] == 2, 'Syntax transition')
    check(t['old_active_to_new_active']['same_predicted_identity']['patient']['count'] == 1 and
          t['old_active_to_new_active']['same_predicted_identity']['actor']['count'] == 0, 'Bijection and incorrect identity retention')
    e = stable_examples(c)
    check(e['first_applicable_condition'].endswith('fully_reversed') and len(e['cases']['c1']['panels']) == 6, 'Matched example')
    e = active_examples(c['new_active'])
    check(e['case_id_by_filter']['unconditional'] == e['case_id_by_filter']['member_same_person'] == 'c1'
          and e['case_id_by_filter']['both_fully_reversed'] is None, 'Active case selection')
    with tempfile.TemporaryDirectory() as dirname:
        root = Path(dirname)
        StageFilesTests().write_fixture(root)
        for stage in scoring.PANELS:
            scoring.run_stage(root, stage)
        result = build_report(root)
        one = result['stages']['transfer']['runs']['content-s17']['panels']
        check(one['old_active']['surface_rule']['both_role_answers']['count'] == 2 and
              one['old_passive']['surface_rule']['both_role_answers']['count'] == 0, 'Reading scored files end-to-end')
        # Mutate a fixture artifact; the diagnosis must detect it before processing any changed rows.
        artifact = root/'Experiments/lookup/content-s17/items.jsonl.gz'
        artifact.write_bytes(b'fixture corruption')
        try:
            build_report(root)
        except ValueError as err:
            check('Fingerprint' in str(err), 'Wrong corruption failure')
        else:
            raise AssertionError('Uncommitted fixture artifact accepted')
    print('Passed four mutually exclusive roles, both pair outcomes, surface order, cross-name/syntax identity, stable illustration and file-integrity fixtures.')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--self-test', action='store_true', help='Run hand-written fixtures in a temporary project.')
    args = cli.parse_args()
    if args.self_test:
        self_test()
        return
    report = build_report(ROOT)
    path = ROOT/'Reports/error-patterns.json'
    checksum = scoring.atomic_write(path, scoring.json_bytes(report))
    print(f'{path} {checksum}')


if __name__ == '__main__':
    main()
