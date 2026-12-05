"""Hand-written scoring fixtures; no official examples, answers or model outputs are opened."""

import copy
import gzip
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_round as score


TOKEN_IDS = {str(i): 17+i for i in range(4)}
DISPLAY = 'Cast: 2 Cy, 0 Ada, 3 Don, 1 Ben.'


def fixture(stage):
    public, key = {}, {}

    def add(panel, member, task, text, answer):
        ident = f'{panel}-{member}-{task}'
        public[ident] = {'id': ident, 'prompt': text}
        key[ident] = {'id': ident, 'panel': panel, 'case_id': 'c1', 'member': member, 'task': task, 'answer': answer}

    if stage == 'lookup':
        for panel, line, answer in [('lookup', DISPLAY, '0'), ('permuted', 'Cast: 0 Ada, 2 Cy, 1 Ben, 3 Don.', '0'),
                                    ('remapped', 'Cast: 3 Cy, 1 Ada, 0 Don, 2 Ben.', '1')]:
            add(panel, 0, 'lookup', line+'\nNumber of Ada? 0-3 cast=', answer)
        return public, key
    for panel in score.PANELS[stage]:
        cast = ('Ava', 'Bert', 'Cora', 'Dale') if panel.startswith('new_') else ('Ada', 'Ben', 'Cy', 'Don')
        table = 'Cast: 2 {}, 0 {}, 3 {}, 1 {}.'.format(cast[2], cast[0], cast[3], cast[1])
        for m in (0, 1):
            actor, patient = cast[m], cast[1-m]
            if panel.endswith('passive'):
                story = f'{patient} was helped by {actor}.'
            elif panel.endswith('focus'):
                story = f'It was {patient} that {actor} helped.'
            else:
                story = f'{actor} helped {patient}.'
            for task, question, answer in [('actor', 'First actor?', str(m)), ('patient', 'First patient?', str(1-m)),
                                           ('lookup', f'Number of {cast[2]}?', '2')]:
                add(panel, m, task, f'{table}\nStory: {story}\n{question} 0-3 cast=', answer)
    return public, key


def predictions(key, overrides=None):
    out = {}
    for ident, row in key.items():
        called = (overrides or {}).get(ident, row['answer'])
        out[ident] = {'id': ident, 'probs': [.7 if str(i) == called else .1 for i in range(4)],
                      'valid_mass': .5, 'unrestricted_token': 17+int(called), 'unrestricted_digit': int(called)}
    return out


def scored(stage, overrides=None):
    public, keys = fixture(stage)
    records, cases, checked = score.audit_question_set(stage, public, keys, 1)
    pred = predictions(keys, overrides)
    score.validate_blind(pred, public, TOKEN_IDS)
    items = {i: score.read_item(r, pred[i], TOKEN_IDS) for i, r in records.items()}
    panels, result = score.summaries(stage, cases, items)
    return panels, result, items, cases, checked


class RoundScoringTests(unittest.TestCase):
    def test_story_roles_are_read_from_all_text_templates(self):
        p, k = fixture('transfer')
        records, _, audit = score.audit_question_set('transfer', p, k, 1)
        self.assertEqual(36, len(records))
        self.assertEqual({'Ada': 'Ava', 'Ben': 'Bert', 'Cy': 'Cora', 'Don': 'Dale'}, audit['old_to_new_name_map'])
        self.assertEqual('1', records['new_focus-1-actor']['answer'])
        for source in ('old_passive-0-patient', 'new_focus-0-patient'):
            mutated = copy.deepcopy(k)
            mutated[source]['answer'] = '0'
            with self.assertRaisesRegex(ValueError, 'answer'):
                score.audit_question_set('transfer', p, mutated, 1)

    def test_display_number_mapping_and_intervention_following_are_separate_from_correctness(self):
        _, _, items, cases, _ = scored('lookup', {'lookup-0-lookup': '1', 'permuted-0-lookup': '1', 'remapped-0-lookup': '2'})
        result, changes = score.lookup_changes(cases, items)
        self.assertEqual(0, result['all_three_correct'])
        self.assertEqual(1, result['tracks_both_mappings'])  # consistently selected Ben instead of Ada
        self.assertTrue(changes[0]['remapped']['selected_digit_changes'])
        self.assertFalse(changes[0]['permuted']['selected_digit_changes'])
        public, key = fixture('lookup')
        public['remapped-0-lookup']['prompt'] = public['lookup-0-lookup']['prompt']
        key['remapped-0-lookup']['answer'] = '0'
        with self.assertRaisesRegex(ValueError, 'Remap'):
            score.audit_question_set('lookup', public, key, 1)

    def test_every_role_field_is_required_and_lookup_does_not_vote(self):
        for m in (0, 1):
            for task in score.TASKS:
                ident = f'active-{m}-{task}'
                actual = {'actor': m, 'patient': 1-m, 'lookup': 2}[task]
                panels, cases, *_ = scored('event', {ident: str((actual+1)%4)})
                panel = panels['active']
                self.assertEqual(task == 'lookup', cases[0]['pair_correct'])
                self.assertEqual(2-int(task == 'lookup'), panel['lookup_correct'])
                self.assertEqual(2-int(task != 'lookup'), panel['world_both_correct'])
                self.assertEqual(4-int(task != 'lookup'), cases[0]['correct_role_fields'])
        p, *_ = scored('event', {'active-1-actor': '0', 'active-1-patient': '1'})
        self.assertEqual((1, 0), (p['active']['swapped_role_errors'], p['active']['same_person_errors']))
        p, *_ = scored('event', {'active-1-actor': '0'})
        self.assertEqual(1, p['active']['same_person_errors'])

    def test_invalid_worlds_keys_and_blind_commitments_are_rejected(self):
        public, key = fixture('event')
        for name in ('wrong_target', 'repeated_member', 'unswapped_roles', 'labeled_public'):
            a, b = copy.deepcopy(public), copy.deepcopy(key)
            if name == 'wrong_target':
                b['active-0-lookup']['target_name'] = 'Don'
            elif name == 'repeated_member':
                b['active-1-actor']['member'] = 0
            elif name == 'labeled_public':
                a['active-0-lookup']['actor'] = 'Ada'
            else:
                for t in score.TASKS:
                    a[f'active-1-{t}']['prompt'] = a[f'active-0-{t}']['prompt']
                    b[f'active-1-{t}']['answer'] = b[f'active-0-{t}']['answer']
            with self.subTest(name=name), self.assertRaises(ValueError):
                score.audit_question_set('event', a, b, 1)
        p = predictions(key)
        p['active-0-actor']['unrestricted_digit'] = 1
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            score.validate_blind(p, public, TOKEN_IDS)

    def test_uniform_and_confidently_wrong_calibration(self):
        items = []
        for i in range(4):
            parsed = {'id': str(i), 'cast': ['Ada','Ben','Cy','Don'], 'display_order': list('2031'), 'answer': str(i)}
            blind = {'probs': [.25]*4, 'valid_mass': .25, 'unrestricted_token': 99, 'unrestricted_digit': None}
            items.append(score.read_item(parsed, blind, TOKEN_IDS))
        result = score.calibration(items)
        self.assertEqual((1, 4, 0, 4), (result['correct'], result['total'], result['unrestricted_correct'], result['unrestricted_count']))
        self.assertEqual((.75, 0, 1, 4), (result['brier'], result['ece_10'], result['near_uniform_fraction'], result['tie_count']))
        self.assertAlmostEqual(math.log(4), result['nll_nats'])
        self.assertAlmostEqual(math.log(16), result['raw_vocab_nll_nats'])
        row = score.read_item({**parsed, 'answer':'3'}, {'probs':[0., 1., 0., 0.], 'valid_mass':None}, TOKEN_IDS)
        wrong = score.calibration([row])
        self.assertIsNone(wrong['nll_nats'])
        self.assertEqual((2, 1, 1, 0), (wrong['brier'], wrong['ece_10'], wrong['zero_gold_probability_count'], wrong['unrestricted_count']))

    def test_thresholds_and_seed_fixed_paired_difference(self):
        cfg={'lookup_count': 200, 'lookup_required': 180, 'event_count': 100, 'event_required': 90}
        for stage, panel, field, denom, required in [('lookup','lookup','lookup_correct','lookup_total',180),('event','active','pair_correct','pairs',90)]:
            summaries = {}
            for arm in score.ARMS:
                for seed in score.SEEDS:
                    n = required - int(arm != 'content' and seed == 73)
                    r = score.primary_score(stage, {panel: {field:n, denom: cfg[stage+'_count']}}, cfg)
                    summaries[arm, seed] = {'primary':r}
            self.assertEqual(['content'], score.passing_arms(stage, summaries))
        pattern = {(arm,seed): {'active': {'a': arm == 'content', 'b':arm == 'content'}} for arm in score.ARMS for seed in score.SEEDS}
        ci = score.paired_intervals(pattern, ('active',), draws=32)['panels']['active']['comparisons']['content_minus_vocab']
        self.assertEqual(100., ci['estimate_pp'])
        self.assertEqual([100.,100.], ci['percentile95_pp'])
        pattern['digits',73]['active'].pop('b')
        with self.assertRaisesRegex(ValueError, 'unpaired'):
            score.paired_intervals(pattern, ('active',), draws=4)


class StageFilesTests(unittest.TestCase):
    def write_fixture(self, root):
        root.mkdir(exist_ok=True)
        for sub in ('configs', 'Data', 'src', 'Models', 'Experiments'):
            (root/sub).mkdir()
        cfg = {'arms': list(score.ARMS), 'seeds': list(score.SEEDS), 'lookup_count': 1, 'lookup_required': 1,
               'event_count': 1, 'event_required': 1}
        (root/'configs/round3.json').write_bytes(score.json_bytes(cfg))
        (root/'Data/tokenizer.json').write_bytes(score.json_bytes({'model':{'vocab':TOKEN_IDS}}))
        (root/'src/predict.py').write_bytes(b'hand fixture')
        root_files = ('configs/round3.json','Data/tokenizer.json','src/predict.py')
        seal = {n:score.file_sha(root/n) for n in root_files}
        seal['src/score_round.py'] = score.file_sha(Path(score.__file__))
        for stage in score.PANELS:
            p, k = fixture(stage)
            name = 'Data/'+stage+'_inputs.jsonl'
            inputs_sha = score.write_rows(root/name, list(p.values())[::-1])
            seal[name] = inputs_sha
            name = 'Data/'+stage+'_key.jsonl'
            seal[name] = score.write_rows(root/name, list(k.values()))
            for arm in score.ARMS:
                for seed in score.SEEDS:
                    tag = f'{arm}-s{seed}'
                    path = root/'Models'/f'{"lookup" if stage == "lookup" else "event"}-{tag}.pt'
                    path.write_bytes(path.stem.encode())
                    folder = root/'Experiments'/stage/tag
                    predictions_sha = score.write_rows(folder/'blind.jsonl.gz', predictions(k).values())
                    (folder/'receipt.json').write_bytes(score.json_bytes({'blind_sha256':predictions_sha,
                            'weights_sha256':score.file_sha(path),'inputs_sha256':inputs_sha}))
        (root/'Experiments/freeze.json').write_bytes(score.json_bytes({'files':seal}))

    def test_three_stage_file_contract_and_reproducible_replay(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.write_fixture(root)
            for stage in score.PANELS:
                first = score.run_stage(root, stage)
                self.assertEqual('scored', first['status'])
                self.assertEqual(12, first['evaluation']['runs_scored'])
                self.assertEqual(0 if stage == 'transfer' else 12, first['training']['new_models'])
                self.assertEqual([] if stage == 'transfer' else list(score.ARMS), first['passing_arms'])
                self.assertEqual(first, score.run_stage(root, stage))
                summary = json.loads((root/'Experiments'/stage/'content-s17/summary.json').read_bytes())
                for filename, digest in summary['artifact_sha256'].items():
                    self.assertEqual(digest, score.file_sha(root/'Experiments'/stage/'content-s17'/filename))
            data = gzip.decompress((root/'Experiments/transfer/content-s17/cases.jsonl.gz').read_bytes())
            self.assertEqual(6, len(score.parse_rows(data)))

    def test_missing_last_blind_detected_before_reading_private_key(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.write_fixture(root)
            (root/'Data/lookup_key.jsonl').unlink()
            (root/'Experiments/lookup/position-s73/blind.jsonl.gz').write_bytes(b'broken')
            with self.assertRaisesRegex(ValueError, 'blind_sha256'):
                score.run_stage(root, 'lookup')
            self.assertFalse((root/'Experiments/lookup-decision.json').exists())

    def test_disjoint_passing_arms_do_not_trigger_transfer(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'Experiments').mkdir()
            for stage, passed in [('lookup',['position']), ('event',['content'])]:
                (root/'Experiments'/f'{stage}-decision.json').write_bytes(score.json_bytes({'stage':stage,'status':'scored','passing_arms':passed}))
            triggered, joint, _ = score.prerequisites(root, 'transfer')
            self.assertFalse(triggered)
            self.assertEqual([], joint)


if __name__ == '__main__':
    unittest.main()
