"""Independently audit the delivered round-two checkpoints, training traces and blind assessments on CPU."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round_common import BASE, ROOT, make_model, read_json, sha, tokenizer, write_json


DATA = ROOT / 'Data'
EXPERIMENTS = ROOT / 'Experiments'
DIGITS = tuple('0123')
ROLES = ('actor', 'patient')
TASKS = (*ROLES, 'lookup')
PANELS = {'gate': {'gate'}, 'transfer': {f'{n}_{s}' for n in ('old', 'new') for s in ('active', 'passive', 'focus')}}
PAIR_KEY = ('panel', 'pair_id')
WORLD_KEY = (*PAIR_KEY, 'member')
BUDGET = ('targets', 'natural_targets', 'role_digits', 'lookup_digits', 'steps', 'init_sha256',
          'target_hash', 'schedule_hash', 'seal_sha256')
CPU_LOG_ATOL = 0.0005
CPU_PROB_ATOL = 0.0001
CPU_PROBE_LOG_ATOL = 0.002


def require(condition, message):
    if not condition:
        raise ValueError(message)


def equal(actual, expected, label):
    if actual != expected:
        raise ValueError(f'{label}: values differ')


def fields(obj, expected, label):
    for key, value in expected.items():
        equal(obj[key], value, f'{label}.{key}')


def close(actual, expected, label, *, rtol=1e-9, atol=1e-12):
    if not math.isclose(actual, expected, rel_tol=rtol, abs_tol=atol):
        raise ValueError(f'{label}: observed {actual!r}, expected {expected!r}')


def rows(path):
    open_file = gzip.open if path.suffix == '.gz' else open
    with open_file(path, 'rt', encoding='utf-8-sig') as stream:
        return [json.loads(line) for line in stream]


def index(items, keys=('id',)):
    values = {tuple(row[k] for k in keys): row for row in items}
    require(items and len(values) == len(items), f'Empty or duplicate keys {keys}')
    return values


def fingerprint(parts):
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part)
    return digest.hexdigest()


def tensor_digest(state):
    digest = hashlib.sha256()
    for name, value in state.items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def from_seed(cfg, kind, seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return make_model(cfg, kind).cpu().eval()


def load_cpu(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def audit_seal():
    seal_path = EXPERIMENTS / 'freeze.json'
    seal = read_json(seal_path)['files']
    required_src = {'freeze_round', 'decide', 'prepare_base', 'make_data', 'round_common', 'batches',
                    'check_batches', 'train_binding', 'binding_eval', 'test_binding_eval', 'name_probe',
                    'generate', 'run_evaluations'}
    required_data = {'train.jsonl', 'validation.jsonl', 'gate_inputs.jsonl', 'gate_key.jsonl',
                     'transfer_inputs.jsonl', 'transfer_key.jsonl', 'tokenizer.json', 'natural_train.bin',
                     'natural_val.bin', 'base-source.json', 'manifest.json', 'schema.md', 'Project-Gutenberg-License.md'}
    expected = {'configs/round2.json', 'Experiments/protocol.md'} | {f'src/{n}.py' for n in required_src}
    expected |= {f'Data/{n}' for n in required_data}
    expected |= {f'src/architecture/{n}.py' for n in ('candidate', 'network', 'model_factory')}
    require(expected <= seal.keys(), 'Freeze omits dependencies: ' + str(sorted(expected - seal.keys())))
    for name, digest in seal.items():
        path = (ROOT / name).resolve()
        require(path.is_relative_to(ROOT) and sha(path) == digest, f'Frozen file changed: {name}')
    manifest = read_json(DATA / 'manifest.json')
    data_names = {n for n in required_data if n.endswith('.jsonl')}
    equal(set(manifest['files']), data_names, 'six data files')
    counts = {}
    for name, info in manifest['files'].items():
        path = DATA / name
        with path.open('rb') as stream:
            count = sum(1 for _ in stream)
        fields(info, {'sha256': seal[f'Data/{name}'], 'bytes': path.stat().st_size, 'rows': count}, name)
        counts[name] = count
    base = read_json(DATA / 'base-source.json')
    base_index = BASE / 'MANIFEST.sha256'
    equal(sha(base_index), base['round1_manifest_sha256'], 'round-one manifest')
    originals = {name: digest for digest, name in (line.split('  ', 1) for line in base_index.read_text(encoding='utf-8-sig').splitlines())}
    for dest, entry in base['dependencies'].items():
        source = entry['source']
        equal(sha(BASE / source), originals[source], source)
        equal(seal[dest], entry['sha256'], dest)
        equal(entry['sha256'], originals[source], source)
    for name, digest in manifest['installed_sources'].items():
        equal(sha(BASE / name), digest, 'installed source ' + name)
        equal(digest, originals[name], 'installed source manifest ' + name)
    offsets = base['natural_validation_chapter_offsets']
    count = (DATA / 'natural_val.bin').stat().st_size // 2
    require(offsets[0] == 0 and offsets[-1] == count and all(a < b for a, b in zip(offsets, offsets[1:])),
            'Natural validation chapter offsets do not cover the token stream')
    return {'seal_sha256': sha(seal_path), 'frozen_file_sha256': seal, 'data_rows': counts,
            'copied_round1_dependencies': len(base['dependencies']), 'verified_round1_sources': len(manifest['installed_sources']),
            'natural_validation_targets': count - (len(offsets) - 1)}


def prepare_training(tok):
    data = rows(DATA / 'train.jsonl')
    index(data)
    eos = tok.token_to_id('<eos>')
    label_ids = {d: tok.encode(d, add_special_tokens=False).ids for d in DIGITS}
    require(all(len(ids) == 1 for ids in label_ids.values()), 'Non-single digit token in training')
    labels, payloads = [], []
    for start in range(0, len(data), 256):
        group = data[start:start+256]
        prompts = tok.encode_batch([r['prompt'] for r in group], add_special_tokens=False)
        seqs = tok.encode_batch([r['prompt'] + r['answer'] + '\n' for r in group], add_special_tokens=False)
        for row, prompt, seq in zip(group, prompts, seqs):
            label = len(prompt.ids)
            require(row['prompt'].endswith('=') and seq.ids[:label+1] == prompt.ids + label_ids[row['answer']], row['id'])
            labels.append(label)
            payloads.append(np.asarray(seq.ids + [eos], dtype='<u2').tobytes())
    return data, labels, payloads


def permutations(pool, width, steps, salt):
    needed = steps * width
    pool = np.asarray(pool, dtype='<i8')
    epochs = [np.random.default_rng([salt, epoch]).permutation(pool) for epoch in range(math.ceil(needed / len(pool)))]
    return np.concatenate(epochs)[:needed].reshape(steps, width)


def schedule_reference(training, cfg, seed, lookup_only):
    data, labels, payloads = training
    tasks = [r['task'] for r in data]
    quota = {'lookup': 32} if lookup_only else cfg['tasks_per_update']
    steps = 512 if lookup_only else cfg['steps']
    control = np.concatenate([permutations([i for i, task in enumerate(tasks) if task == t], width, steps, seed + 9011 + j)
                              for j, (t, width) in enumerate(quota.items())], axis=1)
    natural = np.memmap(DATA / 'natural_train.bin', dtype='<u2', mode='r')
    length = cfg['natural_length']
    windows = np.empty((steps, 0), dtype='<i8') if lookup_only else length * permutations(
        np.arange((len(natural)-1) // length), cfg['natural_per_update'], steps, seed + 24104)
    out = []
    for i, (record_ids, offsets) in enumerate(zip(control, windows)):
        cuts = np.zeros(len(record_ids), dtype='<i8')
        if not lookup_only:
            rng = np.random.default_rng([seed, i, 831127])
            for j in sorted(rng.choice(len(cuts), cfg['cuts_per_update'], replace=False).tolist()):
                cuts[j] = rng.integers(1, labels[record_ids[j]] + 1)
        parts = [payloads[r] for r in record_ids]
        parts.extend(natural[offset+1:offset+1+length].tobytes() for offset in offsets)
        out.append({'schedule_hash': fingerprint([a.astype('<i8').tobytes() for a in (record_ids, offsets, cuts)]),
                    'target_hash': fingerprint(part + b'\xfe\xff' for part in parts),
                    'tokens': sum(map(len, parts)) // 2, 'natural_tokens': len(offsets) * length,
                    'lookup_digits': quota['lookup'], 'role_digits': len(record_ids) - quota['lookup'],
                    'reset_records': int(np.count_nonzero(cuts)),
                    'reset_roles': sum(tasks[record_ids[j]] in ROLES for j in np.flatnonzero(cuts))})
    return out


def check_optimizer(optimizer, model, steps, cfg):
    params = list(model.parameters())
    state = optimizer['state']
    groups = optimizer['param_groups']
    equal(len(groups), 2, 'AdamW parameter groups')
    seen = set()
    for group, decay in zip(groups, (True, False)):
        expected = [p for p in params if (p.ndim >= 2) == decay]
        equal(len(group['params']), len(expected), 'AdamW group size')
        equal(tuple(group['betas']), tuple(cfg['betas']), 'AdamW beta values')
        close(group['weight_decay'], cfg['weight_decay'] if decay else 0, 'AdamW weight decay')
        close(group['lr'], cfg['min_lr'], 'AdamW final learning rate')
        for pid, param in zip(group['params'], expected):
            require(pid not in seen, 'Duplicate AdamW parameter')
            seen.add(pid)
            entry = state[pid]
            close(float(entry['step']), steps, f'AdamW step for {pid}', rtol=0, atol=0)
            for k in ('exp_avg', 'exp_avg_sq'):
                moment = entry[k]
                require(moment.shape == param.shape and torch.isfinite(moment).all().item(), f'Invalid AdamW {k} {pid}')
            require((entry['exp_avg_sq'] >= 0).all().item(), f'Negative second moment {pid}')
    require(set(state) == seen and len(seen) == len(params), 'Incomplete AdamW state')
    return len(seen)


def audit_run(tag, kind, recipe, seed, cfg, seal, reference):
    folder = EXPERIMENTS / 'runs' / tag
    path = ROOT / 'Models' / (tag + '.pt')
    log = ROOT / 'Logs' / (tag + '.jsonl')
    s = read_json(folder / 'summary.json')
    steps = len(reference)
    common = {'kind': kind, 'seed': seed, 'seal_sha256': seal['seal_sha256']}
    fields(s, {**common, 'id': tag, 'recipe': recipe, 'steps': steps, 'weights_sha256': sha(path)}, tag)
    token_hash = seal['frozen_file_sha256']['Data/tokenizer.json']
    fields(read_json(folder / 'configuration.json'), {**common, 'id': tag, 'recipe': recipe, 'steps': steps, 'cfg': cfg,
           'tokenizer_sha256': token_hash, 'data_sha256': seal['frozen_file_sha256']['Data/train.jsonl']}, tag)
    model = from_seed(cfg, kind, seed)
    equal(tensor_digest(model.state_dict()), s['init_sha256'], 'initial parameters')
    state = load_cpu(path)
    fields(state, {**common, 'tag': tag, 'step': steps, 'config': cfg, 'tokenizer_sha256': token_hash}, tag)
    model.load_state_dict(state['model'], strict=True)
    final_hash = tensor_digest(model.state_dict())
    equal(final_hash, s['final_sha256'], 'final model tensors')
    require(s['init_sha256'] != final_hash and all(torch.isfinite(p).all().item() for p in model.parameters()), 'Unchanged or non-finite model')
    equal(s['params'], sum(p.numel() for p in model.parameters()), 'parameter count')
    resume_path = folder / 'resume.pt'
    resume = load_cpu(resume_path)
    fields(resume, {'step': steps, 'seal_sha256': seal['seal_sha256']}, 'resume')
    equal(state['model'].keys(), resume['model'].keys(), 'resume tensor names')
    for name, tensor in state['model'].items():
        other = resume['model'][name]
        require(tensor.dtype == other.dtype and torch.equal(tensor, other), 'Resume/model disagreement: ' + name)
    optimizer_count = check_optimizer(resume['optimizer'], model, steps, cfg)
    history = rows(log)
    equal(len(history), steps, 'optimizer log length')
    equal(history, resume['history'], 'all resumed history entries vs on-disk log')
    cuts = recipe.startswith('cut-')
    only = recipe == 'lookup-only'
    weight = 32 if recipe.endswith('w32') or only else 1
    for n, (row, expected) in enumerate(zip(history, reference), 1):
        field_values = {**expected, 'step': n}
        if not cuts:
            field_values.update(reset_records=0, reset_roles=0)
        fields(row, field_values, f'{tag} update {n}')
        require(all(math.isfinite(row[k]) and row[k] >= 0 for k in ('loss', 'token_nll', 'lookup_digit_nll', 'grad_norm')),
                f'Invalid training scalar at {n}')
        require((row['role_digit_nll'] is None) if only else math.isfinite(row['role_digit_nll']) and row['role_digit_nll'] >= 0,
                f'Invalid role NLL at {n}')
        digits = row['lookup_digits'] if only else row['role_digits']
        digit_nll = row['lookup_digit_nll'] if only else row['role_digit_nll']
        expected_loss = (row['token_nll']*row['tokens'] + (weight-1)*digits*digit_nll) / (row['tokens'] + (weight-1)*digits)
        close(row['loss'], expected_loss, f'weighted training NLL at {n}', rtol=2e-5, atol=1e-7)
        warm = cfg['warmup']
        lr = (cfg['lr'] * n / warm if n <= warm else cfg['min_lr'] + (cfg['lr']-cfg['min_lr']) *
              (1 + math.cos(math.pi * (n-warm) / (steps-warm))) / 2)
        close(row['lr'], lr, f'learning rate at {n}')
        require(row['train_s'] > 0 and 0 < row['cuda_allocated_peak'] <= row['cuda_reserved_peak'] and row['rss'] > 0,
                f'Invalid resource trace at {n}')
    for report_key, log_key in [('targets', 'tokens'), ('natural_targets', 'natural_tokens'), ('role_digits', 'role_digits'),
                                ('lookup_digits', 'lookup_digits'), ('reset_roles', 'reset_roles'), ('reset_records', 'reset_records')]:
        equal(s[report_key], sum(r[log_key] for r in history), report_key)
    for key in ('target_hash', 'schedule_hash'):
        equal(s[key], fingerprint(r[key].encode('ascii') for r in history), key)
    close(s['train_s'], sum(r['train_s'] for r in history), 'total training seconds')
    close(s['tokens_per_s'], s['targets'] / s['train_s'], 'throughput')
    close(s['final32_train_nll'], sum(r['token_nll'] for r in history[-32:]) / 32, 'final 32 updates')
    curves = read_json(folder / 'validation.json')
    equal(curves, resume['curves'], 'validation trace')
    equal([r['step'] for r in curves], sorted({0, steps, *(i for i in (384, 768, 1152) if i <= steps)}), 'validation checkpoints')
    fields(s, {'initial_validation': curves[0]['validation'], 'final_validation': curves[-1]['validation']}, 'validation receipt')
    natural = s['natural_validation']
    equal(natural['targets'], seal['natural_validation_targets'], 'natural validation targets')
    close(natural['ppl'], math.exp(natural['nll']), 'natural validation PPL')
    return {**{key: s[key] for key in BUDGET}, 'id': tag, 'kind': kind, 'seed': seed, 'recipe': recipe,
            'checkpoint_sha256': s['weights_sha256'], 'final_tensor_sha256': final_hash, 'resume_sha256': sha(resume_path),
            'per_step_log_sha256': sha(log), 'steps_rebuilt_from_frozen_data': steps, 'optimizer_states_at_final_step': optimizer_count}


def panel_data(stage, cfg):
    public = index(rows(DATA / f'{stage}_inputs.jsonl'))
    gold = index(rows(DATA / f'{stage}_key.jsonl'))
    equal(public.keys(), gold.keys(), stage + ' public/key identities')
    worlds = defaultdict(dict)
    for ident, row in gold.items():
        equal(set(public[ident]), {'id', 'prompt'}, 'public-only fields')
        task, cast = row['task'], row['cast']
        require(task in TASKS and len(cast) == len(set(cast)) == 4 and row['actor'] != row['patient'], row['id'])
        expected_name = row['lookup_name'] if task == 'lookup' else row[task]
        require(row['answer'] in DIGITS and cast[int(row['answer'])] == row['target_name'] == expected_name, row['id'])
        legend = ', '.join(f'{i} {name}' for i, name in enumerate(cast))
        question = f'Number of {expected_name}?' if task == 'lookup' else f'First {task}?'
        equal(public[ident]['prompt'], f"Cast: {legend}.\nStory: {row['story']}\n{question} 0-3 cast=", row['id'])
        key = tuple(row[k] for k in WORLD_KEY)
        require(task not in worlds[key] and row['member'] in (0, 1), 'Duplicate field or invalid member')
        worlds[key][task] = row
    pairs, bases, blocks = defaultdict(dict), defaultdict(set), defaultdict(lambda: defaultdict(set))
    for key, group in worlds.items():
        equal(set(group), set(TASKS), 'three fields per world')
        first = group['actor']
        shared = {k: first[k] for k in ('cast', 'story', 'actor', 'patient', 'verb', 'lookup_name', 'base_pair_id', 'sampling_block_id')}
        for item in group.values():
            fields(item, shared, item['id'])
        panel, pair, member = key
        pairs[panel, pair][member] = group
        bases[panel].add(first['base_pair_id'])
        blocks[panel][first['sampling_block_id']].add(first['base_pair_id'])
    for pair, members in pairs.items():
        equal(set(members), {0, 1}, f'two members in {pair}')
        a, b = (members[i]['actor'] for i in (0, 1))
        fields(b, {**{k: a[k] for k in ('cast', 'verb', 'lookup_name', 'base_pair_id', 'sampling_block_id')},
                   'actor': a['patient'], 'patient': a['actor']}, f'role reversal in {pair}')
        require(a['story'] != b['story'], f'Identical opposite role texts {pair}')
    equal(set(bases), PANELS[stage], 'sealed panels')
    equal(len({frozenset(v) for v in bases.values()}), 1, 'cross-panel matched base pairs')
    equal(len(pairs), len(bases) * cfg['gate_pairs'], 'number of panel-specific pairs')
    size = 2 if stage == 'transfer' else 1
    canonical_blocks = None
    for panel in bases:
        equal(len(bases[panel]), cfg['gate_pairs'], panel + ' distinct base pairs')
        require(all(len(v) == size for v in blocks[panel].values()), panel + ' matched sampling block occupancy')
        mapping = {block: frozenset(values) for block, values in blocks[panel].items()}
        if canonical_blocks is not None:
            equal(mapping, canonical_blocks, 'block matching across panels')
        canonical_blocks = mapping
    return public, gold, worlds, pairs


def digit_vote(pred, token_ids):
    ident = pred['id']
    probs = pred['probs']
    for key in ('probs', 'raw_option_probs', 'log_probs'):
        equal(set(pred[key]), set(DIGITS), ident + ' ' + key)
    require(0 < pred['valid_mass'] <= 1 and all(0 <= probs[d] <= 1 for d in DIGITS), ident + ' option probabilities')
    close(sum(probs.values()), 1, ident + ' conditional total')
    for d in DIGITS:
        require(math.isfinite(pred['log_probs'][d]), ident + ' nonfinite log probability')
        close(math.exp(pred['log_probs'][d]), probs[d], ident + ' conditional probability')
        close(pred['raw_option_probs'][d], probs[d] * pred['valid_mass'], ident + ' raw probability')
    full = {value: digit for digit, value in token_ids.items()}.get(pred['unrestricted_id'])
    equal(pred['unrestricted_digit'], full, ident + ' full-vocabulary selection')
    return max(DIGITS, key=probs.__getitem__)


def replay_one(model, tok, public_row, pred):
    prompt = public_row['prompt']
    token_ids = {d: tok.encode(d, add_special_tokens=False).ids[0] for d in DIGITS}
    prefix = tok.encode(prompt, add_special_tokens=False).ids
    for d, tid in token_ids.items():
        equal(tok.encode(prompt + d, add_special_tokens=False).ids, prefix + [tid], d + ' suffix token')
    inputs = torch.tensor([[tok.token_to_id('<eos>'), *prefix]], device='cpu')
    with torch.inference_mode():
        logits = model(inputs)[0, -1].double()
        all_log = logits.log_softmax(0)
        opts = torch.tensor(list(token_ids.values()), device='cpu')
        cond = logits[opts].log_softmax(0)
        raw = all_log[opts].exp()
    lerr = max(abs(cond[i].item() - pred['log_probs'][d]) for i, d in enumerate(DIGITS))
    perr = max(abs(cond[i].exp().item() - pred['probs'][d]) for i, d in enumerate(DIGITS))
    rerr = max(abs(raw[i].item() - pred['raw_option_probs'][d]) for i, d in enumerate(DIGITS))
    merr = abs(raw.sum().item() - pred['valid_mass'])
    require(lerr <= CPU_LOG_ATOL and max(perr, rerr, merr) <= CPU_PROB_ATOL, f"{pred['id']} CPU probabilities differ: {lerr, perr, rerr, merr}")
    equal(int(logits.argmax()), pred['unrestricted_id'], 'CPU unrestricted top token')
    choice = DIGITS[int(cond.argmax())]
    equal(choice, max(DIGITS, key=pred['probs'].__getitem__), 'CPU four-option top digit')
    return {'id': public_row['id'], 'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
            'input_tokens_including_eos': inputs.shape[1], 'choice_digit': choice, 'unrestricted_token_id': pred['unrestricted_id'],
            'cpu_conditional_probabilities': dict(zip(DIGITS, cond.exp().tolist())), 'model_device': str(logits.device),
            'max_abs_logp_difference': lerr, 'max_abs_conditional_p_difference': perr,
            'max_abs_raw_p_difference': rerr, 'option_mass_difference': merr}


def audit_digit_scores(stage, dataset, preds, worlds_saved, pairs_saved, summary, token_ids):
    public, gold, worlds, pairs = dataset
    equal(preds.keys(), public.keys(), stage + ' blind IDs')
    equal(worlds_saved.keys(), worlds.keys(), stage + ' world IDs')
    equal(pairs_saved.keys(), pairs.keys(), stage + ' pair IDs')
    counts = defaultdict(Counter)
    per_task = defaultdict(list)
    pairwise = defaultdict(dict)
    for key, members in pairs.items():
        panel, pair_id = key
        both, lookups, same, item_ids = [], [], [], []
        for m in (0, 1):
            group = members[m]
            world = worlds_saved[panel, pair_id, m]
            anchor = group['actor']
            fields(world, {k: anchor[k] for k in (*WORLD_KEY, 'base_pair_id', 'sampling_block_id', 'cast', 'actor', 'patient', 'story', 'verb')}, str(key))
            choices, hit = {}, {}
            for task in TASKS:
                row = group[task]
                ident, answer = row['id'], row['answer']
                pred = preds[(ident,)]
                called = digit_vote(pred, token_ids)
                choices[task] = row['cast'][int(called)]
                hit[task] = choices[task] == row['target_name']
                dec = world['decisions'][task]
                fields(dec, {'task': task, 'id': ident, 'correct': hit[task], 'predicted': called, 'answer': answer,
                             'target_name': row['target_name'], 'predicted_name': choices[task], 'prompt': public[(ident,)]['prompt'],
                             **{k: pred[k] for k in ('probs', 'raw_option_probs', 'valid_mass', 'unrestricted_id', 'unrestricted_digit')},
                             'unrestricted_correct': pred['unrestricted_digit'] == answer}, ident)
                close(dec['nll'], -pred['log_probs'][answer], ident + ' NLL')
                item_ids_field = (answer, called, -pred['log_probs'][answer], pred['unrestricted_digit'] == answer)
                per_task[panel, task].append(item_ids_field)
                counts[panel][task + '_correct'] += hit[task]
                counts[panel][task + '_total'] += 1
            both.append(all(hit[t] for t in ROLES))
            lookups.append(hit['lookup'])
            same.append(choices['actor'] == choices['patient'])
            swap = choices['actor'] == anchor['patient'] and choices['patient'] == anchor['actor']
            fields(world, {'world_both_correct': both[-1], 'lookup_correct': lookups[-1], 'same_person_error': same[-1],
                           'swapped_role_error': swap}, 'scored world ' + str(key))
            counts[panel]['worlds'] += 1
            counts[panel]['world_both_correct'] += both[-1]
            counts[panel]['same_person_errors'] += same[-1]
            counts[panel]['swapped_role_errors'] += swap
            item_ids.append({task: group[task]['id'] for task in TASKS})
        anchor = members[0]['actor']
        fields(pairs_saved[key], {**{k: anchor[k] for k in (*PAIR_KEY, 'base_pair_id', 'sampling_block_id')},
               'members': [0, 1], 'world_both_correct': both, 'item_ids': item_ids, 'pair_correct': all(both),
               'same_person_error': any(same), 'lookup_both_correct': all(lookups)}, 'four role fields in ' + pair_id)
        counts[panel]['pairs'] += 1
        counts[panel]['pair_correct'] += all(both)
        pairwise[panel][anchor['base_pair_id']] = all(both)
    fields(summary, {'stage': stage, 'raw_item_count': len(gold), 'worlds': len(worlds), 'pairs': len(pairs),
                     'unique_base_pairs': len(next(iter(pairwise.values())))}, 'scoring summary coverage')
    equal(set(summary['panels']), set(counts), 'score panel names')
    for panel, value in counts.items():
        saved = summary['panels'][panel]
        fields(saved, value, 'panel ' + panel)
        for attr, n, total in [('pair_accuracy', 'pair_correct', 'pairs'), ('lookup_accuracy', 'lookup_correct', 'lookup_total'),
                               ('world_both_accuracy', 'world_both_correct', 'worlds')]:
            close(saved[attr], value[n] / value[total], attr)
        for task in TASKS:
            items = per_task[panel, task]
            confusion = [[0]*4 for _ in DIGITS]
            for truth, called, _, _ in items:
                confusion[int(truth)][int(called)] += 1
            stats = saved['tasks'][task]
            fields(stats, {'total': len(items), 'correct': sum(t == c for t, c, _, _ in items), 'confusion': confusion,
                           'unrestricted_correct': sum(i[3] for i in items)}, f'{panel}/{task}')
            close(stats['nll'], math.fsum(i[2] for i in items) / len(items), f'{panel}/{task} NLL')
    return {p: dict(counts[p]) for p in sorted(counts)}


def audit_eval(stage, run, dataset, tok):
    tag = run['id']
    folder = EXPERIMENTS / stage / tag
    meta = read_json(folder / 'blind_metadata.json')
    summary = read_json(folder / 'summary.json')
    weights = ROOT / 'Models' / (tag + '.pt')
    sources = {'weights_sha256': run['checkpoint_sha256'], 'public_sha256': sha(DATA / f'{stage}_inputs.jsonl'),
               'tokenizer_sha256': sha(DATA / 'tokenizer.json'), 'evaluator_sha256': sha(ROOT / 'src/binding_eval.py'),
               'blind_sha256': sha(folder / 'blind.jsonl.gz'), 'checkpoint': weights.name,
               'protocol': 'round2-binding-fp32-v1', 'public_inputs': f'{stage}_inputs.jsonl'}
    fields(meta, sources, 'blind input hashes')
    fields(summary, {**sources, 'inference': meta['inference'], 'key_sha256': sha(DATA / f'{stage}_key.jsonl'), 'run': tag}, tag)
    for name in ('worlds.jsonl.gz', 'pairs.jsonl.gz', 'failures.jsonl'):
        equal(summary['artifact_sha256'][name], sha(folder / name), name)
    token_ids = {d: tok.encode(d, add_special_tokens=False).ids[0] for d in DIGITS}
    fields(meta['inference'], {'items': len(dataset[0]), 'choice_token_ids': token_ids, 'prefix_eos_id': tok.token_to_id('<eos>'),
           'right_padding_id': tok.token_to_id('<pad>'), 'autocast': False, 'tf32_matmul': False, 'tf32_cudnn': False,
           'device': 'cuda', 'model_dtype': 'float32', 'probability_dtype': 'float64'}, 'committed inference')
    preds = index(rows(folder / 'blind.jsonl.gz'))
    counts = audit_digit_scores(stage, dataset, preds, index(rows(folder / 'worlds.jsonl.gz'), WORLD_KEY),
                                index(rows(folder / 'pairs.jsonl.gz'), PAIR_KEY), summary, token_ids)
    sample = min(dataset[0])  # Deterministic from the public IDs alone, same record for all compared runs.
    state = load_cpu(weights)
    model = make_model(state['config'], state['kind']).cpu().eval()
    model.load_state_dict(state['model'], strict=True)
    replay = replay_one(model, tok, dataset[0][sample], preds[sample])
    return {'panels': counts, 'blind_sha256': sources['blind_sha256'], 'cpu_replay': replay}


def jsonl_digest(items):
    return fingerprint((json.dumps(r, ensure_ascii=False, separators=(',', ':')) + '\n').encode() for r in items)


def probe_manifest(run, cfg, data, training, classes, summary, folder):
    fields(summary, {'classes': classes, 'class_count': len(classes), 'backbone_seed': run['seed'],
                     'checkpoint_sha256': run['checkpoint_sha256'], 'checkpoint': run['id'] + '.pt'}, 'probe input')
    expected_sources = [ROOT / 'src/name_probe.py', DATA / 'train.jsonl', DATA / 'gate_inputs.jsonl',
                        DATA / 'gate_key.jsonl', DATA / 'tokenizer.json', BASE / 'Data/control/manifest.json']
    equal(summary['source_sha256'], {p.name: sha(p) for p in expected_sources}, 'probe sources')
    selected, prompts = [], []
    for row in training:
        if row['task'] not in ROLES or any(name not in classes for name in row['cast']):
            continue
        name = row['cast'][int(row['answer'])]
        equal(name, row['target_name'], 'probe training identity')
        selected.append({'id': row['id'], 'task': row['task'], 'class': classes.index(name), 'name': name})
        prompts.append([row['id'], row['prompt']])
    ids_path = folder / 'training_ids.json'
    equal(read_json(ids_path), selected, 'probe selected training IDs, order and classes')
    unique = {p for _, p in prompts}
    require(unique.isdisjoint(r['prompt'] for r in data[0].values()), 'Probe training/gate prompt overlap')
    n = cfg['probe_steps'] * cfg['probe_batch']
    generator = torch.Generator(device='cpu').manual_seed(90221)
    order = torch.cat([torch.randperm(len(selected), generator=generator) for _ in range(math.ceil(n/len(selected)))])
    order = order[:n].reshape(cfg['probe_steps'], cfg['probe_batch'])
    fields(summary['training'], {'updates': cfg['probe_steps'], 'batch_size': cfg['probe_batch'], 'lr': cfg['probe_lr'],
           'examples_seen': n, 'init_seed': 19031, 'permutation_seed': 90221, 'optimizer': 'AdamW', 'rows': len(selected),
           'selected_ids_file_sha256': sha(ids_path), 'class_counts': dict(Counter(r['name'] for r in selected)),
           'id_and_label_sha256': jsonl_digest(selected), 'schedule_sha256': jsonl_digest(order.tolist()),
           'selected_prompts_sha256': jsonl_digest(prompts), 'unique_prompts': len(unique), 'exact_train_gate_prompt_overlap': 0}, 'probe training')


def probe_scores(folder, dataset, classes, official):
    _, gold, worlds, pairs = dataset
    blind = index(rows(folder / 'blind_predictions.jsonl.gz'))
    by_field = index(rows(folder / 'fields.jsonl'))
    by_world = index(rows(folder / 'members.jsonl'), WORLD_KEY)
    by_pair = index(rows(folder / 'pairs.jsonl'), PAIR_KEY)
    for table, reference in ((blind, gold), (by_field, gold), (by_world, worlds), (by_pair, pairs)):
        equal(table.keys(), reference.keys(), 'probe saved IDs')
    values = defaultdict(list)
    selected, calls = {}, {}
    for key, row in gold.items():
        v = blind[key]['log_probs']
        require(len(v) == len(classes) and all(math.isfinite(x) for x in v), 'Invalid unrestricted name vector')
        close(math.fsum(math.exp(x) for x in v), 1, 'unrestricted name total')
        name = classes[max(range(len(v)), key=v.__getitem__)]
        true_name = row['cast'][int(row['answer'])]
        equal(blind[key]['predicted_name'], name, 'unrestricted name argmax')
        raw = -v[classes.index(true_name)]
        log_options = [v[classes.index(c)] for c in row['cast']]
        peak = max(log_options)
        log_mass = peak + math.log(math.fsum(math.exp(x-peak) for x in log_options))
        hit = name == true_name
        f = by_field[key]
        fields(f, {**{k: row[k] for k in (*WORLD_KEY, 'base_pair_id', 'id', 'task')}, 'target_name': true_name,
                   'predicted_name': name, 'correct': hit, 'argmax_in_cast': name in row['cast']}, row['id'])
        close(f['raw_nll'], raw, 'unrestricted name NLL')
        close(f['cast_conditional_nll'], raw + log_mass, 'cast-conditional name NLL')
        close(f['cast_mass'], math.exp(log_mass), 'cast probability mass')
        values[row['task']].append((hit, raw, raw+log_mass, math.exp(log_mass), int(name in row['cast'])))
        selected[row['id']], calls[row['id']] = hit, name
    aggregates = {}
    for task in (*TASKS, 'roles'):
        items = values[task] if task != 'roles' else values['actor'] + values['patient']
        metrics = official['by_task'][task] if task != 'roles' else official['roles']
        fields(metrics, {'rows': len(items), 'correct': sum(i[0] for i in items)}, 'probe ' + task)
        names = ('accuracy', 'raw_name_nll', 'nll_given_four_cast_names', 'mean_probability_on_cast', 'argmax_in_cast_fraction')
        aggregates[task] = {field: math.fsum(i[j] for i in items) / len(items) for j, field in enumerate(names)}
        for field in names:
            close(metrics[field], aggregates[task][field], f'probe {task} {field}')
    world_hits, same, outcome = [], [], {}
    for key, members in pairs.items():
        cells = []
        for m in (0, 1):
            role_ids = [members[m][t]['id'] for t in ROLES]
            correct = [selected[i] for i in role_ids]
            cells.extend(correct)
            same.append(calls[role_ids[0]] == calls[role_ids[1]])
            world_hits.append(all(correct))
            fields(by_world[*key, m], {'actor_correct': correct[0], 'patient_correct': correct[1], 'both_correct': all(correct),
                   'actor_prediction': calls[role_ids[0]], 'patient_prediction': calls[role_ids[1]],
                   'actor_gold': members[m]['actor']['actor'], 'patient_gold': members[m]['patient']['patient'],
                   'base_pair_id': members[m]['actor']['base_pair_id'], 'same_person_prediction': same[-1],
                   'lookup_correct': selected[members[m]['lookup']['id']]}, 'probe member ' + str(key))
        outcome[key] = all(cells)
        fields(by_pair[key], {'correct': all(cells), 'correct_fields': sum(cells), 'base_pair_id': members[0]['actor']['base_pair_id']}, 'probe pair ' + str(key))
    counts = {'pairs': len(pairs), 'pair_correct': sum(outcome.values()), 'worlds': len(worlds),
              'world_both_correct': sum(world_hits), 'same_person_errors': sum(same)}
    fields(official, counts, 'name probe summary')
    close(official['pair_accuracy'], counts['pair_correct'] / len(pairs), 'probe pairs ratio')
    close(official['world_both_accuracy'], sum(world_hits) / len(worlds), 'probe members ratio')
    return {**counts, 'roles': aggregates['roles']}, outcome, blind


def replay_probe(state, model, tok, row, prediction):
    seq = [tok.token_to_id('<eos>'), *tok.encode(row['prompt'], add_special_tokens=False).ids]
    activation = []
    handle = model.final_norm.register_forward_hook(lambda _m, _args, out: activation.append(out[0, -1].detach()))
    try:
        with torch.inference_mode():
            model(torch.tensor([seq], device='cpu'))
            x = (activation[0] - state['center']) / state['scale']
            head = state['head']
            logits = torch.nn.functional.linear(x, head['weight'], head['bias']).double()
            lp = logits.log_softmax(0)
    finally:
        handle.remove()
    error = max(abs(v-w) for v, w in zip(lp.tolist(), prediction['log_probs']))
    require(error <= CPU_PROBE_LOG_ATOL, f'CPU probe log probability difference {error}')
    equal(state['classes'][int(lp.argmax())], prediction['predicted_name'], 'CPU probe unrestricted name')
    return {'id': row['id'], 'predicted_name': prediction['predicted_name'], 'max_abs_logp_difference': error}


def audit_probe(run, cfg, dataset, training, tok):
    folder = EXPERIMENTS / 'name_probe' / run['id']
    summary = read_json(folder / 'summary.json')
    classes = sorted(read_json(DATA / 'manifest.json')['single_name_roster'])
    require(len(set(classes)) == len(classes) == 32 and all(len(tok.encode(' '+c).ids) == 1 for c in classes), 'Probe name roster')
    probe_manifest(run, cfg, dataset, training, classes, summary, folder)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(19031)
        head_hash = tensor_digest(torch.nn.Linear(cfg['width'], len(classes)).state_dict())
    arms, outcomes = {}, {}
    sample = min(dataset[0])
    for arm, tensor_key in [('trained', 'final_tensor_sha256'), ('random', 'init_sha256')]:
        path = folder / arm / 'readout.pt'
        state = load_cpu(path)
        final = tensor_digest(state['head'])
        fields(state, {'arm': arm, 'classes': classes, 'final_head_sha256': final, 'init_head_sha256': head_hash,
                       'backbone_sha256': run[tensor_key]}, 'stored probe ' + arm)
        fields(summary['resources'][arm], {'initial_head_sha256': head_hash, 'final_head_sha256': final,
               'backbone_tensor_sha256': run[tensor_key], 'head_parameters': (cfg['width']+1)*len(classes)}, 'probe resource receipt')
        require(head_hash != final and state['center'].shape == state['scale'].shape == (cfg['width'],)
                and all(torch.isfinite(t).all().item() for t in (state['center'], state['scale'], *state['head'].values()))
                and (state['scale'] >= 1e-6).all().item(), 'Invalid probe parameters or train-only scaling')
        model = from_seed(cfg, 'gpt', run['seed'])
        if arm == 'trained':
            model.load_state_dict(load_cpu(ROOT / 'Models' / (run['id'] + '.pt'))['model'], strict=True)
        equal(tensor_digest(model.state_dict()), state['backbone_sha256'], arm + ' frozen backbone')
        info, outcomes[arm], blind = probe_scores(folder / arm, dataset, classes, summary['metrics'][arm])
        replay = replay_probe(state, model, tok, dataset[0][sample], blind[sample])
        arms[arm] = {**info, 'readout_sha256': sha(path), 'cpu_replay': replay}
    joint = Counter({f'trained_{str(t).lower()}_random_{str(r).lower()}': 0 for t in (False, True) for r in (False, True)})
    for key, value in outcomes['trained'].items():
        joint[f"trained_{str(value).lower()}_random_{str(outcomes['random'][key]).lower()}"] += 1
    equal(dict(joint), summary['paired_trained_minus_random']['paired_four_field_counts'], 'matched probe pairs')
    for baseline, size in [('entire_roster', len(classes)), ('four_cast_names', 4)]:
        expected = {'field_accuracy': 1 / size, 'both_roles_one_member': size**-2,
                    'four_roles_per_pair': size**-4, 'field_nll_nats': math.log(size)}
        for key, v in expected.items():
            close(summary['uniform_independent_guesses'][baseline][key], v, 'probe chance ' + key)
    return {'training_id_label_sha256': summary['training']['id_and_label_sha256'],
            'training_schedule_sha256': summary['training']['schedule_sha256'], 'arms': arms}


def decision(cfg, audited_runs, gates):
    recipes = cfg['recipe_priority']
    gate, paired, passing = {r: [] for r in recipes}, {}, []
    eligibility = Counter()
    for seed in cfg['seeds']:
        budget = None
        for recipe in recipes:
            tag = f'gpt-{recipe}-s{seed}'
            actual = {k: audited_runs[tag][k] for k in BUDGET}
            if budget is not None:
                equal(actual, budget, f'GPT cross-recipe steps/targets/schedules/initialization for seed {seed}')
            budget = actual
            counts = gates[tag]['panels']['gate']
            equal((counts['pairs'], counts['lookup_total']), (cfg['gate_pairs'], 2*cfg['gate_pairs']), 'gate denominators')
            role = counts['pair_correct'] >= cfg['gate_required']
            lookup = counts['lookup_correct'] >= cfg['lookup_reliable']
            eligibility[recipe] += lookup and not role
            gate[recipe].append({'seed': seed, 'pair_correct': counts['pair_correct'], 'lookup_correct': counts['lookup_correct'],
                                 'roles_pass': role, 'lookup_pass': lookup, 'probe_eligible': lookup and not role})
        paired[str(seed)] = budget
    passing = [r for r in recipes if all(v['roles_pass'] for v in gate[r])]
    eligible = [r for r in recipes if eligibility[r]]
    probe = max(eligible, key=eligibility.__getitem__) if eligible else None
    return {'passing_recipe': passing[0] if passing else None, 'all_passing_recipes': passing,
            'probe_recipe': probe, 'lookup_diagnostic': not passing and probe is None, 'gate': gate, 'paired_training': paired}


class Audit:
    def __init__(self):
        self.checks, self.errors = {}, {}

    def check(self, name, function, *args):
        try:
            value = function(*args)
            self.checks[name] = value
            return value
        except Exception as err:
            self.errors[name] = f'{type(err).__name__}: {err}'
            print(name, self.errors[name], flush=True)
            return None


def matching_artifacts(runs, gates, transfers, probes):
    def subfolders(name):
        return {p.name for p in (EXPERIMENTS / name).glob('*') if p.is_dir()}
    expected = {'runs': runs, 'gate': gates, 'transfer': transfers, 'name_probe': probes}
    observed = {k: subfolders(k) for k in expected}
    expected['weights'] = runs
    observed['weights'] = {p.stem for p in (ROOT / 'Models').glob('*.pt')}
    expected['training_logs'] = runs
    observed['training_logs'] = {p.stem for p in (ROOT / 'Logs').glob('*.jsonl')}
    discrepancies = {k: {'missing': sorted(v-observed[k]), 'unexpected': sorted(observed[k]-v)}
                     for k, v in expected.items() if observed[k] != v}
    require(not discrepancies, f'Incomplete or unexpected branch artifacts: {discrepancies}')
    return {k: sorted(v) for k, v in expected.items()}


def compare_architectures(runs, tags):
    results = {}
    keys = [k for k in BUDGET if k != 'init_sha256']
    for (seed, recipe), group in tags.items():
        ref = runs[f'gpt-{recipe}-s{seed}']
        for tag in group:
            fields(runs[tag], {k: ref[k] for k in keys}, f'{tag} cross-model paired budget')
        routed = [runs[tag] for tag in group if runs[tag]['kind'] != 'gpt']
        if routed:
            require(len(routed) == 2 and routed[0]['init_sha256'] == routed[1]['init_sha256'], 'Candidate/ablation initial tensors')
        results[f'{recipe}-s{seed}'] = {'runs': group, 'steps': ref['steps'], 'schedule_hash': ref['schedule_hash'], 'target_hash': ref['target_hash']}
    return results


def run_audit(audit):
    seal = audit.check('freeze_and_data', audit_seal)
    if seal is None:
        return
    cfg = read_json(ROOT / 'configs/round2.json')
    tok = tokenizer()
    training = prepare_training(tok)
    data = {stage: panel_data(stage, cfg) for stage in ('gate', 'transfer')}
    audit.checks['sealed_datasets'] = {stage: {'questions': len(d[0]), 'worlds': len(d[2]), 'pairs': len(d[3])} for stage, d in data.items()}
    refs, runs, gates = {}, {}, {}
    expected_runs, expected_gates, transfers, probes = set(), set(), set(), set()

    def assess(kind, recipe, seed):
        tag = f'{kind}-{recipe}-s{seed}'
        expected_runs.add(tag)
        expected_gates.add(tag)
        key = (seed, recipe == 'lookup-only')
        if key not in refs:
            refs[key] = schedule_reference(training, cfg, *key)
        result = audit.check('training/' + tag, audit_run, tag, kind, recipe, seed, cfg, seal, refs[key])
        if result is not None:
            runs[tag] = result
            gate = audit.check('gate/' + tag, audit_eval, 'gate', result, data['gate'], tok)
            if gate is not None:
                gates[tag] = gate
        return tag

    for seed in cfg['seeds']:
        for recipe in cfg['recipe_priority']:
            assess('gpt', recipe, seed)
    if gates.keys() != expected_gates:
        audit.errors['expected_primary_gates'] = 'Cannot certify routing: missing or invalid complete GPT gate(s): ' + str(sorted(expected_gates - gates.keys()))
        return
    route = audit.check('independent_gate_decision', decision, cfg, runs, gates)
    if route is None:
        return
    audit.check('stored_gate_decision', lambda: (equal(read_json(EXPERIMENTS / 'gate-decision.json'), route, 'frozen decision vs independently routed outcomes') or True))
    matched = {}
    if route['passing_recipe']:
        recipe = route['passing_recipe']
        for seed in cfg['seeds']:
            tags = [f'gpt-{recipe}-s{seed}']
            for kind in ('candidate', 'ablation'):
                tags.append(assess(kind, recipe, seed))
            matched[seed, recipe] = tags
            for tag in tags:
                transfers.add(tag)
                if tag in runs:
                    audit.check('transfer/' + tag, audit_eval, 'transfer', runs[tag], data['transfer'], tok)
        audit.check('same_seed_cross_architecture', compare_architectures, runs, matched)
    if route['probe_recipe']:
        for seed in cfg['seeds']:
            tag = f"gpt-{route['probe_recipe']}-s{seed}"
            probes.add(tag)
            audit.check('name_probe/' + tag, audit_probe, runs[tag], cfg, data['gate'], training[0], tok)
    if route['lookup_diagnostic']:
        assess('gpt', 'lookup-only', 17)
    audit.check('expected_artifacts', matching_artifacts, expected_runs, expected_gates, transfers, probes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    started = perf_counter()
    audit = Audit()
    try:
        run_audit(audit)
    except Exception as err:
        audit.errors['delivery_audit'] = f'{type(err).__name__}: {err}'
    passed = not audit.errors
    result = {'status': 'PASS' if passed else 'FAIL', 'verified_utc': datetime.now(timezone.utc).isoformat(),
              'device': 'cpu', 'verification_script_sha256': sha(Path(__file__)), 'elapsed_seconds': perf_counter()-started,
              'cpu_sample_selection': 'Smallest lexicographic public item ID in each stage, identical across checkpoints.',
              'cpu_absolute_tolerances': {'raw_or_conditional_probability_or_mass': CPU_PROB_ATOL,
                                          'conditional_digit_log_probability': CPU_LOG_ATOL, 'direct_name_log_probability': CPU_PROBE_LOG_ATOL},
              'checks': audit.checks, 'errors': audit.errors}
    path = ROOT / 'Reports/verification.json'
    write_json(path, result)
    print(f"{result['status']} | {len(audit.checks)} checks, {len(audit.errors)} failures | {path}", flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
