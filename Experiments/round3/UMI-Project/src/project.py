"""Shared files, raw-text encoding and deterministic training selections."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
ENTRY = re.compile(r'([0-3]) ([A-Za-z]+)')
TASKS = ('lookup', 'actor', 'patient')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def rows(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8-sig') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    os.replace(tmp, path)


def save_weights(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    torch.save(data, tmp)
    os.replace(tmp, path)


def tensor_sha(state):
    h = hashlib.sha256()
    for name, value in state.items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def codec():
    return Tokenizer.from_file(str(ROOT / 'Data/tokenizer.json'))


def encode_prompt(prompt, tok):
    """Parse only the printed cast header. Leave the entire remainder as unannotated text."""
    header, separator, remainder = prompt.partition('\n')
    matches = list(ENTRY.finditer(header))
    names = [m[2] for m in matches]
    digits = [int(m[1]) for m in matches]
    if (not separator or not remainder.endswith('=') or len(set(names)) != 4
            or sorted(digits) != [0, 1, 2, 3]
            or header != 'Cast: ' + ', '.join(m[0] for m in matches) + '.'):
        raise ValueError('Expected four distinct names and printed digits plus an unanswered prompt')
    enc = tok.encode(prompt, add_special_tokens=False)
    positions = [None] * 4
    for m, digit in zip(matches, digits):
        left, right = m.span(2)
        tokens = [i for i, (a, b) in enumerate(enc.offsets) if a < right and b > left]
        if len(tokens) != 1 or tok.decode([enc.ids[tokens[0]]]).strip() != m[2]:
            raise ValueError('Cast name must be a single complete token')
        positions[digit] = 1 + tokens[0]
    start = len(header) + 1
    body_index = next((i for i, (a, b) in enumerate(enc.offsets) if a == start and b > a), None)
    if body_index is None or tok.decode([enc.ids[-1]]) != '=':
        raise ValueError('Body or answer boundary does not align with BPE')
    return [tok.token_to_id('<eos>'), *enc.ids], positions, body_index + 1


class Examples:
    def __init__(self, items, tok, device, context=128):
        encoded = [encode_prompt(item['prompt'], tok) for item in items]
        width = (max(len(e[0]) for e in encoded) + 7) // 8 * 8
        if width > context:
            raise ValueError('Prompt exceeds supported context')
        n = len(items)
        ids = np.full((n, width), tok.token_to_id('<pad>'), dtype=np.int64)
        body = np.zeros((n, width), dtype=bool)
        pos = np.empty((n, 4), dtype=np.int64)
        self.length = np.empty(n, dtype=np.int64)
        for i, (tokens, cast, first) in enumerate(encoded):
            self.length[i] = len(tokens)
            ids[i, :len(tokens)] = tokens
            body[i, first:len(tokens)] = True
            pos[i] = cast
        self.inputs = tuple(torch.from_numpy(a).to(device) for a in (ids, self.length - 1, pos, body))
        self.items = items
        self.ids = [row['id'] for row in items]
        if len(set(self.ids)) != n:
            raise ValueError('Duplicate question ID')
        self.targets = None
        self.groups = {}
        if all('answer' in row for row in items):
            self.targets = torch.tensor([int(row['answer']) for row in items], device=device)
            self.groups = {task: [i for i, row in enumerate(items) if row['task'] == task] for task in TASKS}
        elif any(set(row) != {'id', 'prompt'} for row in items):
            raise ValueError('Blind inference accepts ID and public prompt only')
        self.digits = torch.tensor([tok.encode(str(i), add_special_tokens=False).ids[0] for i in range(4)],device=device)
        self.device = device

    def take(self, indices):
        index = torch.as_tensor(indices, device=self.device)
        return tuple(t.index_select(0, index) for t in self.inputs), index


class Schedule:
    """Random permutations regenerated per deterministic epoch, restartable at any step."""
    def __init__(self, groups, counts, seed):
        self.groups = {k: np.asarray(groups[k], dtype='<i8') for k in counts}
        self.counts, self.seed, self.cache = counts, seed, {}
        if any(not len(v) for v in self.groups.values()):
            raise ValueError('Requested task missing from the training set')

    def at(self, step):
        parts = []
        for task, n in self.counts.items():
            pool = self.groups[task]
            offset, remaining = step * n, n
            while remaining:
                epoch, start = divmod(offset, len(pool))
                if (task, epoch) not in self.cache:
                    generator = np.random.default_rng([self.seed, 17093, TASKS.index(task), epoch])
                    self.cache[task, epoch] = generator.permutation(pool)
                size = min(remaining, len(pool) - start)
                parts.append(self.cache[task, epoch][start:start+size])
                offset += size
                remaining -= size
        return np.concatenate(parts)


def verify_freeze():
    path = ROOT / 'Experiments/freeze.json'
    seal = read(path)
    for filename, expected in seal['files'].items():
        if sha(ROOT / filename) != expected:
            raise ValueError(f'Frozen component changed: {filename}')
    return sha(path)
