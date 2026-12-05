"""Deterministic packed-window training and token-weighted held-out evaluation."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
TOKEN_DIR = ROOT / 'Data' / 'tokens'


def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


class WindowDeck:
    """Shuffle nonoverlapping sequence windows each pass, independently per stream."""
    def __init__(self, path, length, per_batch, seed):
        self.data = np.memmap(path, dtype='<u2', mode='r')
        self.length, self.per_batch, self.seed = length, per_batch, seed
        self.count = (len(self.data) - 1) // length
        if self.count < per_batch:
            raise ValueError(f'Not enough text in {path}')
        self.epoch = -1

    def window_ids(self, step):
        offset, remaining = step * self.per_batch, self.per_batch
        indexes = []
        while remaining:
            epoch, within = divmod(offset, self.count)
            if self.epoch != epoch:
                self.order = np.random.default_rng([self.seed, epoch]).permutation(self.count)
                self.epoch = epoch
            take = min(remaining, self.count - within)
            indexes.extend(self.order[within:within + take])
            remaining -= take
            offset += take
        return np.asarray(indexes, dtype='<i8')

    def get(self, step):
        ids = self.window_ids(step)
        offsets = ids[:, None] * self.length + np.arange(self.length + 1)
        return self.data[offsets], ids


class TrainStream:
    def __init__(self, cfg, fraction, seed):
        name = 'full' if fraction == 1.0 else 'half'
        n_control = cfg['control_per_batch']
        self.decks = [WindowDeck(TOKEN_DIR / f'{domain}_{name}_train.bin', cfg['context'], per_batch,
                                 seed + cfg['stream_seed_offset'] + index)
                      for index, (domain, per_batch) in enumerate((('natural', cfg['batch']-n_control), ('control', n_control)))]

    def get(self, step):
        selected = [deck.get(step) for deck in self.decks]
        rows = np.concatenate([rows for rows, _ in selected]).astype(np.int64)
        signature = np.concatenate([ids for _, ids in selected]).tobytes()
        return torch.from_numpy(rows).to('cuda'), hashlib.sha256(signature).hexdigest()


@torch.inference_mode()
def corpus_score(model, path, length, batch=32, documents=None):
    """Score each within-document next-token transition once in fixed blocks; pad only right."""
    data = np.memmap(path, dtype='<u2', mode='r')
    spans = documents if documents is not None else [(0, len(data))]
    records = [(start,min(end,start+length+1)) for begin,end in spans for start in range(begin,end-1,length)]
    total, count, hits = 0., 0, 0
    model.eval()
    for idx in range(0,len(records),batch):
        chunk = records[idx:idx+batch]
        rows = np.zeros((len(chunk), length+1), dtype=np.int64)
        targets = np.full((len(chunk), length), -100, dtype=np.int64)
        for i,(left,right) in enumerate(chunk):
            tokens = data[left:right]; rows[i,:len(tokens)] = tokens
            targets[i,:len(tokens)-1] = tokens[1:]
        x = torch.from_numpy(rows[:,:-1]).to('cuda'); y = torch.from_numpy(targets).to('cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(x)
        total += F.cross_entropy(logits.flatten(0,1).float(), y.flatten(), reduction='sum', ignore_index=-100).item()
        hits += (logits.argmax(-1) == y).sum().item()
        count += int((targets!=-100).sum())
    if not count:
        raise ValueError('Empty evaluation set')
    nll = total/count
    return {'nll':nll,'ppl':float(np.exp(nll)),'tokens':count,'top1':hits/count}


def boundaries(path, eos):
    data = np.memmap(path, dtype='<u2', mode='r')
    ends = (np.flatnonzero(data == eos) + 1).tolist()
    if not ends or ends[-1] != len(data):
        ends.append(len(data))
    return list(zip([0]+ends[:-1],ends))
