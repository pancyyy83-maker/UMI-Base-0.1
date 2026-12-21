"""Deterministic length buckets and answer-only loss masks for bilingual instruction tuning."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from dialog import PAD
from streams import ROOT, read_json, sha256

DIR = ROOT/'Data/sft'
IDS = ('zh','en')


def split_key(group):
    value = int(hashlib.sha256(group.encode()).hexdigest()[:8],16)%1000
    return 'test' if value < 40 else ('val' if value < 80 else 'train')


def make_batch(records, device):
    size = max(len(ids)-1 for ids,_ in records)
    width = (size+7)//8*8
    x = np.full((len(records),width),PAD,dtype=np.int64)
    y = np.full((len(records),width),-100,dtype=np.int64)
    for row,(ids,start) in enumerate(records):
        x[row,:len(ids)-1] = ids[:-1]
        y[row,start-1:len(ids)-1] = ids[start:]
    return torch.from_numpy(x).to(device),torch.from_numpy(y).to(device)


def read_split(part):
    data = DIR/f'{part}.jsonl'
    manifest = read_json(DIR/'manifest.json')
    if sha256(data)!=manifest['splits'][part]['sha256']:
        raise ValueError(f'Instruction data changed: {part}')
    if sha256(ROOT/'Data/tokens/tokenizer.json')!=manifest['tokenizer_sha256']:
        raise ValueError('Tokenizer differs from instruction preprocessing')
    with data.open(encoding='utf8') as f:
        for line in f:
            yield json.loads(line)


class InstructionBatches:
    def __init__(self, cfg):
        self.cfg = cfg
        self.records = []
        self.weights = []
        for row in read_split('train'):
            self.records.append((row['ids'], row['start']))
            self.weights.append(row['copies'])
        self.sample_ids = np.repeat(np.arange(len(self.records)),self.weights)
        self.lengths = np.asarray([len(r[0]) for r in self.records])
        self.count = len(self.sample_ids)//cfg['batch']
        if not self.count:
            raise ValueError('Insufficient SFT examples')
        self.epoch = -1

    def get(self, step):
        epoch, index = divmod(step,self.count)
        if self.epoch != epoch:
            rng = np.random.default_rng([self.cfg['seed'],epoch,102])
            size = self.cfg['batch']
            samples = rng.permutation(self.sample_ids)[:size*self.count]
            # Shuffled inside 32-token bands. Similar lengths share a batch.
            buckets = np.argsort(self.lengths[samples]//32,kind='stable')
            self.order = rng.permutation(samples[buckets].reshape(-1,size),axis=0)
            self.epoch = epoch
        return make_batch([self.records[j] for j in self.order[index]],'cuda')


@torch.inference_mode()
def evaluate_sft(model,cfg,part='val',limit=None,detail=False):
    rows = defaultdict(list)
    for row in read_split(part):
        rows[row['lang']].append(row)
    result = {}
    model.eval()
    for lang in IDS:
        selected = rows[lang][:limit]
        totals = defaultdict(lambda:[0.,0,0,0])
        batch = min(cfg['micro'],24)
        selected.sort(key=lambda row:len(row['ids']))
        for offset in range(0,len(selected),batch):
            chunk = selected[offset:offset+batch]
            x,y = make_batch([(r['ids'],r['start']) for r in chunk],'cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z = model(x)
                losses = F.cross_entropy(z.flatten(0,1),y.reshape(-1),ignore_index=-100,reduction='none').view_as(y)
            values = torch.stack((losses.sum(dim=1),(y!=-100).sum(dim=1),(z.argmax(-1)==y).sum(dim=1)),dim=1).tolist()
            for row,(loss,count,hits) in zip(chunk,values):
                for group in ('all',row['source']):
                    total = totals[group]
                    total[0] += loss
                    total[1] += int(count)
                    total[2] += int(hits)
                    total[3] += 1
        metrics = {k:dict(nll=v[0]/v[1],ppl=math.exp(v[0]/v[1]),tokens=v[1],top1=v[2]/v[1],examples=v[3])
                   for k,v in totals.items()}
        result[lang] = metrics if detail else metrics['all']
    return result
