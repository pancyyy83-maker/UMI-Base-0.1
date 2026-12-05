"""Prepare identical supervised targets with either complete or split causal histories."""
from dataclasses import dataclass
import hashlib

import numpy as np
import torch

from round_common import ROOT,read_rows


@dataclass
class Record:
    id: str
    task: str
    tokens: np.ndarray
    label_index: int


def encode_records(path,tok):
    eos=tok.token_to_id('<eos>'); records=[]
    for row in read_rows(path):
        prefix=tok.encode(row['prompt'],add_special_tokens=False).ids
        answer=tok.encode(row['answer'],add_special_tokens=False).ids
        tokens=tok.encode(row['prompt']+row['answer']+'\n',add_special_tokens=False).ids+[eos]
        if not row['prompt'].endswith('=') or len(answer)!=1 or tokens[:len(prefix)+1]!=prefix+answer:
            raise ValueError(f"Ambiguous response boundary in record {row['id']}")
        records.append(Record(row['id'],row['task'],np.asarray(tokens,dtype=np.int64),len(prefix)))
    return records


class Deck:
    """Iterate a seeded permutation per epoch, including the last short piece."""
    def __init__(self, items, salt):
        self.items=np.asarray(items,dtype='<i8'); self.salt=salt; self.epoch=-1

    def take(self,step,n):
        offset=step*n; remaining=n; chunks=[]
        while remaining:
            epoch,index=divmod(offset,len(self.items))
            if self.epoch!=epoch:
                rng=np.random.default_rng([self.salt,epoch])
                self.order=rng.permutation(self.items); self.epoch=epoch
            count=min(remaining,len(self.items)-index)
            chunks.append(self.order[index:index+count]); offset+=count; remaining-=count
        return np.concatenate(chunks)


@dataclass
class Selection:
    record_ids: np.ndarray
    natural_offsets: np.ndarray
    cuts: dict
    schedule_hash: str


class Sampler:
    def __init__(self,records,cfg,seed,lookup_only=False):
        self.records=records; self.cfg=cfg; self.seed=seed; self.lookup_only=lookup_only
        self.natural=np.memmap(ROOT/'Data/natural_train.bin',dtype='<u2',mode='r')
        self.counts={'lookup':32} if lookup_only else cfg['tasks_per_update']
        self.decks={task:Deck([i for i,r in enumerate(records) if r.task==task],seed+9011+j)
                    for j,task in enumerate(self.counts)}
        self.natural_deck=Deck(np.arange((len(self.natural)-1)//cfg['natural_length']),seed+24104)

    def select(self,step):
        ids=np.concatenate([self.decks[t].take(step,n) for t,n in self.counts.items()])
        natural_count=0 if self.lookup_only else self.cfg['natural_per_update']
        natural=(self.natural_deck.take(step,natural_count)*self.cfg['natural_length']
                 if natural_count else np.empty(0,dtype='<i8'))
        rng=np.random.default_rng([self.seed,step,831127]); cuts={}
        if not self.lookup_only:
            for j in sorted(rng.choice(len(ids),self.cfg['cuts_per_update'],replace=False).tolist()):
                cuts[j]=int(rng.integers(1,self.records[ids[j]].label_index+1))
        cut_vector=np.asarray([cuts.get(j,0) for j in range(len(ids))],dtype='<i8')
        digest=hashlib.sha256(ids.tobytes()+natural.astype('<i8').tobytes()+cut_vector.tobytes()).hexdigest()
        return Selection(ids,natural,cuts,digest)

    def build(self,s,cut_context,eos,pad):
        parts=[]; role_count=lookup_count=reset_roles=natural_count=0
        digest=hashlib.sha256()
        for j,idx in enumerate(s.record_ids):
            rec=self.records[idx]; y=rec.tokens
            digest.update(y.astype('<u2').tobytes()); digest.update(b'\xfe\xff')
            kind=2 if rec.task=='lookup' else 1
            lookup_count+=int(kind==2); role_count+=int(kind==1)
            split=s.cuts.get(j) if cut_context else None
            ranges=((0,split),(split,len(y))) if split else ((0,len(y)),)
            reset_roles+=int(split is not None and kind==1)
            for left,right in ranges:
                seq=y[left:right]; x=np.empty_like(seq); x[0]=eos; x[1:]=seq[:-1]
                position=rec.label_index-left if left<=rec.label_index<right else -1
                parts.append((x,seq,position,kind))
        for offset in s.natural_offsets:
            sequence=self.natural[offset:offset+self.cfg['natural_length']+1].astype(np.int64)
            digest.update(sequence[1:].astype('<u2').tobytes()); digest.update(b'\xfe\xff')
            parts.append((sequence[:-1],sequence[1:],-1,0)); natural_count+=len(sequence)-1
        length=max(len(part[1]) for part in parts); cols=((length+7)//8)*8
        if cols>self.cfg['context']:
            raise ValueError('Training example exceeds the common context')
        x=np.full((len(parts),cols),pad,dtype=np.int64); y=np.full_like(x,-100)
        mark=np.zeros_like(x,dtype=np.int8); count=0
        for row,(observed,targets,position,kind) in enumerate(parts):
            n=len(targets); x[row,:n]=observed; y[row,:n]=targets; count+=n
            if position>=0:
                mark[row,position]=kind
        stats={'tokens':count,'role_digits':role_count,'lookup_digits':lookup_count,'natural_tokens':natural_count,
               'reset_roles':reset_roles,'reset_records':len(s.cuts) if cut_context else 0,
               'schedule_hash':s.schedule_hash,'target_hash':digest.hexdigest()}
        return (torch.from_numpy(x),torch.from_numpy(y),torch.from_numpy(mark)),stats
