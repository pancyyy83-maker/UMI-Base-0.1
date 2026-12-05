"""Shared model, serialization and tokenization contracts for the diagnostic."""
import hashlib
import json
import os
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parents[2]/'UMI-Project'
sys.path.insert(0,str(ROOT/'src/architecture'))
from model_factory import LanguageModel as make_model


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def read_rows(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        return [json.loads(line) for line in f if line.strip()]


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def write_json(path, data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(tmp,path)


def save_state(path,data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp'); torch.save(data,tmp); os.replace(tmp,path)


def weights_hash(model):
    digest=hashlib.sha256()
    for name,value in model.state_dict().items():
        digest.update(name.encode()); digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def tokenizer():
    return Tokenizer.from_file(str(ROOT/'Data/tokenizer.json'))


def load_model(path,device='cuda'):
    data=torch.load(path,map_location='cpu',weights_only=True)
    if data['tokenizer_sha256']!=sha(ROOT/'Data/tokenizer.json'):
        raise ValueError('Checkpoint/tokenizer mismatch')
    model=make_model(data['config'],data['kind'])
    model.load_state_dict(data['model'],strict=True)
    return model.to(device).eval(),tokenizer()
