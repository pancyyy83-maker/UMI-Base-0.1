import sys,math,time,re,random,os,json,hashlib
from pathlib import Path
P=Path(__file__).resolve().parents[1]
ONE,TWO,THREE=[P.parent/f'Bilingual-0{i}' for i in [1,2,3]]
D,M,L,R,C=[P/name for name in ['Data','Models','Logs','Reports','configs']]
for p in (D,M,L,R,C): p.mkdir(exist_ok=True)
sys.path.insert(0,str(TWO/'src'))
from base import read,write,lines,append,sha
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
from model import build_model
from learn import store
from scoring import tok
torch.set_num_threads(3)
cfg=read(C/'plan.json')
source=TWO/'Models/mix/best.pt'
def backbone():
    assert sha(source)==read(TWO/'Reports/selection.json')['sha']=='d81242c2c7f3e108fbf45dbaf581e5419dc0443d7af5ff4dc982317bb40549f7'
    state=torch.load(source,map_location='cpu',weights_only=True)
    assert state['step']==500 and state['tokenizer']==sha(TWO/'Data/tokens/tokenizer.json')
    model=build_model(state['model_cfg'])
    model.load_state_dict(state['model'])
    model.requires_grad_(False).eval()
    assert sum(x.numel() for x in model.parameters())==31605760
    return model
def fingerprint():
    paths=[q for q in THREE.rglob('*') if q.is_file() and '__pycache__' not in q.parts]
    paths+=[P.parent/q for q in read(THREE/'Reports/previous.json')]
    paths+=[TWO/'Data/tokens/tokenizer.json']
    return {p.relative_to(P.parent).as_posix():sha(p) for p in sorted(set(paths))}
if __name__=='__main__':
    s=fingerprint()
    fp=R/'prior.json'
    if fp.exists(): assert read(fp)==s
    else: write(fp,s)
    assert all(s[p]==h for p,h in read(THREE/'Reports/previous.json').items())
    print(len(s),torch.__version__,torch.cuda.get_device_name(),len(backbone().blocks))
