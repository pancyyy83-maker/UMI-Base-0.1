import sys,json,time,hashlib,random,math,os
from pathlib import Path
P=Path(__file__).resolve().parents[1]
OLD=P.parent/'Bilingual-02'
ONE=P.parent/'Bilingual-01'
REP=P/'Reports'
LOG=P/'Logs'
MOD=P/'Models'
DATA=P/'Data'
CFG=P/'configs'
for d in [REP,LOG,MOD,DATA,CFG]: d.mkdir(exist_ok=True)
sys.path.insert(0,str(OLD/'src'))
import binding as old
from base import sha,read,write,append,lines
from learn import store
from binding import torch,nn,F,np,metrics,assess,packed,tok,digits
source=OLD/'Models/mix/best.pt'
def load_state():
    old.digest_input()
    assert sha(source)==read(OLD/'Reports/selection.json')['sha']=='d81242c2c7f3e108fbf45dbaf581e5419dc0443d7af5ff4dc982317bb40549f7'
    torch.set_num_threads(3)
    assert torch.cuda.is_available()
    return torch.load(source,map_location='cpu',weights_only=True)
def snapshot():
    paths=[q for d in ['configs','src','Models','Data/binding','Reports','Logs'] for q in (OLD/d).rglob('*') if q.is_file() and '__pycache__' not in q.parts and not q.name.startswith('chat-')]
    paths.extend([ONE/'src/network.py',ONE/'src/model.py',ONE/'Data/tokens/tokenizer.json'])
    return {q.relative_to(P.parent).as_posix():sha(q) for q in sorted(paths)}
if __name__=='__main__':
    d=snapshot()
    p=REP/'previous.json'
    if p.exists(): assert read(p)==d
    else: write(p,d)
    st=load_state()
    print('verified',len(d),'files. Origin:',st['phase'],st['step'],torch.cuda.get_device_name())
