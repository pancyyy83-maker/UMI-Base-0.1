import sys,math,hashlib,time,json,os,random,re
from pathlib import Path
P=Path(__file__).resolve().parents[1]
FOUR=P.parent/'Bilingual-04'
sys.path.insert(1,str(FOUR/'src'))
from core import torch,nn,F,np,source,backbone,read,write,sha,append,store,lines,ONE,TWO,tok
from features import T,N,U,H,atoms,featurize,encode_bank,split_story
D,M,L,R,C=[P/s for s in ['Data','Models','Logs','Reports','configs']]
for s in [D,M,L,R,C]:s.mkdir(exist_ok=True)
cfg=read(C/'plan.json')
def prior():
    files=[p for p in FOUR.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    files.extend(P.parent/q for q in read(FOUR/'Reports/prior.json'))
    return {p.relative_to(P.parent).as_posix():sha(p) for p in sorted(set(files))}
def check():
    fp=R/'prior.json'
    obj=prior()
    if fp.exists():assert read(fp)==obj
    else:write(fp,obj)
    assert all(obj[p]==v for p,v in read(FOUR/'Reports/prior.json').items())
    print('Prior files',len(obj),torch.__version__,torch.cuda.get_device_name(),len(backbone().blocks))
if __name__=='__main__':check()
