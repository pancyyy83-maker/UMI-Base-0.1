"""Supplementary verbatim-continuation probe; it does not measure semantic correctness."""
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from streams import ROOT, TOKEN_DIR, write_json
from inference import LocalModel

PREFIX=48
FUTURE=24
SIZE=64


def sample(lang,part):
    tokens=np.memmap(TOKEN_DIR/f'{lang}_{part}.bin',mode='r',dtype='<u2')
    ends=np.flatnonzero(tokens==1)
    starts=np.concatenate(([0],ends[:-1]+1))
    ids=np.flatnonzero(ends-starts>=PREFIX+FUTURE)
    chosen=np.random.default_rng(61089).choice(ids,size=SIZE,replace=False)
    positions=starts[chosen,None]+np.arange(PREFIX+FUTURE)
    return tokens[positions].astype('int64'),chosen


@torch.inference_mode()
def probe(engine,lang,part):
    rows,ids=sample(lang,part)
    counts=[]
    data=[]
    for start in range(0,SIZE,16):
        x=torch.tensor(rows[start:start+16,:PREFIX],device=engine.device)
        with torch.autocast(engine.device,dtype=torch.bfloat16):
            for _ in range(FUTURE):
                scores=engine.model(x)[:,-1,:]
                scores[:,[0,2,3,4]]=-torch.inf
                x=torch.cat([x,scores.argmax(-1,keepdim=True)],dim=1)
        for i,actual in enumerate(x[:,PREFIX:].cpu().tolist(),start):
            expected=rows[i,PREFIX:].tolist()
            n=next((j for j,(a,b) in enumerate(zip(actual,expected)) if a!=b),FUTURE)
            counts.append(n)
            data.append(dict(article_index=int(ids[i]),matching_prefix=n,
                             context=rows[i,:PREFIX].tolist(),expected=expected,generated=actual))
    return dict(items=len(data),mean_exact_prefix=float(np.mean(counts)),longest=max(counts),
                first_8=sum(n>=8 for n in counts),all_24=counts.count(FUTURE),samples=data)


def main():
    result={}
    for phase in ('pretrain','sft'):
        model=LocalModel(ROOT/'Models'/phase/'best.pt','cuda')
        result[phase]={}
        for lang in ('zh','en'):
            for part in ('train','test'):
                name=lang+'_'+part
                row=probe(model,lang,part)
                result[phase][name]=row
                print(phase,name,{k:v for k,v in row.items() if k!='samples'})
        del model
        torch.cuda.empty_cache()
    write_json(ROOT/'Reports/recall.json',result)


if __name__=='__main__':
    main()
