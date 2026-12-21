import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base import *
from tokenizers import Tokenizer
import torch, math
import torch.nn.functional as F
import numpy as np
from dialog import prompt_ids
from sft_data import make_batch
tok=Tokenizer.from_file(str(DATA/'tokens/tokenizer.json')) if (DATA/'tokens/tokenizer.json').exists() else Tokenizer.from_file(str(OLD/'Data/tokens/tokenizer.json'))
def packmetrics(nll,hits,count):
    return dict(nll=nll/count,ppl=math.exp(nll/count),accuracy=hits/count,tokens=int(count))
@torch.inference_mode()
def score(model,batches):
    model.eval()
    total=torch.zeros(3,dtype=torch.float64,device='cuda')
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for x,y in batches:
            logits=model(x)
            loss=F.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=-100,reduction='sum')
            total+=torch.stack([loss,(logits.argmax(-1)==y).sum(),(y!=-100).sum()])
    return packmetrics(*total.tolist())
def lm_batches(folder,lang,part,cap):
    arr=np.fromfile(folder/f'{lang}_{part}.bin',dtype='<u2')
    n=min((len(arr)-1)//256,cap)
    for k in range(0,n,24):
        b=min(n-k,24)
        window=torch.from_numpy(arr[k*256:(k+b)*256+1].astype('int64')).to('cuda')
        yield window[:-1].view(b,256),window[1:].view(b,256)
def answer_batches(data,cap):
    data=sorted(data[:cap],key=lambda v:len(v['ids']))
    for k in range(0,len(data),24):
        yield make_batch([(r['ids'],r['start']) for r in data[k:k+24]],'cuda')
def metrics(model,part='val',full=False):
    rows=list(lines(DATA/'sets'/('answer_'+part+'.jsonl')))
    result={}
    for lang in ['zh','en']:
        for name,fd in [('article',OLD),('new',P)]:
            result[name+'_'+lang]=score(model,lm_batches(fd/'Data/tokens',lang,part,999999 if full else 192))
        result['qa_'+lang]=score(model,answer_batches([r for r in rows if r['lang']==lang],999999 if full else 256))
        if full:
            old=[r for r in lines(OLD/'Data/sft'/f'{part}.jsonl') if r['lang']==lang]
            for name in (['old','human']):
                batch=old if name=='old' else [r for r in old if 'oasst' in r['source'].lower()]
                if batch: result[name+'_'+lang]=score(model,answer_batches(batch,999999))
    return result
def objective(info,stage):
    return sum(info[t+'_'+l]['nll'] for l in ['zh','en'] for t in ['article','new' if stage=='continue' else 'qa'])/4
@torch.inference_mode()
def generate(model,inputs,limit=72,temp=0.0,seed=717):
    model.eval()
    b=len(inputs)
    work=torch.zeros((b,max(map(len,inputs))+limit),dtype=torch.long,device='cuda')
    for j,a in enumerate(inputs): work[j,:len(a)]=torch.tensor(a,device='cuda')
    pos=torch.tensor([len(q)-1 for q in inputs],device='cuda')
    rows=torch.arange(b,device='cuda')
    done=torch.zeros(b,device='cuda',dtype=torch.bool)
    output=[]
    gen=torch.Generator(device='cuda').manual_seed(seed)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for i in range(limit):
            last=model(work[:,:max(map(len,inputs))+i])[rows,pos].float()
            last[:,[0,2,3,4]]=-torch.inf
            if temp:
                v,idx=last.topk(40)
                pred=idx.gather(1,torch.multinomial((v/temp).softmax(-1),1,generator=gen)).squeeze(1)
            else: pred=last.argmax(-1)
            pred.masked_fill_(done,1)
            pos+=1
            work[rows,pos]=pred
            output.append(pred)
            done|=pred.eq(1)
            if bool(done.all()): break
    ret=[]
    for ids in torch.stack(output,1).tolist():
        stop=1 in ids
        if stop: ids=ids[:ids.index(1)]
        ret.append(dict(text=tok.decode(ids),tokens=ids,end=stop))
    return ret
def dialog(model,which='dev',temp=0.0):
    qs=questions(which)
    rec=[dict(lang=l,kind=k,prompt=q,criterion=c,mode=m,history=[]) for l,k,q,c,m in qs]
    for turn in range(2):
        selected=[r for r in rec if len(r['prompt'].split('~'))>turn]
        if not selected: continue
        inputs=[prompt_ids(tok,r['history'],r['prompt'].split('~')[turn],184) for r in selected]
        for row,g in zip(selected,generate(model,inputs,temp=temp,seed=47008+turn)):
            row['history'].append([row['prompt'].split('~')[turn],g['text']])
            row.update(g)
    for r in rec:
        text=r['text']
        grams=list(zip(*(r['tokens'][i:] for i in range(4))))
        r['repeat4']=(len(grams)-len(set(grams)))/max(len(grams),1)
        r['hit']=(text.strip()==r['criterion'] if r['mode']=='exact' else r['criterion'].casefold() in text.casefold() if r['mode']=='contains' else None)
        r['form_zh']=bool(r['end'] and re.search('[\u3400-\u9fff]',text) and re.search('[。？！!?]$',text.strip()) and '\ufffd' not in text and r['repeat4']<.10) if r['lang']=='zh' else None
    return rec
def summary(rows):
    out={}
    for k in ['hit','repeat4','form_zh','end']:
        v=[r[k] for r in rows if r[k]!=None]
        out[k]=sum(v)/max(len(v),1)
    return out
