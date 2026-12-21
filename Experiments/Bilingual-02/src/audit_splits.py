import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base import *
import torch, numpy as np
from scoring import tok,answer_batches,lm_batches,score
from model import build_model
from assess import variants
def main():
    torch.set_num_threads(3)
    strict=read(REP/'strict.json')
    folder=DATA/'strict'
    folder.mkdir(exist_ok=True)
    snapshot={}
    res={}
    for part in ['val','test']:
        blocked=set(strict['excluded'][part])
        rows=list(lines(DATA/'sets'/f'{part}.jsonl'))
        np.random.default_rng(616).shuffle(rows)
        keep=[r for r in rows if r['group'] not in blocked]
        snapshot[part]=len(keep)
        with (folder/f'{part}.jsonl').open('w',encoding='utf8',newline='\n') as f:
            for r in keep: f.write(json.dumps(r,ensure_ascii=False)+'\n')
        for l in ('zh','en'):
            buf=[]
            for r in keep:
                if r['lang']!=l: continue
                turns=r['turns']
                for j,s in enumerate(turns):
                    if len(turns)>1: buf.append(2+j%2)
                    buf.extend(tok.encode(s,add_special_tokens=False).ids)
                    buf.append(1)
            np.asarray(buf,dtype='<u2').tofile(folder/f'{l}_{part}.bin')
            if l=='en': assert sha(folder/f'{l}_{part}.bin')==sha(DATA/'tokens'/f'{l}_{part}.bin')
        ans=[r for r in lines(DATA/'sets'/f'answer_{part}.jsonl') if r['group'] not in blocked]
        with (folder/f'answer_{part}.jsonl').open('w',encoding='utf8',newline='\n') as f:
            for r in ans: f.write(json.dumps(r,separators=(',',':'))+'\n')
    full=read(REP/'evaluation.json')
    full['short']=read(REP/'short-evaluation.json')
    for label,path in {**variants(),'short':MOD/'short/best.pt'}.items():
        st=torch.load(path,map_location='cpu',weights_only=True)
        model=build_model(st['model_cfg'])
        model.load_state_dict(st['model'])
        model.cuda()
        test=score(model,lm_batches(folder,'zh','test',999999))
        val=score(model,lm_batches(folder,'zh','val',192))
        qa=score(model,answer_batches([r for r in lines(folder/'answer_val.jsonl') if r['lang']=='zh'],256))
        d=dict(new_zh=test,qa_zh=strict['metrics'][label]['zh'],qa_en=strict['metrics'][label]['en'],new_en=full[label]['metrics']['new_en'],val_zh=val,val_qa=qa)
        if label in ['continue','pure','mix','chosen','short']:
            stage='mix' if label=='chosen' else label
            row=next(t for t in read(LOG/stage/'curve.json') if t['step']==st['step'])
            target='new_zh' if label=='continue' else 'qa_zh'
            d['delta']=((val if label=='continue' else qa)['nll']-row['val'][target]['nll'])/4
        print(label,round(test['ppl'],3),round(d.get('delta',0.),6))
        res[label]=d
        del model
    write(REP/'strict-text.json',dict(counts=snapshot,metrics=res,files={p.name:sha(p) for p in folder.glob('*')}))
if __name__=='__main__':main()
