import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base import *
from overlap import text_data,tok
from scoring import score,answer_batches,packmetrics
from assess import variants
from model import build_model
import torch
def main():
    seen={norm(q[0]) for q in text_data()}
    for row in lines(DATA/'sets/curriculum.jsonl'):
        prefix=row['ids'][:row['start']]
        last=len(prefix)-1-prefix[::-1].index(2)
        seen.add(norm(tok.decode(prefix[last:])))
    exclusions={}
    metrics={}
    for part in ['val','test']:
        excluded={}
        for row in lines(DATA/'sets'/f'{part}.jsonl'):
            if len(row['turns'])==1: continue
            matches=[s for s in row['turns'][::2] if norm(s) in seen]
            if matches: excluded[row['group']]=matches
        exclusions[part]=excluded
        print(part,len(excluded),sorted(set(s for v in excluded.values() for s in v))[:14])
        if part!='test': continue
        for lab,f in {**variants(),'short':MOD/'short/best.pt'}.items():
            model_state=torch.load(f,map_location='cpu',weights_only=True)
            model=build_model(model_state['model_cfg'])
            model.load_state_dict(model_state['model'])
            model.cuda()
            results={}
            for l in ('zh','en'):
                rows=[r for r in lines(DATA/'sets/answer_test.jsonl') if r['lang']==l and r['group'] not in excluded]
                m=score(model,answer_batches(rows,100000))
                results[l]=dict(**m,n=len(rows))
            print(lab,[(v['n'],round(v['ppl'],2)) for v in results.values()])
            metrics[lab]=results
            del model
    write(REP/'strict.json',dict(excluded=exclusions,metrics=metrics))
if __name__=='__main__':
    torch.set_num_threads(3)
    main()
