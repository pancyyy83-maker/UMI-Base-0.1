import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base import *
import torch,numpy as np
from model import build_model
from scoring import tok,metrics,dialog,summary
from collections import defaultdict
from sequence import assess
def variants():
    sel=read(REP/'selection.json')
    return {'01-pre':OLD/'Models/pretrain/best.pt','01-chat':OLD/'Models/sft/best.pt','continue':MOD/'continue/best.pt','pure':MOD/'pure/last.pt','mix':MOD/'mix/last.pt','chosen':MOD/sel['selected']/'best.pt'}
def answerbank():
    bank=defaultdict(set)
    for row in lines(OLD/'Data/sft/train.jsonl'):
        for q,a in row['turns']: bank[norm(a)].add('01:'+row['source'])
    for row in lines(DATA/'sets/curriculum.jsonl'):
        bank[norm(tok.decode(row['ids'][row['start']:]))].add('02:'+row['src'])
    for row in lines(DATA/'sets/train.jsonl'):
        for a in row['turns'][1::2]: bank[norm(a)].add('02-doc:'+row['src'])
    return bank
def main():
    torch.set_num_threads(3)
    assert sha(CFG/'heldout.txt')==read(REP/'frozen.json')['heldout.txt']
    sel=assess()
    bank=answerbank()
    results={}
    for label,f in variants().items():
        h=sha(f)
        r=next((data for data in results.values() if data['sha']==h),None)
        if r:
            results[label]=r
            continue
        print('Testing',label,h[:12])
        state=torch.load(f,map_location='cpu',weights_only=True)
        assert state['tokenizer']==sha(DATA/'tokens/tokenizer.json')
        model=build_model(state['model_cfg'])
        model.load_state_dict(state['model'])
        model.cuda().eval()
        result=dict(sha=h,step=state['step'],metrics=metrics(model,'test',True))
        for mode,temp in [('greedy',0.),('sample',.50)]:
            cases=dialog(model,'heldout',temp)
            for row in cases:
                n=norm(row['text'])
                row['match']=sorted(bank.get(n,[])) if n else []
            result[mode]=dict(summary=summary(cases),exact_matches=sum(bool(r['match']) for r in cases),cases=cases)
        results[label]=result
        write(REP/'eval-partial.json',results)
        print(label,[round(v['ppl'],2) for v in result['metrics'].values()],result['greedy']['summary'],result['greedy']['exact_matches'])
        del model
    write(REP/'evaluation.json',results)
    notes=['# 固定新题实录','', '按题目排列。先显示贪心结果，再显示温度 0.50 的固定种子样本。全部回答统一限制为 72 个生成词元。标签“重合”只表示规范化后与问答或会话答案库完全一致。结束符缺失的答案标记为“到上限”。','']
    for i,r in enumerate(results['chosen']['greedy']['cases']):
        notes.extend([f"## {i+1} · {r['lang']} · {r['kind']}",'',r['prompt'].replace('~',' → '),''])
        for mode in ['greedy','sample']:
            notes.extend(['### '+('贪心' if mode=='greedy' else '采样'),''])
            for lab,res in results.items():
                row=res[mode]['cases'][i]
                mark=' · 重合' if row['match'] else ''
                if not row['end']: mark+=' · 到上限'
                notes.extend(['**'+lab+mark+'**','','~~~text', *[q+'\n'+a for q,a in row['history']],'~~~',''])
    (REP/'transcripts.md').write_text('\n'.join(notes),encoding='utf8')
if __name__=='__main__': main()
