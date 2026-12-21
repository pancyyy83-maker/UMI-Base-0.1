import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base import *
import numpy as np
from collections import defaultdict
cfg=read(CFG/'binding.json')
def load_all():
    rng=np.random.default_rng(40171)
    tables={}
    scores={}
    language={}
    raw={}
    for seed in cfg['seeds']:
        signature=set()
        for arm in cfg['arms']:
            name=f'bind-{arm}-{seed}'
            done=read(LOG/name/'done.json')
            info=read(LOG/name/'run.json')
            signature.add((done['order'],done['inputs'],done['labels'],done['padded'],done['steps'],info['initial']))
            raw[name]=done
            for panel in cfg['panels']:
                path=LOG/name/(panel+'.json')
                result=read(path)
                prob=np.asarray(result['probabilities'])
                y=np.asarray(result['y'])
                assert (prob.argmax(-1)==result['pred']).all()
                actual=prob.argmax(-1)==y
                v=actual.reshape(-1,2).all(1).astype('float64')
                m=done['metrics'][panel]
                assert abs(v.mean()-m['pair'])<1e-6 and abs((-np.log(np.maximum(prob[np.arange(len(y)),y],1e-45))).mean()-m['nll'])<1e-5
                tables[arm,seed,panel]=v
                language[name+'/'+panel]={l:dict(acc=float(actual.reshape(-1,2)[i::2].mean()),pairs=float(v[i::2].mean())) for i,l in enumerate(('zh','en'))}
        assert len(signature)==1
    passed=True
    for panel in cfg['panels']:
        matrix={a:np.stack([tables[a,s,panel] for s in cfg['seeds']]) for a in cfg['arms']}
        sub={}
        for a,rows in matrix.items():
            metrics=[raw[f'bind-{a}-{s}']['metrics'][panel] for s in cfg['seeds']]
            sub[a]={k:float(np.mean([t[k] for t in metrics])) for k in ('accuracy','pair','nll','brier','ece')}
            sub[a]['seed_pairs']=[int(v.sum()) for v in rows]
            sub[a]['zh']=float(rows[:,::2].mean())
            sub[a]['en']=float(rows[:,1::2].mean())
        idx=rng.integers(0,cfg['test_pairs_per_panel'],(5000,cfg['test_pairs_per_panel']))
        for other in ('gpt','position'):
            diff=matrix['umi']-matrix[other]
            ci=np.percentile(diff.mean(0)[idx].mean(1),[2.5,97.5]).tolist()
            ok=bool((diff.mean(1)>0).all() and diff.mean()>=.05 and ci[0]>0)
            sub['vs_'+other]=dict(mean=float(diff.mean()),ci=ci,by_seed=diff.mean(1).tolist(),ok=ok)
            if panel not in ['direct','bridge']: passed=passed and ok
        scores[panel]=sub
        print(panel,[(k,round(sub[k]['pair'],3),sub[k]['seed_pairs']) for k in cfg['arms']])
    write(REP/'binding-summary.json',dict(promotion=passed,panels=scores,by_language=language,all=raw))
    print('Generalization gate',passed)
    md=['# 三种子的原始对照','','四选一。单题准确率与两题全对率分别计算。zh、en 为各语言两题全对率。Brier 对四个类别求和，ECE 使用十个等宽置信度箱。','','|条件|方法|种子|单题正确 /384|成对正确 /192|zh|en|NLL|Brier|ECE|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for panel in cfg['panels']:
        for a in cfg['arms']:
            for s in cfg['seeds']:
                name=f'bind-{a}-{s}'
                r=raw[name]['metrics'][panel]
                m=language[name+'/'+panel]
                md.append(f"|{panel}|{a}|{s}|{r['correct']}|{r['both']}|{m['zh']['pairs']:.1%}|{m['en']['pairs']:.1%}|{r['nll']:.3f}|{r['brier']:.3f}|{r['ece']:.3f}|")
    md+=['','## 成对准确率差','','单位为百分点，括号给出对相同题对做 5,000 次自助抽样的区间。每一道题先按种子取均值。只反映这些题的抽样变化。','','|面板|UMI 相对 GPT|UMI 相对位置消融|','|---|---:|---:|']
    for p,d in scores.items():
        def diff(k):
            m=d['vs_'+k]
            return f"{m['mean']*100:+.1f} [{m['ci'][0]*100:+.1f}, {m['ci'][1]*100:+.1f}]"
        md.append(f"|{p}|{diff('gpt')}|{diff('position')}|")
    md+=['','## 固定次序下的首个失败对','','按题目编号选取每个面板中种子 17 的 UMI 首次失败。右侧显示三个模型的预测编号。全量预测见各分支日志。']
    for p in cfg['panels']:
        rows=list(lines(DATA/'binding'/(p+'.jsonl')))
        ans={a:read(LOG/f'bind-{a}-17'/(p+'.json'))['pred'] for a in cfg['arms']}
        first=next((k for k,v in enumerate(tables['umi',17,p]) if not v),None)
        if first is None: continue
        md+=['','### '+p,'','~~~text']
        for j in [first*2,first*2+1]:
            md.extend([rows[j]['text'],f"目标 {rows[j]['label']}    GPT {ans['gpt'][j]}    UMI {ans['umi'][j]}    位置 {ans['position'][j]}"])
        md+=['~~~']
    (REP/'binding.md').write_text('\n'.join(md),encoding='utf8')
if __name__=='__main__': load_all()
