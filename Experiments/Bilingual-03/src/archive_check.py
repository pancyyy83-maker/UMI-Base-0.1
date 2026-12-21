import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from summarize import table,line,md
from frozen import Reader,load_head,c,tensorize,examine,replay,validate
from base import norm
from probes import collect
import gc
def check():
    validate()
    state=load_state()
    assert read(REP/'previous.json')==snapshot()
    verified=read(REP/'verified.json')
    full=read(REP/'summary.json')
    fr=read(REP/'frozen.json')
    assert len(fr['runs'])==9
    tests={p:tensorize(p) for p in c['panels']}
    rows=['# 固定语言骨干，只更新两个投影','','观察到全量训练的语言退化后增加，另行计分。用方向题、相同数据顺序、512 步和相同投影学习率。逐个断点加载三种读出。','',
        *table(['模型','秒','MiB','单跳','前段','后段','主动','无括号','被动','换动词'])]
    detail=['','每项 160 对，中文与英文各 80 对。只训练 262,144 个参数。以下为逐题概率重算结果。','',
        *table(['模型','题型','单题 /320','成对 /160','中 /80','英 /80','NLL','Brier','ECE'])]
    n=0
    for r in fr['runs']:
        key=r['name']
        a,seed=key.split('-')
        m=Reader(state,a)
        p=MOD/'frozen'/key/'resume.pt'
        log=LOG/'frozen'/key
        assert sha(p)==r['sha'] and r==read(log/'done.json')
        ck=torch.load(p,map_location='cpu',weights_only=True)
        assert ck['uid']==read(log/'run.json')
        assert ck['uid']['initial']==sha(source) and ck['uid']['code']==sha(P/'src/frozen.py')
        assert ck['step']==512 and ck['curve']==read(log/'curve.json')
        assert ck['uid']['protocol']==sha(CFG/'frozen.md') and ck['uid']['parent']==read(LOG/('direction-'+key)/'run.json')
        assert r['order']==read(LOG/('direction-'+key)/'done.json')['order']
        load_head(m,ck)
        m.cuda()
        opt=torch.optim.AdamW(list(m.keys.parameters())+list(m.query.parameters()),fused=True)
        opt.load_state_dict(ck['opt'])
        assert len(opt.state)==2 and all(int(item['step'])==512 for item in opt.state.values())
        rows.append(line([key,round(r['seconds'],2),r['peak'],*[r['metrics'][t]['both'] for t in c['panels']]]))
        for t,pack in tests.items():
            path=log/(t+'.json')
            v=r['metrics'][t]
            n+=examine(path,pack[-1].cpu().numpy(),v,replay(m,pack))
            z=read(path)
            good=(np.asarray(z['pred'])==np.asarray(z['y'])).reshape(-1,2).all(1)
            detail.append(line([key,t,v['correct'],v['both'],int(good[::2].sum()),int(good[1::2].sum()),*[round(v[j],4) for j in ('nll','brier','ece')]]))
        del m,ck,opt
        gc.collect()
    for a in c['arms']:
        rows.append(line([a+' 均值','—','—',*[f'{r:.2%}' for r in fr['means'][a]]]))
    md('frozen.md',rows+detail)
    free=read(REP/'free.json')['results']
    preserved=read(LOG/'frozen/join-17/unchanged.json')
    assert preserved['val']==free['mix']['val'] and preserved['identical_generations']==256
    language=['# 语言验证与自由生成','','原文、新文本、问答三列为 02 固定验证子集的中文 / 英文困惑度。使用 02 的 scoring.metrics 及初始验证分区。每个模型另有 256 个无名单提示，每次最多 24 个词元。只提正确候选和完整姓名均按去除标点和空白后的字符串判断。可能出现子串误命中。两问都只提正确候选才算一对。末列为在生成上限内自行停止的回答数。','',
        *table(['模型','原文','新文本','问答','提及正确名','仅正确候选','成对 /128','整答等于姓名','结束'])]
    qset=collect()
    for k,v in free.items():
        fs=read(LOG/'free'/(k+'.json'))
        assert len(fs)==len(qset)==256
        for q,x in zip(qset,fs):
            assert all(q[key]==x[key] for key in q)
            hits=set(a for a in q['names'] if norm(a) in norm(x['text']))
            assert x['sole']==(hits=={q['gold']}) and x['hit']==(q['gold'] in hits)
            assert x['exact']==(norm(x['text'])==norm(q['gold']))
        assert v['both']==sum(x['sole'] and y['sole'] for x,y in zip(fs[::2],fs[1::2]))
        scores=lambda j:' / '.join('%.2f'%v['val'][j+'_'+l]['ppl'] for l in ['zh','en'])
        language.append(line([f'[{k}](../Logs/free/{k}.json)',*[scores(j) for j in ('article','new','qa')],*[v[q] for q in ('hit','sole','both','exact','end')]]))
    language+=['','冻结读出的骨干继承 mix。训练结束核对九份骨干张量全部一致。对 join-17 重新计算六组语言验证值和 256 条生成，逐项与 mix 相同。','',
               '## 文件顺序中最先出现的中英文问题','','保留所有模型的原输出，可能有截断、重复、乱码和答非所问。']
    for i in (0,2,64,66,128,130,192,194):
        q=qset[i]
        language+=['',f"### {q['panel']} · {q['lang']}",'',q['query'],'',f"目标姓名为 {q['gold']}。",'',*table(['模型','真实输出','正常结束'])]
        for k in free:
            x=read(LOG/'free'/(k+'.json'))[i]
            language.append(line([k,x['text'].replace('|','&#124;').replace('\n',' ↵ ').replace('<','&lt;') or '（空）','是' if x['end'] else '否']))
    md('language.md',language)
    assert len(verified['checkpoints'])==30
    for k,h in verified['checkpoints'].items(): assert sha(MOD/k/'resume.pt')==h
    allruns=full['train']+fr['runs']
    result=dict(full_checkpoints=30,frozen_heads=9,old_files=len(read(REP/'previous.json')),all_prior_hashes_match=True,
        predictions_replayed=verified['identical_probabilities']+n,classifications_checked=verified['classified']+n,free_checked=2048,
        train_seconds=sum(r.get('time',r.get('seconds')) for r in allruns),targets=16384*len(allruns),
        train_inputs=sum(r.get('input',r.get('inputs')) for r in allruns),peak_allocated_mib=max(r['peak'] or 0 for r in allruns),
        model_bytes=sum(f.stat().st_size for f in MOD.rglob('*.pt')))
    write(REP/'checked.json',result)
    print(result)
if __name__=='__main__':check()
