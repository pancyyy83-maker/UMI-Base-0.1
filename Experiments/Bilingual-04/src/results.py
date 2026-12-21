import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from core import *
from collections import Counter
from base import norm
panels=cfg['panels'];seeds=cfg['seeds']
groups=cfg['arms']+['cut']
def equal(a,b):return np.array([x==y for x,y in zip(a,b)])
def bypair(arr):return np.asarray(arr).reshape(-1,2).all(1)
def interval(delta):
    rng=np.random.default_rng(4802)
    m=delta.mean(0)
    draws=rng.integers(0,len(m),(5000,len(m)))
    return dict(mean=float(delta.mean()),seeds=delta.mean(1).tolist(),ci=np.percentile(m[draws].mean(1),[2.5,97.5]).tolist())
def scores(name,pp,items):
    p,h,g,y=torch.load(L/name/(pp+'.pt'),map_location='cpu',weights_only=True)
    correct=p.argmax(1)==y
    prob=p.max(1).values
    binidx=(prob*10).long().clamp(max=9)
    nll=float(F.nll_loss(p.clamp_min(1.e-28).log(),y))
    cal=sum(float((prob-correct.float())[binidx==i].sum().abs()) for i in range(10))/len(y)
    bs=float((p-F.one_hot(y,p.shape[1])).square().sum(1).mean())
    result=dict(nll=nll,ece=cal,brier=bs,gate=float(g.mean()))
    return (p,h,g,y),result
def main():
    full={};flags={};world={};stats={};pairs={}
    raw={p:list(lines(D/(p+'.jsonl'))) for p in panels}
    voc={p:read(D/(p+'.vocab.json')) for p in panels}
    gen={}
    if (R/'generation.json').exists():gen={k:read(L/f'gen-{k}.json') for k in ['mix','short']}
    aligned=['active','passive','cleft']
    table=[]
    for a in groups+['order']+list(gen):
        flags[a]={};stats[a]={};pairs[a]={}
        for seed in (seeds if a in groups else [0]):
            tag=f'{a}-{seed}' if seed else a
            flags[a][seed]={}
            stats[a][seed]={}
            answers={}
            for j,key in enumerate(panels):
                rows=raw[key]
                gold=[r['answer'] for r in rows]
                mids=[r['mid'] for r in rows]
                out={}
                if a in groups:
                    name=f'join-{seed}' if a=='cut' else tag
                    pp=key+'-cut' if a=='cut' else key
                    (p,f,g,y),out=scores(name,pp,rows)
                    assert [v[t] for v,t in zip(voc[key],y.tolist())]==gold
                    pred=[v[t] for v,t in zip(voc[key],p.argmax(1).tolist())]
                    middle=[v[t] for v,t in zip(voc[key],f.argmax(1).tolist())]
                    conf=p.max(1).values.tolist()
                    out['mid_accuracy']=float(equal(middle,mids).mean())
                    out['mid_pair']=float(bypair(equal(middle,mids)).mean())
                elif a=='order':pred=read(L/f'order-{key}.json')
                else:
                    pred=[r['text'] for r in gen[a] if r['panel']==key]
                ok=equal(list(map(norm,pred)),list(map(norm,gold))) if a in gen else equal(pred,gold)
                hits=bypair(ok)
                same=np.asarray([Counter(tok.encode(r1['passage']).ids)==Counter(tok.encode(r2['passage']).ids) for r1,r2 in zip(rows[::2],rows[1::2])])
                out.update(pair=float(hits.mean()),both=int(hits.sum()),accuracy=float(ok.mean()),zh=int(hits[::2].sum()),en=int(hits[1::2].sum()),changed=float((~equal(pred[::2],pred[1::2])).mean()),bpe=int((hits&same).sum()),bpe_n=int(same.sum()))
                if a in groups:
                    midok=equal(middle,mids)
                    out.update(correct_both_steps=float((midok&ok).mean()),joint_pair=int(bypair(midok&ok).sum()),end_when_mid_ok=int((midok&ok).sum()),mid_ok=int(midok.sum()))
                    data=dict(answer=pred,first=middle,confidence=conf,gate=g.tolist())
                else:data=dict(answer=pred)
                if key!='direct':
                    for layer in ['first','second']:
                        idx=np.array([r['layer']==layer for r in rows[::2]])
                        out[layer]=int(hits[idx].sum())
                flags[a][seed][key]=hits
                stats[a][seed][key]=out
                answers[key]=data
            full[tag]=answers
            combined=np.logical_and.reduce([flags[a][seed][p] for p in aligned])
            world[tag]=dict(all6=int(combined.sum()),zh=int(combined[::2].sum()),en=int(combined[1::2].sum()),
                active_passive=int((flags[a][seed]['active']&flags[a][seed]['passive']).sum()),
                stable=int(sum(u==v==w for u,v,w in zip(*[answers[p]['answer'] for p in aligned]))))
            common=np.asarray([Counter(tok.encode(l['passage']).ids)==Counter(tok.encode(r['passage']).ids) for l,r in zip(raw['active'][::2],raw['active'][1::2])])
            world[tag].update(common_bpe=int((combined&common).sum()),common_n=int(common.sum()))
            if a in groups:
                v=[equal(answers[p]['first'],[r['mid'] for r in raw[p]]) for p in aligned]
                world[tag].update(mid6=int(bypair(np.logical_and.reduce(v)).sum()),steps6=int((combined&bypair(np.logical_and.reduce(v))).sum()))
            flags[a][seed]['all6']=combined
            flags[a][seed]['ap']=flags[a][seed]['active']&flags[a][seed]['passive']
            table.append([tag]+[stats[a][seed][p]['both'] for p in panels]+[world[tag]['active_passive'],world[tag]['all6']])
        for key in panels+['all6','ap']:
            pairs[a][key]=np.asarray([v[key] for v in flags[a].values()],float)
    avg={a:{p:float(v.mean()) for p,v in q.items()} for a,q in pairs.items()}
    diff={p:{a:interval(pairs['join'][p]-pairs[a][p]) for a in ['soft','marginal','cut']} for p in panels+['all6','ap']}
    absolute=[float(pairs['join']['all6'][:,i::2].mean()) for i in range(2)]
    passed=all(all(x>0 for x in diff['all6'][a]['seeds']) and diff['all6'][a]['mean']>=.05 and diff['all6'][a]['ci'][0]>0 for a in ('soft','marginal')) and min(absolute)>=.5
    write(R/'predictions.json',full)
    write(R/'summary.json',dict(averages=avg,by_seed=stats,aligned=world,deltas=diff,primary_language=absolute,promoted=passed))
    cols=['模型','单跳','主动','被动','混排','强调主语','强调宾语','换动词','变名字长度','嵌套','干扰','主被均对','六问全对']
    row=lambda a:'| '+' | '.join(map(str,a))+' |'
    md=['# 各模型答对的题对数','','各列分母均为 128。主被均对要求同一世界两种写法中的四个答案全部正确。六问全对再加主语强调。cut 在推理时用边缘量替换配对，复用 join 权重。order 规则额外知道姓名边界与动词表，一律按先后顺序分配事件角色。mix 和 short 为开放生成。','',row(cols),row(['---']*len(cols))]+[row(a) for a in table]
    for name,d in avg.items():print(name,[round(100*d[p],1) for p in panels+['ap','all6']])
    md+=['','## 分语言与中间状态','','每格为题对数，语言各 64 对。中间人命中率只看第一步最大概率文本。单跳题的中间目标就是最终答案。最后四列按单题计算。','',row(['条件','面板','中文','英文','BPE 相同','中间人单题','首尾均对的题对','改答率','NLL','Brier','ECE','单题']),row(['---']*12)]
    for a in groups:
        for s in seeds:
            for p,v in stats[a][s].items():
                md.append(row([f'{a}-{s}',p,v['zh'],v['en'],f"{v['bpe']}/{v['bpe_n']}",f"{v['mid_accuracy']:.1%}",v['joint_pair'],f"{v['changed']:.1%}",*[f'{v[k]:.3f}' for k in ['nll','brier','ece','accuracy']]]))
    (R/'by-seed.md').write_text('\n'.join(md)+'\n',encoding='utf8')
if __name__=='__main__':main()
