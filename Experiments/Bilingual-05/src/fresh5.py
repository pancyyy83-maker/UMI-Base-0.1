import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base5 import *
"""Locked follow-up. Compare all 27 saved readers on new text without retraining."""
import dataset as gen
from worlds import case,Counter
from check_data import events,recover
from restore5 import restore,paths
from train5 import predict
from encode5 import online
from metrics5 import compare
from tables5 import row,head,pct,pp
FRESH=P/'Fresh'
tests=['active','passive','cleft','front','mixed','nested']
seed=529071
n=256
def pool(rng):
    old=set()
    for base in (D,FOUR/'Data'):
        for part in read(base/'names.json').values():
            for nn in part.values():old.update(nn)
    for d in ('Length','Transfer'):
        q=read(FOUR/d/'Reports/sample.json')
        old.update(n for a in q['names'].values() for n in a)
        old.update(q.get('mapping',{}).values())
    old.update(n for l in ['zh','en'] for k in ['known','novel'] for n in gen.groups[l][k])
    manual=json.dumps(read(C/'manual.json'),ensure_ascii=False)
    names={}
    for language in ['zh','en']:
        xs=[]
        for j in range(128):
            for trial in range(10000):
                if language=='zh':
                    t=rng.choice('魏黄方郭邓萧贺夏梁冯何蒋徐彭萧蔡戴胡马江叶')+''.join(rng.sample('晴静明子月辰乐林阳露斐清轩云雨瑶逸涛倩芊珊之航晨婉启哲欣志川欢星枫晓可宁泉扬夏伊莹羽海秋希青然远言安妍秋南',1+j//64))
                else:t=gen.namepool(rng,'en',1,set(),j<64)[0]
                if t in old or t in manual or any(t in x or x in t for x in xs):continue
                xs.append(t)
                break
            else:raise RuntimeError('name pool')
        assert len(set(xs))==128 and not old.intersection(xs)
        names[language]=xs
    return names
def generate():
    rng=random.Random(seed)
    names=pool(rng)
    data={k:[] for k in tests};seen=set()
    for i in range(n):
        l=('zh','en')[i%2]
        sample=rng.sample(names[l],7)
        group=tuple(sorted(sample));assert group not in seen
        seen.add(group)
        w=gen.instance(i,sample,l,rng,True)
        for variant in (0,1):
            raw=case(w,i,'active',variant,0)
            gold=events(raw['passage'],names[l],l)
            for k in tests:
                if k=='front':
                    if l=='zh':text=''.join(b+'是'+a+v+'的。' for a,v,b in gold)
                    else:text=' '.join(f'It was {b} that {a} {v}.' for a,v,b in gold)
                    # Independently invert the new surface form, then reuse the question checker.
                    sentences=[]
                    for s in split_story(text):
                        xs=sorted([x for x in names[l] if x in s],key=s.index)
                        assert len(xs)==2
                        b,a=xs
                        if l=='zh':
                            assert s.startswith(b+'是'+a) and s.endswith('的')
                            v=s[len(b+a)+1:-1]
                            sentences.append(a+v+'了'+b+'。')
                        else:
                            assert s.startswith(f'It was {b} that {a} ')
                            sentences.append(f'{a} {s.split()[-1]} {b}.')
                    reconstructed=('' if l=='zh' else ' ').join(sentences)
                    assert reconstructed==raw['passage']
                    r=dict(raw,passage=text)
                else:
                    r=case(w,i,k,variant,0)
                    assert events(r['passage'],names[l],l)==gold
                    assert recover(r['passage'],r['question'],l,names[l])[0]==(r['mid'],r['answer'])
                assert (r['answer'],r['mid'])==(raw['answer'],raw['mid'])
                assert str(r['u'])+str(r['v']) in ('02','13','20','31')
                data[k].append(r)
    for k,items in data.items():
        assert len(set((r['passage'],r['question'])for r in items))==2*n
        for a,b in zip(items[::2],items[1::2]):
            assert a['question']==b['question'] and a['answer']!=b['answer']
            assert Counter(a['passage'])==Counter(b['passage']) and gen.bag(a['passage'])==gen.bag(b['passage'])
    return names,data
def main():
    start=time.perf_counter()
    FRESH.mkdir(exist_ok=True)
    assert not (FRESH/'results.json').exists(),'Use fresh directory for new experiments'
    names,data=generate()
    ck={}
    for mode in ['primary','Joint']:
        for arm in cfg['arms'][int(mode=='Joint'):]:
            for s in cfg['seeds']:
                name=f'{arm}-{s}'
                c,l=paths(mode,name)
                ck[mode+'-'+name]=sha(c)
                assert ck[mode+'-'+name]==read(l/'done.json')['checkpoint']
    assert len(ck)==27
    write(FRESH/'cases.json',dict(pool=names,tests=data))
    lock=dict(seed=seed,n=n,models=ck,source=sha(source),code=sha(Path(__file__)),protocol=sha(C/'fresh.md'),inputs=sha(FRESH/'cases.json'))
    if (FRESH/'lock.json').exists():assert read(FRESH/'lock.json')==lock
    else:write(FRESH/'lock.json',lock)
    lm=backbone().cuda()
    bank,ft,vocab=online([(r['passage'],r['question']) for k in tests for r in data[k]],lm)
    del lm
    pack=ft+[torch.zeros(len(vocab),device='cuda')]
    y=np.array([[r['answer'] for r in data[k]] for k in tests])
    out=['# 冻结后复核','','所有断点在查看本批结果前固定。256 个同源新情境各使用 6 种题型和两个相反版本，共 3,072 条输入。每列要求一对反事实都正确，四答要求主动与被动两列同时正确，六答加主语强调，新六答改为加宾语前置。语言列各以 128 为分母。','']
    summary={}
    for mode in ['primary','Joint']:
        out+=['## '+('主试验' if mode=='primary' else '联合训练'),'',
              *head('组与种子','主动','被动','主语强调','宾语前置','混排','嵌套','四答','六答','新六答','中文六答','英文六答')]
        matrices={};scores={}
        for arm in cfg['arms'][int(mode=='Joint'):]:
            group=[]
            for s in cfg['seeds']:
                name=f'{arm}-{s}'
                reader=restore(mode,arm,s)
                p=predict(reader,bank,pack)[0]
                assert torch.isfinite(p).all() and torch.allclose(p.sum(-1),torch.ones(len(p)),atol=1.e-5)
                a=np.array([v[i] for v,i in zip(vocab,p.argmax(1).tolist())]).reshape(len(tests),-1)
                write(FRESH/(mode+'-'+name+'.json'),dict(outputs=dict(zip(tests,a.tolist())),confidence=p.amax(1).view(len(tests),-1).tolist()))
                flags=(a==y).reshape(len(tests),n,2).all(-1)
                four=flags[0]&flags[1]
                six=four&flags[2]
                extra=four&flags[3]
                m=np.vstack([flags,four,six,extra])
                group.append(m)
                counts=m.sum(1).tolist()+[int(six[::2].sum()),int(six[1::2].sum())]
                scores[name]=dict(zip(tests+['four','six','new_six','zh','en'],counts))
                out.append(row(name,*counts))
            matrices[arm]=np.array(group,float)
            print(mode,arm,(matrices[arm].mean((0,2))*100).round(2).tolist())
        diffs={};means={}
        out+=['',*head('平均','主动','被动','主语强调','宾语前置','混排','嵌套','四答','六答','新六答','中文六答','英文六答')]
        for arm,arr in matrices.items():
            values=arr.mean((0,2)).tolist()+[float(arr[:,-2,i::2].mean()) for i in range(2)]
            means[arm]=dict(zip(tests+['four','six','new_six','zh','en'],values))
            out.append(row(arm,*map(pct,values)))
        out+=['','双约束相对普通增强的差值以百分点表示。按情境重采样，固定三个种子。','',*head('条件','均差','95% 下限','上限','17','41','73')]
        for j,k in enumerate(['four','six','new_six'],-3):
            diff=compare(matrices['paired'][:,j]-matrices['augment'][:,j]);diffs[k]=diff
            out.append(row(k,pp(diff['mean']),*map(pp,diff['ci']),*map(pp,diff['seeds'])))
        v=diffs['six']
        passed=min(means['paired']['zh'],means['paired']['en'])>=.5 and min(v['seeds'])>0 and v['mean']>=.05 and v['ci'][0]>0
        out+=['','按原六答门槛评估，本批'+('达标。' if passed else '未达标。'),'']
        summary[mode]=dict(runs=scores,means=means,diffs=diffs,passed=bool(passed))
    (FRESH/'scores.md').write_text('\n'.join(out)+'\n',encoding='utf8')
    write(FRESH/'results.json',dict(reports=summary,seconds=time.perf_counter()-start,lock=sha(FRESH/'lock.json')))
if __name__=='__main__':main()
