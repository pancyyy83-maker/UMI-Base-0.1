import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from mentions import c
import re
panels=c['panels']
diets=c['diets']
seeds=c['seeds']
groups=['legacy-gpt','legacy-position','legacy-umi','fixed','prefix','direction-gpt']+[d+'-'+v for d in diets for v in c['arms']]+['cut-'+d for d in diets]
def runs(g): return [g] if g in ['fixed','prefix'] else [g+'-'+str(s) for s in seeds]
def md(name,s): (REP/name).write_text('\n'.join(s)+'\n',encoding='utf8')
def table(h): return ['| '+' | '.join(h)+' |','|'+'---|'*len(h)]
def line(a): return '| '+' | '.join(str(v) for v in a)+' |'
def pct(v): return f'{v*100:.1f}%'
def main():
    labels={}
    for p in panels:
        rows=list(lines(DATA/(p+'.jsonl')))
        assert all(row['lang']==('zh' if j//2%2==0 else 'en') for j,row in enumerate(rows))
        labels[p]=np.array([r['label'] for r in rows])
    rr={}; complete={}; means={}; pred={}
    detailed=['# 每个种子与每种语言','',
        '每项 160 对，中文和英文各 80 对。两题全对才计一对。改答率只看答案有无变化。NLL、四分类 Brier 与十档 ECE 均按单题计算。固定规则的分数倍率为 6，与训练模型的概率未经统一校准。','']
    for g in groups:
        detailed+=['## '+g,'',*table(['条件','题型','单题 /320','成对 /160','中 /80','英 /80','改答率','NLL','Brier','ECE'])]
        complete[g]={}
        pred[g]={}
        means[g]={}
        for name in runs(g):
            d=read(LOG/name/'done.json')
            rr[name]={}
            for p in panels:
                t=read(LOG/name/(p+'.json'))
                a=np.asarray(t['pred'])
                assert np.array_equal(t['y'],labels[p])
                ok=(a==labels[p]).reshape(-1,2).all(1)
                info=d['metrics'][p]
                assert int(ok.sum())==info['both']
                row=rr[name][p]=dict(**info,zh=int(ok[::2].sum()),en=int(ok[1::2].sum()),changed=float((a[::2]!=a[1::2]).mean()))
                pred[g].setdefault(p,[]).append(a)
                complete[g].setdefault(p,[]).append(ok.astype(float))
                detailed.append(line([name.split('-')[-1],p,row['correct'],row['both'],row['zh'],row['en'],pct(row['changed']),*[f"{row[k]:.4f}" for k in ('nll','brier','ece')]]))
        detailed+=['']
        for p in panels:
            complete[g][p]=np.array(complete[g][p])
            pred[g][p]=np.array(pred[g][p])
            means[g][p]={k:float(np.mean([rr[name][p][k] for name in runs(g)])) for k in rr[runs(g)[0]][p]}
        print(g,*[round(100*means[g][p]['pair'],1) for p in panels])
    md('by-seed.md',detailed)
    rng=np.random.default_rng(25461)
    ids=rng.integers(0,c['per_panel'],(5000,c['per_panel']))
    def difference(tr,ref,p):
        pairdiff=complete[tr][p]-complete[ref][p]
        by_seed=pairdiff.mean(1)
        by_pair=pairdiff.mean(0)
        lo,hi=np.quantile(by_pair[ids].mean(1),[.025,.975])
        return dict(mean=float(by_seed.mean()),seeds=by_seed.tolist(),low=float(lo),high=float(hi),passed=bool(lo>0 and np.all(by_seed>0) and round(float(by_seed.mean()),12)>=.05))
    stats={}
    conf=['# 按题对配对的增益','',
    'join 减对照，以百分点计。三个种子先对同题求均值，再在面板内有放回抽 160 对，共 5000 次，固定随机种子 25461，列出 2.5% 和 97.5% 分位。区间仅描述固定模型和本分布，未修正多重比较，不估计未来初始化、动词或模板的变动。是否通过按预先写定的三个对照共同判断。prefix 和 cut 为额外诊断，不替换主对照。','',
    *table(['训练','题型','对照','17','41','73','平均','区间','单项达标'])]
    for d,ps in zip(diets,[['first','second'],['role','plain','passive','verb']]):
        stats[d]={}
        for p in panels:
            stats[d][p]=r={'primary':p in ps}
            for other in [d+'-local',d+'-marginal','fixed','prefix','cut-'+d]:
                u=r[other]=difference(d+'-join',other,p)
                if p in ps:
                    conf.append(line([d,p,other,*[f'{v*100:+.1f}' for v in u['seeds']],f"{u['mean']*100:+.1f}",f"{u['low']*100:+.1f} 至 {u['high']*100:+.1f}",'是' if u['passed'] else '否']))
            r['pass']=bool(r['primary'] and all(r[other]['passed'] for other in (d+'-local',d+'-marginal','fixed')))
    md('paired.md',conf)
    world={}
    for g in groups:
        a=pred[g]
        world[g]=dict(
            aligned_all=float(np.mean(complete[g]['role']*complete[g]['plain']*complete[g]['passive'])),
            plain_unchanged=float((a['role']==a['plain']).mean()),
            passive_unchanged=float((a['role']==a['passive']).mean()),
            passive_other=float((a['passive']==labels['passive'].reshape(-1,2)[:,::-1].reshape(-1)).mean()),
            prefix_agreement={p:float((a[p]==pred['prefix'][p]).mean()) for p in panels})
    train=[]
    for f in sorted(LOG.glob('*/run.json')):
        done=read(f.parent/'done.json')
        k=f.parent.name
        curve=read(f.parent/'curve.json')
        train.append(dict(name=k,params=done['params'],labels=done['labels'],input=done['inputs'],time=done['seconds'],padded=done['padded'],
            peak=done.get('peak_mib',done.get('allocated')),last_train=curve[-1].get('loss',curve[-1].get('training')),
            last_val=curve[-1].get('val',curve[-1].get('validation'))['pair']))
    assert len(train)==30
    resource=['# 全部训练段','','读数为训练进程在该段的 PyTorch 峰值分配量，包括同进程驻留张量。耗时为训练环及其定期验证与存盘，不含其余准备和最终测试。吞吐用实际输入数除以该时间。最后训练损失为最后 128 步均值。验证集沿用 02，属于旧格式。','',*table(['试验','参数','非填充输入','标签','秒','输入词元/秒','MiB','训练损失','验证成对'])]
    for r in train: resource.append(line([r['name'],r['params'],r['input'],r['labels'],round(r['time'],2),round(r['input']/r['time']),r['peak'],round(r['last_train'],5),pct(r['last_val'])]))
    md('resources.md',resource)
    write(REP/'summary.json',dict(means=means,by_run=rr,comparisons=stats,world=world,train=train,extra_direction={p:difference('direction-join','original-join',p) for p in panels}))
    print('training',sum(r['time'] for r in train),'s',max((r['peak'] or 0) for r in train),'MiB')
    make_cases()
def make_cases():
    examples=['# 同一故事在不同措辞下的实际答案','','展示文件中第一对中文和第一对英文，按文件顺序取样。展示时省略名单和方括号，plain 条件的正文原本就没有括号。每格两个名字按题对顺序排列。','']
    for p in ['role','plain','passive','verb','direct','first','second']:
        rows=list(lines(DATA/(p+'.jsonl')))
        examples+=['## '+p,'']
        for j in (0,2):
            for row in rows[j:j+2]:
                examples+=['> '+row['text'].split('\n')[1].replace('[','').replace(']','').removesuffix(' ='),'']
            names=re.findall(r'\[([^\]]+)\]',rows[j]['text'].split('\n')[0])
            pair=lambda a:' / '.join(names[v] for v in a)
            examples.extend(table(['条件','答案']))
            examples.append(line(['正确答案',pair(r['label'] for r in rows[j:j+2])]))
            for key in ['fixed','prefix','original-join','direction-join']:
                for tag in runs(key):
                    examples.append(line([tag,pair(read(LOG/tag/(p+'.json'))['pred'][j:j+2])]))
            examples+=['']
    md('cases.md',examples)
if __name__=='__main__': main()
