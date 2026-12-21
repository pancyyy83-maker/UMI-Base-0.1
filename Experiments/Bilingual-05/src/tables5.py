"""Derive tables and decompositions from saved predictions. Never fit to test answers."""
import json, hashlib
from pathlib import Path
from statistics import mean
P=Path(__file__).resolve().parents[1]
R=P/'Reports'
def read(f):return json.loads(f.read_bytes())
def save(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def put(path,arr):(R/path).write_text('\n'.join(arr)+'\n',encoding='utf8')
def row(*vals):return '| '+' | '.join(str(v).replace('|','&#124;').replace('\n','<br>') for v in vals)+' |'
def head(*cells):return [row(*cells),'|'+'---|'*len(cells)]
def pct(x):return f'{x*100:.2f}%'
def pp(x):return f'{x*100:+.2f}'
def dec(x):return f'{x:.4f}'
cfg=read(P/'configs'/'plan.json')
seeds=cfg['seeds']
panels=cfg['panels']
labels=['主动','被动','混排','主语强调','宾语强调','动词互换','嵌套问句','单跳','加状语','四答','六答','十答']
keys=panels+['four','six','ten']
cn=dict(zip(keys,labels))
folders={'主试验':P,'仅改推理':P/'Decode','联合训练':P/'Joint'}
reports={k:read((R if d==P else d)/'summary.json') for k,d in folders.items()}
def runs(a):return [f'{a}-{s}' for s in seeds]
def scores():
    out=['# 各组终答与中间状态','',
         '每一列以 192 个情境为单位，各有两个反事实版本，要求两题都对。三个种子在同一批情境上取平均。四答要求主动和被动均通过，六答还要求主语强调通过，十答再加宾语强调和混排。六答为预先指定的主要指标。后两轮沿用测试题，均为探索性结果。','']
    for label,d in reports.items():
        out+=['## '+label,'',*head('训练组',*labels)]
        for a,v in d['avg'].items():out.append(row(a,*[pct(v[k]) for k in keys]))
        out+=['','### 每个种子答对的情境数','','各列分母均为 192，中文和英文列各为 96。双步还要求六个回答的首步中间人全部正确。BPE 列只计三个版本的反事实输入分词多重集都相同的子集。','',*head('训练与种子','主动','被动','混排','主语强调','宾语强调','动词互换','嵌套','单跳','状语','四答','六答','中文六答','英文六答','十答','双步','BPE 六答')]
        for key,v in d['individual'].items():
            u=d['aligned'][key]
            out.append(row(key,*[v[k]['both'] for k in panels],u['four'][0],*u['six'],u['ten'][0],u['six_both_steps'],str(u['bpe_six'])+'/'+str(u['bpe_n'])))
        out+=['','### 两项配对约束合用相对其他组的差值','','单位为百分点。在同一情境上先取三种子的差值平均，再按 192 个情境配对重采样 5,000 次。区间不反映重新抽取模型种子的变异。多指标未校正。','',*head('指标','对照','均差','95% 区间下限','上限',*seeds)]
        for k in ['four','six','ten','mixed','nested']:
            for a,u in d['comparisons'][k].items():out.append(row(cn[k],a,pp(u['mean']),*map(pp,u['ci']),*map(pp,u['seeds'])))
        out+=['','### 单题、校准与角色','','每组为三个种子的均值。单题以 384 为分母，成对以 192 为分母。Brier 是全文候选片段上的多类平方和，ECE 按最大概率分为十个等宽区间。NLL 取自然对数，底限概率为 10⁻³⁰。首步指第一步最高分文字正确。两步权重是门控均值。角色按单个端点计，双端按一个短句的两个端点及其方向都对计，六句要求所有端点都对，均不计谓词。异文指两槽各自最高分的文字不同。','',*head('训练','题型','单题','成对','中文成对','英文成对','NLL','Brier','ECE','首步','两步权重','角色','双端','六句','异文')]
        for a in d['avg']:
            for k in panels:
                def m(metric):return mean(d['individual'][r][k][metric] for r in runs(a))
                out.append(row(a,cn[k],pct(m('accuracy')),pct(m('pair')),pct(m('zh')/96),pct(m('en')/96),*[dec(m(q)) for q in ('nll','brier','ece')],pct(m('mid')),pct(m('gate')),*([pct(m(q)) for q in ('role','edge','graph','distinct')] if a!='flat' else ['—']*4)))
        out+=['','### 同义与反向检查','','H² 为相同短句与主动形式相比的槽位平方 Hellinger 距离。稳定率指两槽的首选文字均不变。交换率要求反事实中发生换向的短句在两个不同首选片段之间互换，正确交换率另要求符合真实方向。','',*head('训练','被动 H²','被动稳定率','主语强调 H²','主语强调稳定率','宾语强调 H²','宾语强调稳定率','混排交换率','混排正确交换率')]
        for a in d['role']:
            def ag(k):return mean(d['aligned'][r][k] for r in runs(a))
            out.append(row(a,*[v for k in ('passive','cleft','object') for v in (dec(ag(k+'_H2')),pct(ag(k+'_unchanged')))],*[pct(mean(d['individual'][r]['mixed'][q] for r in runs(a))) for q in ('swap_sensitivity','swap_correct')]))
        out+=['']
    put('scores.md',out)
def breakdown():
    data={};reference={}
    out=['# 两个角色具体错在哪里','','每个种子只按验证集确定一次全局方向，所有语言、句式统一使用。下表使用两个边缘分布各自的最高分片段。正向为施事和受事都正确，反向为两者恰好颠倒，同文为两个猜测相同，其余包括截断、混入虚词和选错人。每项每个语言统计 1,152 个短句。','']
    gold={k:read(R/(k+'-events.json')) for k in panels}
    langs={k:[json.loads(t)['language'] for t in (P/'Data'/(k+'.jsonl')).read_text(encoding='utf8').splitlines()] for k in panels}
    for label,folder in folders.items():
        data[label]={}
        out+=['## '+label,'',*head('组与种子','句式','中文正向','中文反向','中文同文','中文其余','英文正向','英文反向','英文同文','英文其余')]
        for a in reports[label]['role']:
            for name in runs(a):
                raw=read(folder/'Logs'/name/'answers.json')
                data[label][name]={}
                for k in panels:
                    stats={l:[0]*4 for l in ('zh','en')}
                    for l,ref,pred in zip(langs[k],gold[k],raw[k]['slots'],strict=True):
                        for (s,verb,t),(x,y) in zip(ref,pred,strict=True):
                            assert s!=t
                            typ=0 if (x,y)==(s,t) else 1 if (x,y)==(t,s) else 2 if x==y else 3
                            stats[l][typ]+=1
                    data[label][name][k]=stats
                    assert all(sum(v)==1152 for v in stats.values())
                    u=reports[label]['individual'][name][k]
                    assert abs(sum(v[0] for v in stats.values())/2304-u['edge'])<1.e-6
                    assert abs(sum(v[2] for v in stats.values())/2304+u['distinct']-1)<1.e-6
                    if k in ('active','passive','mixed','cleft','object'):
                        out.append(row(name,cn[k],*[pct(x/1152) for v in stats.values() for x in v]))
        out+=['']
    save(R/'directions.json',{'categories':['correct','reversed','identical','other'],'counts':data})
    put('directions.md',out)
def interventions():
    j=reports['联合训练'];o=read(R/'oracle.json')['by_run'];d=read(R/'depth.json')['runs'];m=read(R/'intervention.json')['runs']
    out=['# 保持权重不变的诊断','','这些试验在主试验失败后进行，没有新增训练。全部列出，均不参与晋级。','',
         '## 用边缘分布的乘积替换联合分布','','对已训练的联合模型保持两个槽位的概率分布不变，只在两步传递时用两者的外积。此时允许重叠重新出现。该操作改变训练时的推理条件，不等同于训练新的消融组。各项均为答对情境数，分母 192。','',
         *head('组与种子','联合四答','外积四答','联合六答','外积六答','联合十答','外积十答')]
    for name,u in m.items():
        out.append(row(name,*[x for k in ('four','six','ten') for x in (j['aligned'][name][k][0],u[k])]))
    out+=['','## 问法与步数','','同一短文、同一答案，分别提两句式问题和嵌套问题。在测试时给出步数相当于额外监督。强制一步和两步均保持首步分布和角色状态不变。分母 192。','',*head('组与种子','原问','嵌套','原问两步权重','嵌套两步权重','嵌套强制一步','嵌套强制两步','原问强制两步','单跳强制一步')]
    for name,u in d.items():
        q=j['individual'][name]
        out.append(row(name,q['mixed']['both'],q['nested']['both'],pct(q['mixed']['gate']),pct(q['nested']['gate']),*[u[k]['both'] for k in ['nested-1','nested-2','mixed-2','direct-1']]))
    out+=['','## 使用真实角色的干预','','强制每个句子只允许正确的两个参与者，保留训练时的问句打分、方向选择和步数判断。每组只使用验证集确定的一种方向。模型可能按语态或语言使用不同的顺序，强行替换有时会破坏其内部约定。该诊断使用额外信息，不能作为可部署成绩，也不保证是数学上界。若同时提供完整事实和正确查询程序，数据生成器保证所有答案唯一。表格内是原预测与替换后预测的成对正确数，分母 192。','',*head('组与种子','主动','被动','主语强调','单跳')]
    for name,u in o.items():
        exp,run=name.split('-',1)
        src=reports['主试验' if exp=='primary' else '联合训练']['individual'][run]
        out.append(row(name,*[str(src[k]['both'])+' → '+str(u[k]['both']) for k in ('active','passive','cleft','direct')]))
    put('diagnostics.md',out)
def answers():
    d=read(R/'manual.json');raw=d['outputs'];checks=d['cases']
    out=['# 20 道手写题的原始回答','','前 16 题沿用此前的诊断题，末 4 题本轮增加。这些题只做行为检查。mix 为本轮冻结底座，short 为原聊天程序的权重，二者都用贪心解码，最多 24 个新词元。表内保留实际回答，按原打分程序规范化后比较，生成中的标点和额外文字可能影响匹配。提取器只从原文选片段，要求与答案逐字相同。','',
         '## 各组答对题数','','分母均为 20。完整的首步答案、门控、角色和每个种子的输出见 [原始记录](manual.json)。','',*head('训练',*seeds)]
    for m in ('primary','Decode','Joint'):
        for a in (cfg['arms'] if m=='primary' else cfg['arms'][1:]):
            out.append(row(m+' '+a,*[sum(z['answer']==y[2] for z,y in zip(raw[m+'-'+key],checks,strict=True)) for key in runs(a)]))
    for key in ['mix','short']:out+=['',key+' 自由生成精确匹配 '+str(sum(t['exact'] for t in d[key]))+'/20。']
    for i,(story,q,y) in enumerate(checks):
        out+=['',f'## {i+1:02d}　{q}','',story,'','标准答案为 **'+y+'**。','',*head('模型','原始输出')]
        for a in ['mix','short']:out.append(row(a,d[a][i]['text'] or '〈空〉'))
        out+=['',*head('提取器','首步或第一轮片段','最终答案','最大概率')]
        for m in ['primary','Decode','Joint']:
            for a in (cfg['arms'] if m=='primary' else cfg['arms'][1:]):
                vals=[raw[m+'-'+name][i] for name in runs(a)]
                out.append(row(m+' '+a,*[' ／ '.join(dec(v[u]) if u=='score' else v[u] for v in vals) for u in ('first','answer','score')]))
        out+=['','每格按 17、41、73 号种子排列。']
    put('manual.md',out)
def resources():
    r=read(R/'replayed.json');m=read(R/'intervention.json');lat=m['latency']
    out=['# 训练、恢复和推理实测','',
         f"{r['gpu']}，Python {r['python']}，PyTorch {r['torch']}。每次训练 1,152 步，36,864 个终答目标。总计 {r['answers']:,} 次终答监督，{r['inputs']:,} 个等效 BPE 输入，训练段 {r['seconds']:.2f} 秒。吞吐按记录内的完整训练时段计算。只更新读出模块，特征从缓存读取，不能换算成预训练速度。",'',
         f"每次耗时包含中途验证，不含初次缓存、最终推理、重放和中断后未保存的工作。训练阶段 PyTorch 峰值分配量为 {r['peak']} MiB，整卡显存、整段功耗和中断时长没有连续采集。断点合计 {r['bytes']/1048576:.2f} MiB，另需原语言模型。首次冻结特征计算及写入和散列耗时 {read(R/'features.json')['seconds']:.2f} 秒，包含 {read(R/'features.json')['bank']:,} 个唯一片段和问题。",'',
         f"重载 {r['count']} 份权重、优化器和随机状态记录，复算 {r['reloaded']:,} 个样本。所有首选答案一致，张量最大绝对差 {r['max_error']:.3g}。仅改解码复算 {r['decode_n']:,} 条，真实角色干预 {r['oracle_n']:,} 条。另有深度与边缘分布干预。",'',
         f"启动器默认组合在权重加载完毕后，先预热 3 次，再逐题运行 20 道手写题。包括文本处理、冻结特征和三个种子的串行推理，单题耗时中位数 {lat['median_ms'][2]:.2f} 毫秒，P90 为 {lat['p90_ms'][2]:.2f} 毫秒。不含进程启动、加载和终端打印。",'',
         '下表为各组实测。NLL 指答案片段负对数似然，训练列平均最后一个记录区间。详细曲线与校验值见对应 Logs 子目录下的 curve.json、done.json 和 run.json。','',
         *head('来源','组与种子','参数','训练秒','题/秒','峰值 MiB','初始验证 NLL','训练 NLL','末次验证 NLL','恢复步数')]
    for v in r['runs']:
        key=v['arm']+'-'+str(v['seed'])
        folder=(P if v['mode']=='primary' else P/'Joint')/'Logs'/key
        sessions=[json.loads(t)['from_step'] for t in (folder/'session.jsonl').read_text(encoding='utf8').splitlines()]
        assert read(folder/'done.json')['order']==v['order']
        out.append(row(v['mode'],key,v['params'],f"{v['seconds']:.2f}",round(v['training_answers']/v['seconds']),v['peak'],dec(v['start']),dec(v['nll']),dec(v['end']),'/'.join(map(str,sessions))))
    put('resources.md',out)
if __name__=='__main__':
    for fn in [scores,breakdown,interventions,answers,resources]:
        fn()
        print(fn.__name__,'ok')
