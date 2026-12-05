"""Rebuild the complete structural cells, fixed generation examples and failure exhibits."""
import csv
import gzip
import json
import statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
EVAL=ROOT/'Experiments/evaluation'; REPORT=ROOT/'Reports'
MODELS={'gpt':'GPT','candidate':'UMI 候选','ablation':'位置消融'}
QUADS={'familiar_name_familiar_syntax':'熟名＋熟句法','familiar_name_new_syntax':'熟名＋新句法',
       'new_name_familiar_syntax':'新名＋熟句法','new_name_new_syntax':'新名＋新句法'}
FAMILIES={'swap':'主客体交换','negation':'否定','active_passive':'主被动变换','object_focus':'宾语强调',
          'relative_clause':'关系从句','nested_clause':'嵌套从句','multi_event':'多事件绑定',
          'same_bag':'同词袋异关系','word_shift':'词义变化','underdetermined':'不可判定'}
METRICS={'entity_f1':('entities','micro_f1'),'role_accuracy':('roles_all','accuracy'),
         'complete':('structure','accuracy'),'pair_both':('pair_both','accuracy'),
         'answer_acc':('answer','accuracy'),'answer_nll':('answer','nll'),
         'brier':('answer','brier'),'ece10':('answer','ece'),'valid_mass':('answer','mean_valid_mass')}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def emit(name, lines):
    (REPORT/name).write_text('\n'.join(lines)+'\n',encoding='utf-8')


def case_metrics(s):
    return {name:s[a][b] for name,(a,b) in METRICS.items()}


def means(rows):
    return {m:statistics.mean(r[m] for r in rows) for m in METRICS}


def structural():
    overall={}; by_cell={}; records=[]
    for f in ('full','half'):
        for m in MODELS:
            for seed in (17,41,73):
                tag=f'{m}-{f}-s{seed}'; run=read(EVAL/tag/'summary.json')
                for q in QUADS:
                    overall.setdefault((f,m,q),[]).append(case_metrics(run['by_quadrant'][q]))
                    for p in FAMILIES:
                        entry=run['by_quadrant_phenomenon'][q][p]; vals=case_metrics(entry)
                        by_cell.setdefault((f,m,q,p),[]).append(vals)
                        records.append(dict(run=tag,fraction=f,model=m,seed=seed,quadrant=q,phenomenon=p,
                              worlds=entry['worlds'],roles=entry['roles_all']['total'],pairs=entry['pair_both']['total'],
                              correct_structures=entry['structure']['correct'],correct_pairs=entry['pair_both']['correct'],**vals))
    with (REPORT/'structure-cells.csv').open('w',encoding='utf-8-sig',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    lines=['# 四象限结构与泛化评测','',
           '80 组基础反事实各衍生两个世界，每个世界交叉呈现四种姓名和句法条件。每象限 160 篇、80 对。每篇单独询问 8 个事件字段与 1 个终值答案。表内为三个配对训练种子分别计分后的算术均值；同一案例的四种表述、同一题的三个训练种子各有相关性。', '',
           '实体集合取模型预测的两个施事和两个受事的并集，计算微平均 F1。角色正确率按真实存在事件的施事、受事分别记分。完整结构要求两事件的四个字段全部正确，缺失事件也须正确输出空值。目标关系词表覆盖 help、call、follow，叙事背景动词由任务约定排除。答案另取独立问题的三类条件分布。反事实双对须两篇答案均正确。', '',
           'NLL 以 nat/答案计，Brier 是三类平方误差之和，ECE 用十个等宽置信区间。类别概率来自答案选项 token 概率的归一化，原始选项总质量、混淆矩阵、各箱准确率和样本数另存。每题都参与评分。', '']
    for f,title in [('full','全量材料'),('half','半量材料')]:
        lines.extend([f'## {title}','', '| 姓名与句法 | 模型 | 实体 F1 | 角色正确 | 完整结构 | 反事实双对 | 答案正确 | NLL | Brier | ECE | 选项质量 |',
                      '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for q,ql in QUADS.items():
            for m,ml in MODELS.items():
                a=means(overall[f,m,q]); values=[f"{a['entity_f1']:.3f}"]
                values.extend(f'{a[key]:.2%}' for key in ('role_accuracy','complete','pair_both','answer_acc'))
                values.extend(f'{a[key]:.3f}' for key in ('answer_nll','brier','ece10','valid_mass'))
                lines.append('| '+' | '.join([ql,ml,*values])+' |')
        lines.append('')
    lines.extend(['## 新名＋新句法按现象','',
                 '下表是全量材料的反事实双对率和独立终值答案正确率，每格每种子 8 对、16 篇。该象限完整结构的每种子计数见下方 CSV。', '',
                 '| 现象 | GPT 双对 / 答案 | 候选双对 / 答案 | 消融双对 / 答案 |','|---|---:|---:|---:|'])
    for p,name in FAMILIES.items():
        values=[means(by_cell['full',m,'new_name_new_syntax',p]) for m in MODELS]
        lines.append('| '+name+' | '+' | '.join(f"{v['pair_both']:.2%} / {v['answer_acc']:.2%}" for v in values)+' |')
    lines.extend(['','[全部 720 个逐种子、逐档位、逐象限、逐现象单元](structure-cells.csv)含分母、整图和成对正确数。各运行的完整逐世界预测与错误记录位于 `Experiments/evaluation/<运行名>/`。', '',
                  '解析 Oracle 直接读取生成器给出的事件及有符号论元，再执行查询。在 640 篇、320 对上，整图、答案与双对均为 100%，NLL、Brier、ECE 均为 0。Oracle 拥有正确结构和已知任务语义，未参与三个语言模型的比较。[Oracle 逐项评分](../Experiments/evaluation/oracle/summary.json)'])
    emit('structure.md',lines)


def generations():
    lines=['# 英文自由续写与下一 token 预测','',
           '展示预设的第一个提示，三个全量模型均取训练种子 17。每个模型对四个提示都做贪心和抽样，全部 18 次运行合计 144 条续写。抽样温度 0.85、top-k 40、最长 64 个新 token，遇 EOS 停止。以下文本原样保留拼写、断行和未完词。','']
    for m,name in MODELS.items():
        tag=f'{m}-full-s17'; folder=EVAL/tag; samples=read(folder/'generations.json')
        lines.extend([f'## {name}','','输入 `'+samples[0]['prompt']+'`。',''])
        for a in samples[:2]:
            lines.extend([('贪心' if a['mode']=='greedy' else '固定种子抽样')+f"，{len(a['ids'])} 个新 token。",'','```text',a['continuation'],'```',''])
        nxt=read(folder/'language.json')['next_token_example']
        lines.append('同一提示的下一 token 前五项为 '+ '、'.join(f"`{t['text']!r}` {t['probability']:.2%}" for t in nxt)+'。')
        lines.extend(['',f'[该权重的八条自由续写与逐 token ID](../Experiments/evaluation/{tag}/generations.json)',''])
    lines.extend(['## 全部模型的生成统计','','每个数是全量档三个种子、各四个提示的算术均值。二元组多样率为不同二元组数除以二元组总数；四元组重复率为 1 减四元组多样率。它们衡量重复，语法、连贯性和事实一致性需结合原文另看。','',
                  '| 模型 | 解码 | 平均新 token | 二元组多样率 | 四元组重复率 |','|---|---|---:|---:|---:|'])
    for m,name in MODELS.items():
        all_samples=[a for s in (17,41,73) for a in read(EVAL/f'{m}-full-s{s}'/'generations.json')]
        for mode,label in [('greedy','贪心'),('sample','抽样')]:
            group=[a for a in all_samples if a['mode']==mode]
            def avg(k):
                return statistics.mean(a[k] for a in group if a[k] is not None)
            lines.append(f"| {name} | {label} | {avg('generated_tokens'):.1f} | {avg('distinct_bigram_ratio'):.2%} | {avg('repeated_4gram_fraction'):.2%} |")
    emit('generations.md',lines)


def failures():
    tag='candidate-full-s17'; folder=EVAL/tag
    with gzip.open(folder/'worlds.jsonl.gz','rt',encoding='utf-8') as f:
        worlds=[json.loads(line) for line in f]
    hard=[w for w in worlds if w['quadrant']=='new_name_new_syntax']
    lines=['# 失败原句与配对预测','',
           '固定取全量候选、训练种子 17 的新名字＋新句法象限。下面每类从两成员给出相同预测的反事实对中取 ID 排序第一对。故事与三类概率完全对应同一冻结权重。所有成功和失败均保存在逐世界文件中。','']
    for p in ['object_focus','relative_clause','word_shift','underdetermined']:
        pairs={}
        for w in hard:
            if w['phenomenon']==p:
                pairs.setdefault(w['pair_id'],[]).append(w)
        eligible=[(i,ws) for i,ws in sorted(pairs.items()) if len({w['predicted_answer'] for w in ws})==1]
        if not eligible:
            continue
        pair,ws=eligible[0]; lines.extend([f'## {FAMILIES[p]}','','配对 ID `'+pair+'`。',''])
        for w in sorted(ws,key=lambda v:v['pair_member']):
            q=w['query']; probs=w['answer_probabilities']
            lines.extend(['> '+w['text'],'',f"问题 `Did {q['actor']} {q['predicate']} {q['patient']}?` 金答案 **{w['gold_answer']}**，模型答 **{w['predicted_answer']}**。yes / no / unknown 概率为 {probs['yes']:.3f} / {probs['no']:.3f} / {probs['unknown']:.3f}。",''])
        ex=next((w for w in ws if w['answer_correct']),ws[0]); lines.extend(['同对中一篇的关系读回如下。','',
            '| 来源 | 事件 1（施事，关系，受事，极性） | 事件 2 |','|---|---|---|'])
        for label,events in [('金结构',ex['gold_events']),('模型',ex['predicted_slots'])]:
            vals=[', '.join(str(ev[k]) for k in ('actor','predicate','patient','polarity')) for ev in events]
            lines.append('| '+label+' | '+' | '.join((vals+['无','无'])[:2])+' |')
        lines.append('')
    lines.append(f'[全部 640 篇的预测结构、真实结构和答案概率](../Experiments/evaluation/{tag}/worlds.jsonl.gz)与[失败分类样例](../Experiments/evaluation/{tag}/failures.jsonl)可用于复核。')
    emit('failures.md',lines)


if __name__=='__main__':
    structural(); generations(); failures()
