import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base import *
import math
def draft(s):
    folder=LOG/s
    data=read(folder/'curve.json')
    info=read(folder/'done.json')
    cfg=read(folder/'run.json')
    sel=info['beststep']
    out=[f'# {s} 实验记录','','以实际训练时间统计，含验证及定期保存，进程外等待、启动和独立测试不计入。', '',f"本阶段共 {info['steps']:,} 步，实际监督 {info['trained']:,} 个目标，在 {info['elapsed_s']:.2f} 秒内完成。每秒 {info['targets_s']:,.0f} 个目标。最佳检查点在第 {sel} 步。",'',f"起点 SHA-256 为 `{cfg.get('origin',cfg.get('initial'))}`。",'',f"选中权重 SHA-256 为 `{info['weights_sha256']}`。",'',f'[配置](../configs/{s}.json) · [完整曲线](../Logs/{s}/curve.json) · [权重](../Models/{s}/best.pt) · [可恢复断点](../Models/{s}/resume.pt)','',
    '## 验证轨迹','','固定取中英文各 192 个原文章窗口、192 个新语料窗口及各 256 条新回答。继续预训练的综合分按两种文章四项取均值，指令训练按原文章及新回答四项取均值，均使用 NLL。短答阶段另用开发分选模。重复率为 12 条开发题各自的词元四元组重复比例均值。中文形式只检查终止、标点、乱码和重复，理解能力需另看实际回答。','',
    '|步数|区间训练 NLL|综合 NLL|文章中 PPL|文章英|新文本中|新文本英|回答中|回答英|重复率|正常终止|中文形式|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in data:
        if 'val' not in row: continue
        k=row['step']
        v=row['val']
        q=row['dev']
        def pp(tag): return '|'.join(f"{v[tag+'_'+lang]['ppl']:.2f}" for lang in ('zh','en'))
        loss=f"{row['loss']:.3f}" if row['loss']!=None else '—'
        out.append(f"|[{k}](../Logs/{s}/dev-{k:05}.json)|{loss}|{row['score']:.3f}|{pp('article')}|{pp('new')}|{pp('qa')}|{q['repeat4']:.1%}|{q['end']:.1%}|{q['form_zh']:.1%}|")
    out+=['','## 中文连贯性抽查','','每个验证点固定两题，展示完整回答，含截断和重复。所有中英文回答可通过上表步数链接查看。']
    for row in data:
        if 'val' not in row: continue
        k=row['step']
        dev=read(folder/f'dev-{k:05}.json')
        out+=['',f'### 第 {k} 步','','~~~text']
        for r in [dev[1],dev[3]]:
            out.extend([r['prompt'],r['text']])
        out+=['~~~']
    (REP/(s+'.md')).write_text('\n'.join(out),encoding='utf8')
if __name__=='__main__':
    for s in ['continue','pure','mix','short']:
        if (LOG/s/'done.json').exists():
            draft(s)
            print(s)
