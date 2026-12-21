"""Generate plots, a resource ledger and a complete transcript from recorded values."""
from pathlib import Path
import csv
import datetime as dt
import json
import os
import statistics
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
os.environ['MPLCONFIGDIR']=str(ROOT/'Logs/matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MaxNLocator
from streams import ROOT,read_json,write_json

OUT=ROOT/'Reports'
BLUE='#2554b0'
GREEN='#007c70'
INK='#1d3045'
SOFT='#8593a3'
FONT='C:/Windows/Fonts/msyh.ttc'
if Path(FONT).exists():
    plt.rcParams['font.family']=FontProperties(fname=FONT).get_name()
plt.rcParams.update({'axes.unicode_minus':False,'axes.edgecolor':'#c9d3df','axes.spines.top':False,
                     'axes.spines.right':False,'text.color':INK,'xtick.color':'#52637a','ytick.color':'#52637a',
                     'axes.labelcolor':'#52637a','axes.titlecolor':INK,'font.size':10})


def resource(phase):
    folder=ROOT/'Logs'/phase
    rows=[json.loads(l) for l in (folder/'curve.jsonl').read_text().splitlines() if l.strip()]
    complete=(folder/'done.json').is_file()
    info=read_json(folder/'done.json') if complete else {}
    train=rows[1:]
    samples=[]
    for row in csv.reader((folder/'gpu.csv').open(encoding='utf8')):
        if len(row)!=5:
            continue
        try:
            timestamp=dt.datetime.strptime(row[0].strip(),'%Y/%m/%d %H:%M:%S.%f')
            samples.append([timestamp]+[float(v.strip()) for v in row[1:]])
        except ValueError:
            continue
    intervals=[((a[1]+b[1])/2,(b[0]-a[0]).total_seconds()) for a,b in zip(samples,samples[1:])]
    seconds=sum(s for _,s in intervals if 0<s<7)
    energy=sum(w*s for w,s in intervals if 0<s<7)/3600
    elapsed=info.get('elapsed_s',rows[-1]['elapsed_s'])
    stats=dict(steps=rows[-1]['step'],targets=rows[-1]['tokens'],elapsed_s=elapsed,
               wall_targets_s=round(rows[-1]['tokens']/elapsed),positions=sum(r['positions'] for r in train),
               compute_s=sum(r['compute_s'] for r in train),train_targets_s=round(rows[-1]['tokens']/sum(r['compute_s'] for r in train)),
               peak_allocated_mib=max(r['allocated_mib'] for r in train),peak_reserved_mib=max(r['reserved_mib'] for r in train),
               gpu_samples=len(samples),peak_board_mib=max(r[3] for r in samples),max_c=max(r[4] for r in samples),
               mean_w=statistics.mean(r[1] for r in samples),sampled_wh=energy,sampled_s=seconds,
               best_step=info.get('best_step'),complete=complete)
    return rows,stats


def curves(phases):
    fig,axes=plt.subplots(len(phases),2,figsize=(12.8,4*len(phases)+.65),squeeze=False)
    for i,(label,rows) in enumerate(phases):
        a,b=axes[i]
        valid=[r for r in rows if 'val' in r]
        a.plot([r['step'] for r in rows[1:]],[r['train_nll'] for r in rows[1:]],c=SOFT,lw=1,alpha=.85,label='训练')
        for lang,color,name in [('zh',BLUE,'中文验证'),('en',GREEN,'英文验证')]:
            x=[r['step'] for r in valid]
            a.plot(x,[r['val'][lang]['nll'] for r in valid],color=color,lw=1.8,marker='o',ms=3.5,label=name)
            b.plot(x,[r['val'][lang]['ppl'] for r in valid],color=color,lw=1.8,marker='o',ms=3.5,label=name)
        b.set_yscale('log')
        for chart,title in ((a,'逐 token 损失 NLL'),(b,'验证困惑度 PPL（对数刻度）')):
            chart.set_title(label+'  ·  '+title,loc='left',pad=12,fontsize=12,fontweight='bold')
            chart.set_xlabel('优化步')
            chart.xaxis.set_major_locator(MaxNLocator(6,integer=True))
            chart.yaxis.grid(True,alpha=.25)
            chart.set_axisbelow(True)
            chart.legend(frameon=False,loc='upper right',ncol=1,fontsize=9)
            chart.margins(x=.03,y=.12)
    fig.suptitle('UMI   /   中英文双语实验 01     ·     训练与验证',x=.066,ha='left',fontsize=17,fontweight='bold')
    fig.tight_layout(rect=[.01,.015,1,.96],h_pad=2.8,w_pad=2.6)
    fig.savefig(OUT/'curves.png',dpi=160,facecolor='white',bbox_inches='tight')
    plt.close(fig)


def quote(s):
    return '\n'.join('> '+line for line in (s or '（空回答）').splitlines())


def transcript():
    report=read_json(OUT/'dialogue.json')
    lines=['# 28 组实际生成记录','',
           '按预先保存的次序展示所有回答。温度为 0，每轮上限 72 个词元。只把模型自己的上轮输出与用户消息放入历史。问句或回答的训练重合以规范化全文匹配计算。中文或英文的常用短语重复率较高。完整 ID、终止方式、延迟和逐项重合标记见 [dialogue.json](dialogue.json)。','']
    labels={'seen':'已见问法对照','novel':'开放问题','transfer':'换词与对照','context':'多轮语境'}
    for case in report['examples']:
        lines.extend([f"## {case['id']} · {labels[case['group']]}",''])
        for turn in case['turns']:
            lines.extend(['**提问**','',quote(turn['q']),'','**UMI**','',quote(turn['text']),''])
            tags=['问题与训练问句重合' if turn['seen_sft_question'] else '未检出同一训练问句',
                  '回答与训练答案重合' if turn['seen_sft_answer'] else '未检出同一训练答案']
            if not turn['stopped_on_end']:
                tags.append('生成到达上限')
            lines.extend([' · '.join(tags)+'。',''])
        if case['expected'] is not None:
            lines.extend([f"预期目标为 {case['expected']}，按约定判为{'命中' if case['hit'] else '未命中'}。",''])
    (OUT/'transcript.md').write_text('\n'.join(lines),encoding='utf8')


def main():
    data={}
    plots=[]
    for phase,label in (('pilot','先导'),('pretrain','预训练'),('sft','指令训练')):
        if not (ROOT/'Logs'/phase/'curve.jsonl').exists():
            continue
        rows,ledger=resource(phase)
        data[phase]=ledger
        print(phase,ledger)
        if phase!='pilot':
            plots.append((label,rows))
    write_json(OUT/'resources.json',data)
    if plots:
        curves(plots)
    if (OUT/'dialogue.json').exists():
        transcript()


if __name__=='__main__':
    main()
