import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base import *
os.environ['MPLCONFIGDIR']=str(LOG/'mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc').get_name()
plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#bdcbd2','axes.labelcolor':'#405966','text.color':'#122f42','xtick.color':'#425a68','ytick.color':'#425a68','font.size':10})
ink='#14385c'
blue='#2472b3'
orange='#bb5b22'
green='#0c8175'
def plot_language():
    fig,axs=plt.subplots(2,3,figsize=(15,7.6))
    fig.subplots_adjust(top=.845,left=.06,right=.97,hspace=.56,wspace=.25,bottom=.12)
    fig.text(.055,.944,'UMI  02    /    语言能力与遗忘',fontsize=20,fontweight='bold',color=ink)
    fig.text(.055,.895,'上排为训练损失和固定验证损失。下排是同起点、同有效目标数的两条指令训练曲线。',fontsize=11)
    for i,(s,title) in enumerate([('continue','继续预训练'),('pure','纯指令'),('mix','混合指令')]):
        rows=read(LOG/s/'curve.json')
        val=[r for r in rows if 'val' in r]
        ax=axs[0,i]
        ax.set_title(title,loc='left',fontweight='bold')
        ax.plot([r['step'] for r in rows[1:]],[r['loss'] for r in rows[1:]],lw=1,color='#8497ae',label='训练 NLL')
        ax.plot([r['step'] for r in val],[r['score'] for r in val],marker='o',lw=2,ms=4,color=[ink,orange,green][i],label='验证综合 NLL')
        ax.legend(fontsize=9,frameon=False)
        if i:
            for j,(title2,typ) in enumerate([('原文章困惑度','article'),('新回答困惑度','qa'),('开发题四元组重复率 (%)','rep')]):
                ax=axs[1,j]
                ax.set_title(title2,loc='left',fontweight='bold')
                if typ=='rep':
                    ax.plot([r['step'] for r in val],[r['dev']['repeat4']*100 for r in val],lw=2,marker='o',ms=4,color=[ink,orange,green][i],label=title)
                else:
                    for lang,ln,ls in [('zh','中','-'),('en','英','--')]:
                        ax.plot([r['step'] for r in val],[r['val'][typ+'_'+lang]['ppl'] for r in val],lw=1.8,marker='o',ms=3,linestyle=ls,color=[ink,orange,green][i],label=title+' · '+ln)
                if i==2: ax.legend(fontsize=8,ncol=2,frameon=False)
    for ax in axs.flat:
        ax.grid(axis='y',alpha=.16)
        ax.set_xlabel('优化步数',fontsize=9)
    fig.text(.055,.027,'验证综合分为四项 NLL 的算术均值。继续预训练使用原文章与新语料，指令训练使用原文章与新回答。开发题只供诊断。',fontsize=9)
    fig.savefig(REP/'language.png',dpi=145)
    plt.close(fig)
def plot_binding():
    rows=read(REP/'binding-summary.json')['panels']
    fig,ax=plt.subplots(figsize=(11,5.2))
    fig.subplots_adjust(top=.76,left=.07,bottom=.15,right=.97)
    fig.text(.063,.9,'UMI  02    /    交换参与者后，两题能否同时答对？',fontsize=18,color=ink,fontweight='bold')
    fig.text(.064,.833,'每个条件有 192 对题，中文与英文各 96 对。柱为三个种子的均值，圆点为各个种子的实测值。',fontsize=10.5)
    x=np.arange(len(rows))
    for i,(a,l,c) in enumerate([('gpt','普通 GPT',blue),('umi','UMI 内容匹配',green),('position','位置消融',orange)]):
        pos=x+(i-1)*.25
        ax.bar(pos,[r[a]['pair']*100 for r in rows.values()],width=.22,color=c,alpha=.84,label=l,zorder=2)
        for j,dx in enumerate([-.044,0,.044]):
            ax.scatter(pos+dx,[100*r[a]['seed_pairs'][j]/192 for r in rows.values()],color=c,s=29,edgecolors='white',linewidths=.95,zorder=3)
    ax.set_xticks(x,['熟名直接','陌生实体','关系重组','单句双跳','跨句指代','联合迁移'])
    ax.set_ylim(0,106)
    ax.set_ylabel('成对正确率 (%)')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.14),ncol=3,frameon=False)
    ax.grid(axis='y',alpha=.16)
    fig.savefig(REP/'binding.png',dpi=145)
    plt.close(fig)
if __name__=='__main__':
    plot_language()
    if (REP/'binding-summary.json').exists(): plot_binding()
