"""Local, regenerable figures for the frozen runs."""
import os,sys,json
from pathlib import Path
P=Path(__file__).resolve().parents[1]
R=P/'Reports'
os.environ['MPLCONFIGDIR']=str(P/'Logs'/'plot')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
def read(path):return json.loads(path.read_bytes())
ink='#102e40'; quiet='#4d6979';bg='#f6f8f7';teal='#087e78';amber='#c05429';gray='#66859d';purple='#73689c'
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='C:/Windows/Fonts/msyh.ttc').get_name(),
    'axes.unicode_minus':False,'font.size':11,'text.color':ink,'xtick.color':quiet,'ytick.color':ink,
    'figure.facecolor':bg,'axes.facecolor':bg,'axes.edgecolor':bg,'axes.labelcolor':quiet})
def panel(ax):
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6)
    for s in ax.spines.values():s.set_visible(False)
def main():
    f=read(P/'Fresh'/'results.json')['reports']
    fig=plt.figure(figsize=(13.6,7.55))
    fig.text(.055,.925,'UMI    /    BILINGUAL 05                                   256 个新情境     ×     3 个固定种子',size=11,color=teal,weight='bold')
    fig.text(.055,.833,'同一组关系，换成强调句后有多少仍能答对？',size=24,weight='bold')
    fig.text(.055,.777,'每个情境含两篇主客互换的短文。下方每项都要求对应写法的所有回答同时正确。',size=13,color=quiet)
    groups=[('primary','paired','独立角色 · 双约束'),('Joint','augment','联合角色 · 普通增强'),('Joint','same','联合角色 · 同义约束'),('Joint','reverse','联合角色 · 换向约束'),('Joint','paired','联合角色 · 双约束')]
    for i,(key,title,color) in enumerate([('four','主动和被动四答',teal),('six','再加主语强调，共六答',amber),('new_six','改加宾语前置，共六答',purple)]):
        ax=fig.add_axes([.217+.262*i,.204,.221,.444])
        panel(ax)
        ax.set_ylim(-.53,4.53);ax.set_xlim(0,100)
        ax.axhspan(-.48,.48,color='#e2eeeb',zorder=-1)
        ax.set_title(title,loc='left',color=color,fontsize=13,fontweight='bold',pad=12)
        vals=[f[m]['means'][a][key]*100 for m,a,label in groups]
        ax.set_yticks([4,3,2,1,0],[g[2] for g in groups] if i==0 else ['']*5,fontsize=12)
        ax.set_xticks([0,25,50,75,100],['0','25','50','75','100%'],fontsize=9)
        ax.grid(axis='x',color='#dae3e5',lw=.9)
        for j,v in enumerate(vals):
            ax.barh(4-j,v,height=.41,color=color,alpha=1 if j==4 else .76)
            ax.text(v+1.6,4-j,f'{v:.2f}%',va='center',fontsize=10.7,weight='bold' if j==4 else 'normal')
    fig.text(.055,.086,'四个联合组共享参数规模、训练样本和步数。浅色底纹标出双约束组。',color=quiet,size=11)
    fig.text(.055,.043,'这是模型冻结后的同源模板复核。原主试验中，独立角色的普通增强与双约束组六答全对率均为 0%。',color=quiet,size=11)
    fig.savefig(R/'overview.png',dpi=155)
    plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(12.8,7.9))
    fig.subplots_adjust(left=.08,right=.96,top=.785,bottom=.122,hspace=.45,wspace=.16)
    fig.text(.065,.925,'训练与固定验证集的答案负对数似然',fontsize=20,weight='bold')
    fig.text(.065,.871,'深色线为三种子均值，浅色区域为最小到最大值。训练曲线从第 288 步开始，纵轴使用对数刻度。',size=11.5,color=quiet)
    for col,(k,title) in enumerate([('','独立角色与普通注意力'),('Joint','联合角色')]):
        for i in [0,1]:
            ax=axs[i][col];panel(ax)
            ax.set_title(title+'   /   '+('训练区间均值' if i==0 else '验证集'),loc='left',size=12,pad=8)
            ax.grid(which='major',color='#dae3e5',lw=.8)
            steps=[0,288,576,864,1152]
            ax.set_xticks(steps);ax.set_xlim(0,1170)
            ax.set_yscale('log');ax.set_ylim(.019,6)
            ax.set_yticks([.03,.1,.3,1,3],['0.03','0.1','0.3','1','3'])
            ax.minorticks_off()
            for a,color,name in [('flat',gray,'普通注意力'),('augment','#293c54','普通增强'),('same',purple,'同义约束'),('reverse',amber,'换向约束'),('paired',teal,'双约束')]:
                if a=='flat' and k:continue
                mat=[]
                for s in [17,41,73]:
                    curve=read(P/k/'Logs'/f'{a}-{s}'/'curve.json')
                    if i==0:
                        # Merge intervals if an intentional pause added an extra record.
                        data=[]
                        for lo,hi in zip(steps,steps[1:]):
                            data.append(sum((c['step']-prev['step'])*c['train_nll'] for prev,c in zip(curve,curve[1:]) if lo<c['step']<=hi)/(hi-lo))
                    else:data=[c['val']['nll'] for c in curve if c['step'] in steps]
                    mat.append(data)
                ar=np.array(mat);x=steps[1-i:]
                ax.fill_between(x,ar.min(0),ar.max(0),color=color,alpha=.10,linewidth=0)
                ax.plot(x,ar.mean(0),'.-',color=color,lw=2.0,label=name)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',ncol=5,frameon=False,bbox_to_anchor=(.5,.004))
    fig.savefig(R/'curves.png',dpi=135)
    plt.close(fig)
if __name__=='__main__':main()
