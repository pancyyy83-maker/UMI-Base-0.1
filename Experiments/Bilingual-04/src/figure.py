import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from core import *
os.environ['MPLCONFIGDIR']=str(L/'plots')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc').get_name()
ink='#183349'
slate='#4b6473'
teal='#007c74'
rust='#b75328'
plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'font.size':11,'text.color':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':slate,'ytick.color':slate})
def main():
    res=read(P/'Length/Reports/results.json')['scores']
    start=read(R/'summary.json')['averages']
    fig=plt.figure(figsize=(12.5,7.8))
    fig.text(.055,.926,'UMI  04     /     同一件事改个说法，还能找对人吗？',fontsize=21,weight='bold')
    fig.text(.055,.874,'每个世界含两道答案相反的问题。四答要求主动和被动都对，六答再加主语强调，十答再加混排和宾语强调。',color=slate)
    labels=['普通注意力','共享连接','边缘消融']
    axes=[fig.add_axes(box) for box in [[.145,.574,.788,.186],[.145,.202,.312,.212],[.62,.202,.312,.212]]]
    for j,ax in enumerate(axes):
        if j==0:
            data=[[start[a][t]*100 for a in cfg['arms']] for t in ['ap','all6']]
            xnames=['四答全对','六答全对']
            ax.set_xlim(0,15)
            marks=[0,5,10,15]
            title='主实验    原问题直接读出，两语合计'
        else:
            data=[[sum(v['changed']['chain'][k][j] for name,v in res.items() if name.startswith('varied-'+a))*100/192 for k in ['four','six','all']] for a in ['join']]
            data=[[x] for x in data[0]]
            xnames=['四答全对','六答全对','十答全对']
            ax.set_xlim(0,115)
            marks=[0,25,50,75,100]
            title='中文   双字姓名' if j==1 else '英文   双词姓名'
        y=np.arange(len(data))[::-1]
        ax.set_xticks(marks,[str(i)+'%' for i in marks],fontsize=9)
        ax.set_yticks(y,xnames)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#dae5e7',lw=.8)
        ax.tick_params(axis='both',length=0,pad=7)
        for i,v in enumerate(np.array(data).T):
            pos=y+(.23*(1-i) if j==0 else 0)
            col=['#81929e',teal,rust][i] if j==0 else (teal if j==1 else '#32629a')
            ax.barh(pos,v,.19 if j==0 else .55,color=col,label=labels[i])
            for x,p in zip(v,pos):
                ax.text(x+(.12 if j==0 else 1.5),p,f'{x:.2f}%' if j==0 else f'{x:.1f}%',fontsize=9 if j==0 else 10,va='center')
        if j==0:
            ax.legend(loc='lower right',frameon=False,ncol=3,fontsize=10)
            fig.text(.055,.797,title,fontsize=13,weight='bold')
        else:ax.set_title(title,fontsize=12,loc='left',pad=9,weight='bold')
    fig.text(.055,.493,'补充实验    手写拆问、长短姓名混合训练、共享连接，另用一套新题',fontsize=13,weight='bold')
    fig.text(.055,.097,'上下图的题库、训练内容、推理方式和横轴刻度不同，不能将两图的差作为单一机制的增益。',fontsize=10,color=slate)
    fig.text(.055,.054,'每项均为 17、41、73 三个随机种子的平均值。每种语言有 64 个测试世界，种子间复用同一套题。',fontsize=10,color=slate)
    fig.savefig(R/'overview.png',dpi=125)
    plt.close(fig)
if __name__=='__main__':main()
