import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
os.environ['MPLCONFIGDIR']=str(LOG/'mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.colors import LinearSegmentedColormap
from mentions import c
ink='#16334a'
slate='#425c69'
font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc').get_name()
plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'text.color':ink,'font.size':11,'xtick.color':slate,'ytick.color':ink})
def heat(ax,x,xs,ys,colors,ceiling=100):
    ax.imshow(x,cmap=LinearSegmentedColormap.from_list('m',colors),vmin=0,vmax=ceiling,aspect='auto',interpolation='nearest')
    ax.set_xticks(range(len(xs)),xs)
    ax.set_yticks(range(len(ys)),ys)
    ax.tick_params(axis='both',which='both',length=0,pad=8)
    ax.xaxis.tick_top()
    for spine in ax.spines.values():spine.set_visible(False)
    for i,row in enumerate(x):
        for j,v in enumerate(row):
            ax.text(j,i,(('%.1f'%v).removesuffix('.0') if ceiling==100 else str(v)),va='center',ha='center',fontsize=11 if ceiling==100 else 16,color='white' if v>ceiling*.55 else ink)
    for k in range(1,len(xs)):ax.axvline(k-.5,lw=2,color='white')
    for k in range(1,len(ys)):ax.axhline(k-.5,lw=2,color='white')
def main():
    r=read(REP/'summary.json')
    groups=['legacy-gpt','legacy-umi','original-local','original-marginal','original-join','direction-gpt','direction-local','direction-marginal','direction-join','fixed','prefix','cut-direction']
    title=['原数据   普通 GPT','原数据   02 指针','原数据   局部读出','原数据   仅保留边缘','原数据   共享连接','方向题   普通 GPT','方向题   局部读出','方向题   仅保留边缘','方向题   共享连接','固定规则   重复词','固定规则   加句首限制','方向题   测试时切断配对']
    m=np.array([[100*r['means'][g][p]['pair'] for p in c['panels']] for g in groups])
    lex=read(REP/'lexical/results.json')['metrics']
    title.insert(-1,'固定规则   再加提问词匹配')
    m=np.insert(m,len(m)-1,[lex[p]['pair']*100 for p in c['panels']],axis=0)
    fig=plt.figure(figsize=(12.5,8.8))
    fig.text(.044,.928,'UMI  03     /     关系绑定的收益能迁移多远？',size=21,weight='bold')
    fig.text(.045,.875,'成对正确率（%）     同一对题词元相同、答案不同。每项中英文各 80 对，训练模型取三个种子的均值。',color=slate)
    ax=fig.add_axes([.229,.155,.722,.63])
    heat(ax,m,['单跳','换前段','换后段','主动角色','去括号','被动句','换动词'],title,['#eff5f5','#90c9c7','#2a8887','#10556a'])
    for h in (4.5,8.5,11.5):ax.axhline(h,lw=3.5,color='white')
    for t in ax.get_yticklabels():
        if '共享连接' in t.get_text(): t.set_color('#007973'); t.set_fontweight('bold')
    fig.text(.045,.093,'“去括号”保留题首名单。“主动角色”和“被动句”描述相同的事件。末行复用方向题共享连接的权重，仅在推理时改用边缘量。',size=10,color=slate)
    fig.text(.045,.052,'这些结果只评价四选一读出。没有名单的自由生成另行计分。',size=10,color=slate)
    fig.savefig(REP/'results.png',dpi=145)
    plt.close(fig)
    x=read(REP/'crossover.json')['panels']['entity']
    fig=plt.figure(figsize=(10.5,5.2))
    fig.text(.046,.89,'UMI  03     /     同一初始化也会走向不同结果',size=19,weight='bold')
    fig.text(.046,.813,'复测 02 指针，每格 192 对未见姓名题，数字为两问全对的题对数。',color=slate)
    ax=fig.add_axes([.158,.192,.408,.49])
    heat(ax,x['counts'],['顺序 17','顺序 41','顺序 73'],['初值 17','初值 41','初值 73'],['#f8f4ed','#ffb068','#bf5026','#822c19'],130)
    for j,(lab,k) in enumerate([('初始化','init'),('样本顺序','order'),('交互余量','interaction')]):
        fig.text(.633,.615-j*.166,lab,color=slate,fontsize=12)
        fig.text(.804,.611-j*.166,f"{x[k]:.1%}",fontsize=17,weight='bold')
    fig.text(.046,.073,'右侧为这九格的平方和占比。各格仅一次，无法据此估计换一批种子后的贡献。',size=10,color=slate)
    fig.savefig(REP/'factor.png',dpi=135)
    plt.close(fig)
if __name__=='__main__':main()
