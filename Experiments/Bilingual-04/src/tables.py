import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from core import *
from transfer_data import BR
from length_data import BR as LR
import collections
def row(xs):return '| '+' | '.join(map(str,xs))+' |'
def head(xs):return [row(xs),row(['---']*len(xs))]
def save(key,txt):(R/key).write_text('\n'.join(txt)+'\n',encoding='utf8')
def main():
    tr=read(BR/'transfer.json')
    length=read(LR/'results.json')
    h=['主动','被动','混排','强调主语','强调宾语','四答','六答','十答']
    txt=['# 拆问补验的完整结果','','每格为答对的世界数，分母 128。前五列中每个世界要答对两题，四答包括主动与被动，六答再加主语强调，十答需要五种写法都通过。原始双跳问题和拆成两个单跳的问题分别评测。两步的中间人都由模型预测。','']
    main=read(R/'chain.json')['results']
    txt+=['## 初始测试集，调用同一模型两次','','每格依次为首问全对、最终人名全对、额外提供正确中间人时的终点全对。第三个数字使用了正确中间人，只作诊断。','','']
    ps=['active','passive','mixed','cleft','object','verbs','length','noise']
    txt+=head(['模型',*h[:5],'换词','长度','干扰'])
    for name,s in main.items():txt.append(row([name,*[' / '.join(str(s[p][k]) for k in ['first','final','given_mid']) for p in ps]]))
    for t,group in [('补验一，换整套新姓名',tr['scores']),('补验二，原长度测试', {k:v['regular'] for k,v in length['scores'].items()}),('补验二，双字中文与双词英文',{k:v['changed'] for k,v in length['scores'].items()})]:
        txt+=['','## '+t,'',*head(['模型',*h,'六答中 / 英','六答首尾均对','不拆问六答'])]
        for name,res in group.items():
            a=res['chain']
            txt.append(row([name,*[v[0] for v in a.values()],f"{a['six'][1]} / {a['six'][2]}",res['both']['six'][0],res['raw']['six'][0]]))
    txt+=['','## 三种子平均增益，以百分点计','','先在同一世界上平均三个种子，再有放回抽 128 个世界，重复 5000 次，种子 4802。区间不包含另换种子或句法的风险。未做多重比较修正。','',*head(['比较','项目','对照或模型','17','41','73','平均','95% 区间'])]
    def add(t,k,a,v):
        txt.append(row([t,k,a,*[f'{i*100:+.2f}' for i in [*v['seeds'],v['mean']]],' 至 '.join(f'{i*100:+.2f}' for i in v['ci'])]))
    for k,v in read(R/'summary.json')['deltas'].items():
        for a,q in v.items(): add('主实验 join 减对照',k,a,q)
    for i,title in [('change','branch 减 root'),('join_vs','branch 下 join 减对照')]:
        for k,v in tr[i].items():
            for a,q in v.items(): add(title,k,a,q)
    for t,p in length['deltas'].items():
        for a,v in p.items():
            for k,q in v.items():add(t+' 上 varied 减 branch',k,a,q)
    save('experiments.md',txt)
    manual=read(C/'manual.json')
    answers=read(BR/'manual.json')['outputs']
    answers.update(read(LR/'manual.json')['outputs'])
    txt=['# 16 道中英文短题','','这些手写题用于检查具体问题，不属于未见盲测。每个模型保留所有输出。带两步的问题在识别到既定问句时使用手工拆问规则。评分为去除两端空白后完整字符串等于正确名字。','',*head(['模型','中文 /8','英文 /8','合计 /16'])]
    for k,r in answers.items():
        hits=[a['answer'].strip()==q[2] for q,a in zip(manual,r)]
        txt.append(row([k,sum(hits[:8]),sum(hits[8:]),sum(hits)]))
    for j,(p,q,y) in enumerate(manual):
        txt+=['',f'## {j+1}　{q}','',p,'',f'目标人名为 **{y}**。三格依次是 17、41、73 号种子。','',*head(['模型','17','41','73'])]
        for d in ['main','root','branch','varied']:
            for a in cfg['arms']:
                def val(x):return (x['first']+' → ' if 'first' in x else '')+x['answer']+(' ✓' if x['answer']==y else '')
                txt.append(row([d+'-'+a,*[val(answers[f'{d}-{a}-{s}'][j]) for s in cfg['seeds']]]))
    save('manual.md',txt)
    examples=['# 打开真实输出','','各组固定展示第一道中文和第一道英文，保留原始生成文本。mix 和 short 最多生成 24 个词元，末尾可能截断。提取器输出为从正文中的连续片段复制。','']
    predictions=read(R/'predictions.json')
    for p in cfg['panels']:
        data=list(lines(D/(p+'.jsonl')))
        for ix in [0,2]:
            r=data[ix]
            examples+=['',f"## {p} · {r['language']}",'',r['passage'],'',r['question'],'',f"正确答案为 {r['answer']}。",'',*head(['系统','输出'])]
            for tag in ['mix','short','soft-17','join-17','join-41','join-73','marginal-17']:
                value=predictions[tag][p]['answer'][ix] or '（空）'
                examples.append(row([tag,value.replace('|','&#124;').replace('\n',' ↵ ').replace('<','&lt;')]))
    save('examples.md',examples)
if __name__=='__main__':main()
