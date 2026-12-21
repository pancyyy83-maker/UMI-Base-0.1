import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from core import *
from probe import prepare,apply
from length_probe import get_model as restore
from collections import Counter
from contextlib import redirect_stdout
import io,argparse
def ask(models,lm,p,q):
    with redirect_stdout(io.StringIO()):
        batch=prepare([(p,q)],lm)
        answers=[apply(m,lm,batch)[0] for m in models]
    for s,a in zip(cfg['seeds'],answers):
        if 'first' in a:
            print(f"  {s}    第一步 {a['first']}    第二步 {a['answer']}    原问题直接读出 {a['raw']}")
        else:print(f"  {s}    {a['raw']}")
    name,count=Counter(r['answer'] for r in answers).most_common(1)[0]
    if count==1:print('三个模型意见不同，无法给出一致答案。')
    else: print(f'提取结果为 {name}（{count}/3）。结果可能错误。')
    return answers
def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--passage')
    cli.add_argument('--question')
    cli.add_argument('--arm',choices=cfg['arms'],default='join')
    cli.add_argument('--diet',choices=['main','root','branch','varied'],default='varied')
    cli.add_argument('--demo',action='store_true')
    args=cli.parse_args()
    print('UMI 04   本地人名提取实验   ',args.diet,args.arm)
    print('只从原文复制片段。部分两句式问题会按规则拆问。三个种子一致也可能出错。')
    lm=backbone().cuda()
    models=[restore(args.diet,args.arm,s) for s in cfg['seeds']]
    if args.passage and args.question:
        ask(models,lm,args.passage,args.question)
        return
    print('建议输入 2 至 6 句正文，用句号分隔，每句至多 14 个汉字或英文单词。')
    print('输入 /demo 查看同一事件的三种说法，/test 查看新题，/quit 离开。')
    def demo():
        for p,q,y in read(C/'manual.json')[:3]:
            print('\n'+p+q)
            ask(models,lm,p,q)
            print('标准答案为 '+y)
    if args.demo:
        demo()
        return
    while True:
        try:
            p=input('\n正文 > ').strip()
            if p=='/quit':break
            if not p: continue
            if p=='/demo':demo();continue
            if p=='/test':
                idx=random.randrange(256)
                for k in ['active','passive','cleft']:
                    v=list(lines(P/'Transfer'/'Data'/(k+'.jsonl')))[idx]
                    print('\n'+v['passage']+' '+v['question'])
                    ask(models,lm,v['passage'],v['question'])
                    print('标准答案为 '+v['answer'])
                continue
            q=input('问题 > ').strip()
            if q: ask(models,lm,p,q)
        except ValueError as err:print('无法处理输入。',err)
        except (KeyboardInterrupt,EOFError):break
if __name__=='__main__':main()
