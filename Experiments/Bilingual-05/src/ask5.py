import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base5 import *
from answers5 import collect,extract
from restore5 import restore
from collections import Counter
import argparse
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode',choices=['Joint','primary','Decode'],default='Joint')
    ap.add_argument('--arm',choices=cfg['arms'],default='paired')
    ap.add_argument('--passage')
    ap.add_argument('--question')
    ap.add_argument('--demo',action='store_true')
    args=ap.parse_args()
    if args.mode!='primary' and args.arm=='flat':ap.error('flat 只适用于 primary。')
    if bool(args.passage)!=bool(args.question):ap.error('请同时提供正文与问题。')
    print('UMI 05   /  本机事件提取实验    ',args.mode,args.arm)
    print('直接输入完整问题。输出仅限原文片段，可能答错。不会保存输入。')
    lm=backbone().cuda()
    models=[restore(args.mode,args.arm,s) for s in cfg['seeds']]
    folder=R if args.mode=='primary' else P/args.mode
    stats=read(folder/'summary.json')['aligned']
    flips=[stats[f'{args.arm}-{s}']['reverse_calibration'] for s in cfg['seeds']]
    def answer(text,q,trace):
        prompt=collect([(text,q)],lm)
        answers=[]
        for m,rev,s in zip(models,flips,cfg['seeds']):
            row=extract(m,prompt,rev)[0]
            answers.append(row['answer'])
            print(f"  {s}    首步最高分片段「{row['first']}」   最终「{row['answer']}」")
            if trace and 'roles' in row:
                print('        各句推测的双方　'+'　'.join(f'{a} → {b}' for a,b in row['roles']))
        name,n=Counter(answers).most_common(1)[0]
        print('三个种子分歧，无法形成多数。' if n==1 else f'多数结果为「{name}」，{n}/3。')
    def demo():
        for p,q,ans in read(C/'manual.json')[:3]:
            print('\n'+p+' '+q)
            answer(p,q,True)
            print('期望回答为 '+ans)
    if args.demo:demo();return
    if args.question:answer(args.passage,args.question,True);return
    print('每次 2 至 6 句正文，用句号分开，每句最多 14 个汉字或英文词。')
    print('输入 /demo 看三个改写，/test 随机看一组保留题，/trace 切换内部角色显示，/quit 退出。')
    trace=False
    while True:
        try:
            p=input('\n正文 > ').strip()
            if p=='/quit':break
            if p=='/trace':
                trace=not trace
                print('显示推测的两方' if trace else '隐藏两方')
                continue
            if p=='/demo':demo();continue
            if p=='/test':
                j=random.randrange(cfg['worlds']*2)
                for k in ('active','passive','cleft'):
                    r=list(lines(D/(k+'.jsonl')))[j]
                    print('\n'+r['passage']+' '+r['question'])
                    answer(r['passage'],r['question'],trace)
                    print('期望回答为 '+r['answer'])
                continue
            if not p:continue
            q=input('问题 > ').strip()
            if q:answer(p,q,trace)
        except (EOFError,KeyboardInterrupt):break
        except ValueError as exc:print('输入暂不支持。',exc)
if __name__=='__main__':main()
