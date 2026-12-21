import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base import *
def report():
    out={}
    for panel in ('bridge','cross','joint'):
        rows=list(lines(DATA/'binding'/f'{panel}.jsonl'))
        def first(r):
            return r['text'].split('，' if r['lang']=='zh' else ',')[0]
        groups=[1 if first(a)!=first(b) else 2 for a,b in zip(rows[::2],rows[1::2])]
        out[panel]={}
        for arm in ('gpt','umi','position'):
            for seed in (17,41,73):
                name=f'bind-{arm}-{seed}'
                r=read(LOG/name/(panel+'.json'))
                acc=[a==b for a,b in zip(r['pred'],r['y'])]
                out[panel][name]={str(i):[sum(x and y and k==i for x,y,k in zip(acc[::2],acc[1::2],groups)),groups.count(i)] for i in (1,2)}
    write(REP/'swap-location.json',out)
    print(out['cross']['bind-umi-73'])
if __name__=='__main__':report()
