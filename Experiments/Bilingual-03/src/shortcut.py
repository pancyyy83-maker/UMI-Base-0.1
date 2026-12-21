import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
"""Post-hoc negative control using only text. Do not add this to primary gates."""
from mentions import c,tensorize,fixed
import re
def weight(text):
    header,body=text.split('\n')
    names=re.findall(r'\[([^\]]+)\]',header)
    pattern=re.compile('|'.join(map(re.escape,names)))
    occ=[]
    for segment in re.split(r'[。！？，、,.!?;；\n]',body):
        words=set(re.findall(r'[a-z]+|[\u3400-\u9fff]',pattern.sub(' ',segment).casefold()))
        for m in pattern.finditer(segment):
            occ.append((m.group(),not segment[:m.start()].strip(' ['),words))
    out=torch.zeros(8)
    for i,(entity,lead,ws) in enumerate(occ):
        rest=[terms for other,_,terms in occ[i+1:] if other==entity]
        if rest and lead: out[i]=1+len(ws & rest[-1])
    return out
def main():
    out=REP/'lexical'
    out.mkdir(exist_ok=True)
    result={}
    for p in c['panels']:
        ids,loc,member,s,r,end,gold=tensorize(p,'cpu')
        w=torch.stack([weight(row['text']) for row in lines(DATA/(p+'.jsonl'))])
        z=fixed((ids,loc,member,s*w,r,end,gold))
        stats=metrics(z,gold)
        stats['ties']=int(((z==z.amax(-1,keepdim=True)).sum(-1)>1).sum())
        result[p]=stats
        write(out/(p+'.json'),dict(probabilities=z.softmax(-1).tolist(),pred=z.argmax(-1).tolist(),y=gold.tolist()))
        print(p,stats['both'],stats['correct'],stats['ties'])
    write(out/'results.json',dict(code=sha(Path(__file__)),metrics=result,posthoc=True))
if __name__=='__main__':main()
