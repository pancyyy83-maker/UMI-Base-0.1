import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base import *
from dialog import encode_examples
from sft_data import make_batch
from tokenizers import Tokenizer
import numpy as np
from collections import Counter
tok=Tokenizer.from_file(str(DATA/'tokens/tokenizer.json'))
dest=DATA/'sets/curriculum.jsonl'
def authored():
    for line in (DATA/'short.txt').read_text('utf8').splitlines():
        zq,za,eq,ea=line.split('|')
        for lang,q,a in [('zh',zq,za),('en',eq,ea)]:
            stems=['','你好，','我想问问，','今天想和你聊聊，'] if lang=='zh' else ['','Hello! ','Hey, ','Can we chat? ']
            for stem in stems:
                text=stem+q
                if lang=='zh' and q.endswith(('吗','什么','的','是怎么形成的','知道')): text+='？'
                if lang=='en' and re.match('^(Can|What|How|Why|Do|Could|Where) ',q): text+='?'
                yield lang,text,a,'short'
    for a in range(1,11):
        for b in range(1,5):
            for op,wordz,worde,res in [('+','加','plus',a+b),('×','乘','times',a*b)]:
                yield 'zh',f'{a}{wordz}{b}等于几？',f'{a}{wordz}{b}等于{res}。','arithmetic'
                yield 'en',f'How much is {a} {worde} {b}?',f'{a} {worde} {b} equals {res}.','arithmetic'
                yield 'zh',f'帮我计算 {a}{op}{b}。',f'{a}{op}{b} = {res}。','arithmetic'
                yield 'en',f'Calculate {a} {op} {b}.',f'{a} {op} {b} = {res}.','arithmetic'
    pairs=[('桌子','table'),('书','book'),('苹果','apple'),('门','door'),('大海','sea'),('温暖','warm'),('猫','cat'),('明天','tomorrow'),('朋友','friend'),('动物','animal'),('水','water'),('天空','sky'),('书包','schoolbag'),('铅笔','pencil'),('花','flower'),('山','mountain'),('月亮','moon'),('雨','rain'),('老师','teacher'),('咖啡','coffee')]
    for zh,en in pairs:
        yield 'zh',f'“{zh}”用英语怎么说？',f'“{zh}”的英文是 {en}。','word'
        yield 'en',f'What does "{zh}" mean in English?',f'It means "{en}".','word'
def build():
    if (LOG/'pure/run.json').exists(): raise ValueError('Preserve SFT runs')
    rows=[]
    rejected=Counter()
    sets=DATA/'sets'
    guarded=set()
    protected=forbidden()
    for part in ('val','test'):
        for r in lines(sets/(part+'.jsonl')):
            guarded.update(norm(x) for x in r['turns'])
        for r in lines(OLD/'Data/sft'/f'{part}.jsonl'):
            guarded.update(norm(x) for t in r['turns'] for x in t)
    seen=set()
    def add(lang,src,ids,start,copies):
        q=norm(tok.decode(ids[:start]))
        a=norm(tok.decode(ids[start:]))
        if not q or not a or q in seen or q in guarded or (len(a)>=9 and a in guarded):
            rejected['overlap_or_empty']+=1
            return
        if any(u in q+a for u in protected):
            rejected['protected']+=1
            return
        if any(x in a for x in ['openassistant','openai','chatgpt','通义千问','qwen','asanalanguagemodel','as an ai'.replace(' ','')]):
            rejected['identity']+=1
            return
        if '\ufffd' in tok.decode(ids) or len(ids)>257:
            rejected['format']+=1
            return
        seen.add(q)
        rows.append(dict(lang=lang,src=src,ids=ids,start=start,copies=copies))
    for l,q,a,tag in authored():
        ids,start=encode_examples(tok,[(q,a)],256)
        add(l,tag,ids,start,7 if tag=='short' else 3)
    for r in lines(OLD/'Data/sft/train.jsonl'):
        src=r['source']
        weight={'written':8,'practice':1,'tatoeba':1,'everyday':1,'oasst':1}[src]
        add(r['lang'],'old_'+src,r['ids'],r['start'],weight)
    for r in lines(sets/'answer_train.jsonl'):
        add(r['lang'],r['src'],r['ids'],r['start'],1)
    with dest.open('w',encoding='utf8',newline='\n') as f:
        for r in rows: f.write(json.dumps(r,separators=(',',':'))+'\n')
    meta=dict(examples=len(rows),counts=Counter(r['src'] for r in rows),rejected=rejected,sha256=sha(dest),short=sha(DATA/'short.txt'),builder=sha(Path(__file__)))
    write(REP/'curriculum.json',meta)
    print(meta)
class SFT:
    def __init__(self,c):
        self.c=c
        meta=read(REP/'curriculum.json')
        assert sha(dest)==meta['sha256'] and meta['builder']==sha(Path(__file__))
        self.rows=list(lines(dest))
        self.orig={l:np.memmap(OLD/'Data/tokens'/f'{l}_train.bin',mode='r',dtype='<u2') for l in ('zh','en')}
        self.length=np.array([len(r['ids']) for r in self.rows])
        self.pool=np.repeat(np.arange(len(self.rows)),[r['copies'] for r in self.rows])
        self.epoch=-1
    def records(self,k):
        b=self.c['batch']
        n=len(self.pool)//b
        epoch,i=divmod(k,n)
        if self.epoch!=epoch:
            gen=np.random.default_rng([self.c['seed'],epoch,31])
            perm=gen.permutation(self.pool)[:n*b]
            sort=np.argsort((self.length[perm]-2)//24,kind='stable')
            self.order=gen.permutation(perm[sort].reshape(-1,b),axis=0)
            self.epoch=epoch
        gen=np.random.default_rng([self.c['seed'],k,101])
        idx=set(gen.permutation(b)[:self.c['replace_count']])
        batch=[]
        subtotal=0
        for j,index in enumerate(self.order[i]):
            r=self.rows[index]
            ids,start=r['ids'],r['start']
            if j in idx:
                stream=self.orig[r['lang']]
                p=int(gen.integers(0,len(stream)-len(ids)+1))
                ids=stream[p:p+len(ids)].tolist()
                subtotal+=len(ids)-start
            batch.append((ids,start))
        return batch,subtotal
    def batch(self,k):
        pairs,raw=self.records(k)
        x,y=make_batch(pairs,'cuda')
        return x,y,sum(len(a)-s for a,s in pairs),sum(len(a)-1 for a,s in pairs),raw
def compare():
    a,b=[SFT(read(CFG/(stage+'.json'))) for stage in ['pure','mix']]
    assert {k:v for k,v in a.c.items() if k not in ['name','replace_count']}=={k:v for k,v in b.c.items() if k not in ['name','replace_count']}
    targets=inputs=padded=replaced=0
    for k in range(a.c['steps']):
        x,zero=a.records(k)
        y,raw=b.records(k)
        assert [(len(i),s) for i,s in x]==[(len(i),s) for i,s in y] and zero==0
        assert sum(i!=j for i,j in zip(x,y))==8
        targets+=sum(len(i)-s for i,s in x)
        inputs+=sum(len(i)-1 for i,s in x)
        padded+=((max(len(i) for i,s in x)-2)//8+1)*8*len(x)
        replaced+=raw
    result=dict(steps=a.c['steps'],inputs=inputs,padded=padded,targets=targets,replace=replaced,proportion=replaced/targets)
    write(REP/'matched.json',result)
    print(result)
if __name__=='__main__':
    build()
    compare()
