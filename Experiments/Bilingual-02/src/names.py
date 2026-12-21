import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base import *
import random
from tokenizers import Tokenizer
tok=Tokenizer.from_file(str(DATA/'tokens/tokenizer.json'))
rng=random.Random(3651)
def candidates(lang):
    words=[]
    for i in range(8000):
        if lang=='zh':
            w=''.join(rng.sample('山月水蓝雪星安木秋新芳红兰日林河阳云龙明青东雨风冬春花岩川舟竹光天松海文石沙柳树空朝珍洋岸华霞晨和江白金美平银长森海北西叶南夜城清秋草夏风',3))
        else:
            w=''.join(rng.choice('bdklmnprstvz')+rng.choice('aeiou') for _ in range(3)).capitalize()
        if w not in words and len(tok.encode(w).ids)==3: words.append(w)
        if len(words)>=108: break
    return words
def main():
    pools={l:candidates(l) for l in ['zh','en']}
    print('candidate names',list(map(len,pools.values())))
    all_words=[n.casefold() for w in pools.values() for n in w]
    hits=set()
    def flush(texts):
        s='\n'.join(texts).casefold()
        for w in all_words:
            if w in s: hits.add(w)
    for l in ['zh','en']:
        buff=[]
        for r in lines(OLD/'Data/documents'/f'{l}_train.jsonl'):
            buff.append(r['text'])
            if len(buff)>10000:
                flush(buff)
                buff=[]
        flush(buff)
    for p in (DATA/'sets/train.jsonl',OLD/'Data/sft/train.jsonl',DATA/'sets/curriculum.jsonl'):
        buf=[]
        for r in lines(p):
            if 'turns' in r: buf.append(str(r['turns']))
            else: buf.append(tok.decode(r['ids']))
            if len(buf)>=8000:
                flush(buf)
                buf=[]
        flush(buf)
    ans={}
    for l in pools:
        remain=[w for w in pools[l] if w.casefold() not in hits]
        assert len(remain)>=64
        ans[l]=dict(known=remain[:32],novel=remain[32:64])
    ans['excluded']=sorted(hits)
    ans['checked']='casefolded contiguous literal against all old and new language training records, before relational adaptation'
    write(REP/'names.json',ans)
    print('excluded',len(hits),'known/novel per language: 32/32')
if __name__=='__main__': main()
