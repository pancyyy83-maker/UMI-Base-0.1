import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base import *
from collections import Counter,defaultdict
import numpy as np
from tokenizers import Tokenizer
from itertools import islice
from dialog import encode_examples
from clean import chunks
tab=DATA/'sets'
target=DATA/'tokens'
target.mkdir(exist_ok=True)
tok=Tokenizer.from_file(str(OLD/'Data/tokens/tokenizer.json'))
def main():
    assert not (LOG/'continue/run.json').exists()
    shutil.copyfile(OLD/'Data/tokens/tokenizer.json',target/'tokenizer.json')
    kept=Counter()
    groups=set()
    former=set()
    protect=forbidden()
    for part in ['test','val','train']:
        hashes=set()
        buf=defaultdict(bytearray)
        rng=np.random.default_rng(616)
        rows=list(lines(tab/(part+'.jsonl')))
        rng.shuffle(rows)
        with (tab/('answer_'+part+'.jsonl')).open('w',encoding='utf8',newline='\n') as fout:
            for offset in range(0,len(rows),512):
                batch=rows[offset:offset+512]
                flat=[s for r in batch for s in r['turns']]
                ids=iter(tok.encode_batch(flat,add_special_tokens=False))
                for r in batch:
                    lang,src,turns,g=r['lang'],r['src'],r['turns'],r['group']
                    assert g not in groups
                    groups.add(g)
                    ns=[norm(s) for s in turns]
                    total=''.join(ns)
                    assert not any(w in total for w in protect)
                    stamps={key(total),*(key(s) for s in ns if len(s)>=9)}
                    for n in ns: stamps.update(chunks(n))
                    assert former.isdisjoint(stamps)
                    if part!='train': hashes.update(stamps)
                    enc=[next(ids).ids for s in turns]
                    if len(turns)==1:
                        raw=enc[0]+[1]
                    else:
                        raw=[]
                        for j,a in enumerate(enc): raw.extend([2+j%2,*a,1])
                        if part!='train' or int(g[-4:],16)%4==0:
                            count=0
                            for j in range(1,len(enc),2):
                                ex=[2,*enc[j-1],1,3,*enc[j],1]
                                if len(ex)>257 or len(enc[j])<3: continue
                                k=j-2
                                while k>0:
                                    prefix=[2,*enc[k-1],1,3,*enc[k],1]
                                    if len(prefix)+len(ex)>257: break
                                    ex=prefix+ex
                                    k-=2
                                count+=1
                                line=dict(lang=lang,src=src,ids=ex,start=len(ex)-1-len(enc[j]),group=g)
                                fout.write(json.dumps(line,separators=(',',':'))+'\n')
                                kept['answers/'+part+'/'+src]+=1
                            if part=='train' and count: continue
                    data=lang+'_'+(src if part=='train' else part)
                    kept['tokens/'+data]+=len(raw)
                    buf[data].extend(np.asarray(raw,dtype='<u2').tobytes())
        former.update(hashes)
        for name,b in buf.items():
            (target/f'{name}.bin').write_bytes(b)
        print(part,len(rows),len(groups),{n:len(b)//2 for n,b in buf.items()})
    manifest=dict(counts=kept,groups=len(groups),overlapping_groups=0,overlapping_checked_turns_and_chunks=0,heldout_hits=0,
        files={str(p.relative_to(P).as_posix()):sha(p) for p in [*target.glob('*'),*tab.glob('*.jsonl'),CFG/'sources.json',REP/'frozen.json',P/'src/clean.py',P/'src/encode.py']})
    write(REP/'data.json',manifest)
if __name__=='__main__': main()
