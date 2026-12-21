"""Group- and template-filtered bilingual partitions."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base import *
from collections import Counter
import pyarrow.parquet as pq
out=DATA/'sets'
out.mkdir(exist_ok=True)
bad=re.compile(r'\ufffd|[\x00-\x08\x0b-\x1f]|Ã.|â€|锟斤拷|<\||<[^>]+>|https?://|www\.|[\w.-]+@[\w.-]+\.|\x60{3}|#{4,}|(.)\1{6}|[\uE000-\uF8FF]|as an ai language model|openassistant|chatgpt|openai|通义千问|作为一个人工智能语言模型|无法回答这个问题|language model trained',re.I)
def tidy(s):
    return re.sub(r'[ \t]+',' ',unicodedata.normalize('NFC',s.replace('**','').replace('\r','').strip()))
def whole(row,src):
    if src=='TinyStories': return [tidy(row['text'])]
    if src=='gsm8k':
        return [tidy(row['question']),tidy(re.sub(r'<<.*?>>','',row['answer']).replace('#### ','Answer: '))]
    if src=='smol-smoltalk' and row['source']!='smol-magpie-ultra-short': return []
    if row.get('score',4)<4: return []
    msgs=row.get('conversations',row.get('messages',[]))
    if any(m['role']!=('user','assistant')[i%2] for i,m in enumerate(msgs)) or len(msgs)%2: return []
    return [tidy(m['content']) for m in msgs]
def chunks(s):
    return {key(s[i:i+56]) for i in [0,len(s)//2-28,len(s)-56,*range(56,len(s)-56,56)]} if len(s)>=56 else set()
def main():
    if (LOG/'continue/run.json').exists(): raise ValueError('Preserve run')
    assert sha(CFG/'sources.json')==read(REP/'frozen.json')['sources.json']
    prefixes=Counter()
    seen=set()
    held=forbidden()
    assert len(set(held))==len(held)
    for part in ('val','test','train'):
        def protect(s):
            n=norm(s)
            seen.add(key(n))
            if part!='train': seen.update(chunks(n))
        for r in lines(OLD/'Data/sft'/f'{part}.jsonl'):
            for pair in r['turns']:
                for s in pair: protect(s)
        for lang in ('zh','en'):
            for r in lines(OLD/'Data/documents'/f'{lang}_{part}.jsonl'):
                for s in r['text'].splitlines(): protect(s)
    print('Old material indexed',len(seen))
    files={s:(out/(s+'.jsonl')).open('w',encoding='utf8',newline='\n') for s in ('train','val','test')}
    report={}
    for name,meta in read(CFG/'sources.json').items():
        path=DATA/'raw'/name
        src=path.stem
        lang='en' if src in ('gsm8k','smol-smoltalk','TinyStories') else 'zh'
        if sha(path)!=meta[4]: raise ValueError(name)
        st=Counter()
        report[src]=st
        limit={'TinyStories':38000,'smol-smoltalk':45000}.get(src,30000)
        for batch in pq.ParquetFile(str(path)).iter_batches(1000):
            for row in batch.to_pylist():
                if st['kept']>=limit: break
                st['input']+=1
                turns=whole(row,src)
                if not turns or any(not s for s in turns):
                    st['score_or_source']+=1
                    continue
                full='\n'.join(turns)
                if len(full)<36 or len(full)>(3600 if lang=='zh' else 4100) or bad.search(full) or full.count('\\')>6 or full.count('*')>16 or full.count('\n')>65:
                    st['format']+=1
                    continue
                if len(re.findall('[\u3400-\u9fff]' if lang=='zh' else '[A-Za-z]',full))<len(full)*(.49 if lang=='zh' else .61):
                    st['language']+=1
                    continue
                if src=='creative-writing' and not re.search('故事|叙述|小说|童话|讲述|经历|片段|描写|寓言|场景',turns[0]):
                    st['genre']+=1
                    continue
                strings=[norm(s) for s in turns]
                ns=''.join(strings)
                if any(w in ns for w in held):
                    st['prompt_overlap']+=1
                    continue
                first=re.sub(r'\d+','0',strings[0])
                if len(first)<4 or len(set(ns[i:i+8] for i in range(0,len(ns)-7,4))) < .19*len(ns):
                    st['repetitive']+=1
                    continue
                group=key(first)
                keys={group,key(ns),*(key(s) for s in strings if len(s)>=9)}
                for s in strings: keys.update(chunks(s))
                if not seen.isdisjoint(keys):
                    st['duplicate']+=1
                    continue
                prefix=first[:22]
                if prefixes[prefix]>=18:
                    st['template']+=1
                    continue
                h=int(group[:8],16)%1000
                split='val' if h<18 else 'test' if h<36 else 'train'
                seen.update(keys)
                prefixes[prefix]+=1
                st[split]+=1
                st['kept']+=1
                doc=dict(src=src,lang=lang,index=st['input']-1,group=group,turns=turns)
                files[split].write(json.dumps(doc,ensure_ascii=False,separators=(',',':'))+'\n')
            if st['kept']>=limit: break
        print(src,dict(st),flush=True)
        assert st['kept']>100
    for f in files.values(): f.close()
    write(REP/'cleaning.json',report)
if __name__=='__main__': main()
