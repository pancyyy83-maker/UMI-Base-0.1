"""Make conversational and translation examples. Retain all provenance, mask each answer separately."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'),str(ROOT/'.deps')]
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import random
import re
import unicodedata
import zipfile
from opencc import OpenCC
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from dialog import encode_examples
from lessons import anchors,practice
from sft_data import DIR, split_key
from streams import read_json,write_json,sha256

RAW = ROOT/'Data/raw'
TOKEN = ROOT/'Data/tokens/tokenizer.json'
CC = OpenCC('t2s')


def norm(s):
    return re.sub(r'[\W_]+','',unicodedata.normalize('NFKC',s).casefold())


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def cleanup(s,lang):
    text = unicodedata.normalize('NFC',s).strip()
    return CC.convert(text) if lang=='zh' else text


def acceptable(row):
    labels = row.get('labels') or {}
    bad = ('spam','pii','not_appropriate','hate_speech','sexual_content','toxicity','lang_mismatch','violence')
    return (row['lang'] in ('zh','en') and row.get('review_result') is True
            and not row.get('deleted') and not row.get('synthetic')
            and all(labels.get(k,{}).get('value',0)<0.3 for k in bad))


def open_assistant():
    with gzip.open(RAW/'oasst.jsonl.gz') as src:
        index = {}
        for line in src:
            row = json.loads(line)
            if acceptable(row):
                index[row['message_id']] = row
    for row in index.values():
        if row['role'] != 'assistant':
            continue
        lang = row['lang']
        if lang=='en' and row.get('rank') not in (None,0):
            continue
        if (row.get('labels') or {}).get('quality',{}).get('value',0)<0.55:
            continue
        path = []
        node = row
        while node is not None and len(path)<6 and node['lang']==lang:
            path.append(cleanup(node['text'],lang))
            node = index.get(node.get('parent_id'))
        if len(path)<2 or len(path)%2:
            continue
        path.reverse()
        turns = list(zip(path[::2],path[1::2]))
        yield 'oasst',lang,turns,row['message_tree_id'],row['message_id'],(5 if lang=='zh' else 2)


def everyday():
    yield from read_everyday(False)
    yield from read_everyday(True)


def read_everyday(evaluation):
    for lang in ('zh','en'):
        prefix = 'everyday-eval' if evaluation else 'everyday'
        table = pq.ParquetFile(str(RAW/f'{prefix}-{lang}.parquet'))
        for idx,record in enumerate(table.read().to_pylist()):
            rows = record['messages']
            if any(row['role']!=('user','assistant')[j%2] for j,row in enumerate(rows)):
                continue
            turns = [(cleanup(q['content'],lang),cleanup(a['content'],lang)) for q,a in zip(rows[::2],rows[1::2])]
            # The two aligned 119-conversation holdouts share the same split by row index.
            if len(turns)>1 and len(norm(turns[0][0]))<18:
                turns = turns[1:]
            for j in range(len(turns)):
                yield 'everyday',lang,turns[:j+1],f'{prefix}/{idx}',str(j),1


def translations():
    # Connect all translations sharing either sentence before assigning train, validation and test.
    roots = {}
    def root(k):
        p = roots.setdefault(k,k)
        while p!=roots[p]:
            p=roots[p]
        roots[k]=p
        return p
    with zipfile.ZipFile(RAW/'cmn-eng.zip') as archive:
        rows = archive.read('cmn.txt').decode('utf8').splitlines()
    pairs=[]
    for i,line in enumerate(rows):
        en,zh,by = line.split('\t')
        if 'CC-BY 2.0' not in by:
            raise ValueError('Missing sentence attribution')
        zh = cleanup(zh,'zh')
        if not (3<=len(zh)<=36 and 3<=len(en)<=110):
            continue
        a,b = 'zh/'+norm(zh),'en/'+norm(en)
        roots[root(b)] = root(a)
        pairs.append((i,en,zh,a))
    rng = random.Random(923)
    rng.shuffle(pairs)
    for i,en,zh,a in pairs[:6200]:
        group = digest(root(a))
        qzh = rng.choice(['翻译成中文：','请翻译成中文：','Translate into Chinese: '])+en
        qen = rng.choice(['翻译成英文：','请翻译成英语：','Translate into English: '])+zh
        yield 'tatoeba','zh',[(qzh,zh)],group,str(i+1),1
        yield 'tatoeba','en',[(qen,en)],group,str(i+1),1


def staged_lessons():
    for name, rows, copies in [('written',anchors(),9), ('practice',practice(),1)]:
        for i,(lang,turns) in enumerate(rows):
            if name=='practice' and (len(turns)>1 or '我叫' in turns[0][0] or 'my name' in turns[0][0].lower()):
                repeat = 3
            else:
                repeat = copies
            yield name,lang,turns,str(i),str(i),repeat


def main():
    DIR.mkdir(parents=True,exist_ok=True)
    tokenizer = Tokenizer.from_file(str(TOKEN))
    sources = read_json(ROOT/'configs/sources.json')
    paths = [RAW/k for k in sources if k not in ('en.parquet','zh.parquet')]
    for file in paths:
        if sha256(file)!=sources[file.name][-1]:
            raise ValueError(f'Wrong source data: {file.name}')
    paths.extend([ROOT/'Data/lessons.tsv',ROOT/'src/lessons.py',ROOT/'src/make_sft.py',ROOT/'src/dialog.py',
                  ROOT/'src/sft_data.py', ROOT/'configs/dialogue_eval.json'])
    report = dict(tokenizer_sha256=sha256(TOKEN),inputs={p.relative_to(ROOT).as_posix():sha256(p) for p in paths},splits={})
    output = defaultdict(list)
    skipped = Counter()
    prompt_split = {}
    unique = set()
    for source_fn in (staged_lessons, everyday, open_assistant, translations):
        for src,lang,turns,group,ref,copies in source_fn():
            part = split_key(src+'/'+group) if src in ('oasst','tatoeba') else 'train'
            if src == 'everyday' and group.startswith('everyday-eval/'):
                part = 'val' if int(group.split('/')[-1])%2==0 else 'test'
            if not all(q and a and '<|' not in q+a for q,a in turns):
                skipped['empty_or_control']+=1
                continue
            try:
                ids,start = encode_examples(tokenizer,turns,256)
            except ValueError:
                skipped['over_context']+=1
                continue
            prompt = digest(json.dumps(ids[:start]))
            final_query = 'query/' + norm(turns[-1][0])
            if any(k in prompt_split and prompt_split[k]!=part for k in (prompt,final_query)):
                skipped['overlap']+=1
                continue
            key = digest(json.dumps(ids))
            if key in unique:
                skipped['duplicate']+=1
                continue
            prompt_split[prompt]=part
            prompt_split[final_query]=part
            unique.add(key)
            output[part].append(dict(source=src,group=group,ref=ref,lang=lang,turns=turns,ids=ids,
                                     start=start,copies=copies if part=='train' else 1))
    for part in ('train','val','test'):
        rows=output[part]
        random.Random(7219).shuffle(rows)
        file=DIR/f'{part}.jsonl'
        with file.open('w',encoding='utf8',newline='\n') as stream:
            for row in rows:
                stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
        data = dict(sha256=sha256(file),examples=len(rows),presentations=sum(r['copies'] for r in rows),
                    answer_tokens=sum((len(r['ids'])-r['start'])*r['copies'] for r in rows),
                    sources=dict(Counter(r['source']+'/'+r['lang'] for r in rows)))
        report['splits'][part]=data
        print(part, data)
    report['removed']=dict(skipped)
    print('removed',skipped)
    write_json(DIR/'manifest.json',report)


if __name__=='__main__':
    main()
