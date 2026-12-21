"""Build local, attribution-preserving Wikimedia splits and fit a byte BPE on train only."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'.deps'))
os.environ.setdefault("RAYON_NUM_THREADS", "6")
import numpy as np
import pyarrow.parquet as pq
from opencc import OpenCC
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders, Regex

DATA = ROOT/'Data'
DOCS = DATA/'documents'
TOK = DATA/'tokens'
SPECIAL = ['<|pad|>', '<|end|>', '<|user|>', '<|assistant|>', '<|system|>']
STOP = {'references','other websites','external links','related pages','see also','sources','notes',
        '参考资料','参考文献','参见','參見','參考文獻','外部链接','外部連結','參考資料','註釋','注释'}
SPACE = re.compile(r'\s+')
HAN = re.compile('[\u3400-\u9fff]')
CONTROL = re.compile(r'[\x00-\x08\x0b-\x1f]')
MARKUP = re.compile(r'https?://|<\||\{\{|\}\}|\[\[|[|]{2}|-{[^}]*}-')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def write(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
    tmp.replace(path)


def split_id(key):
    n = int(hashlib.sha256(key.encode()).hexdigest()[:8],16)%1000
    return 'val' if n < 6 else ('test' if n < 12 else 'train')


def clean(text, lang):
    cap = 2200 if lang == 'zh' else 5200
    minimum = 16 if lang == 'zh' else 45
    total = 0
    paragraphs = []
    for line in text.splitlines():
        line = line.strip()
        if len(line) < 22 and line.lower() in STOP:
            break
        if len(line) < minimum or MARKUP.search(line):
            continue
        if lang == 'zh' and '。' not in line and '？' not in line and '！' not in line:
            continue
        if lang == 'en' and '.' not in line and '?' not in line and '!' not in line:
            continue
        line = SPACE.sub(' ', CONTROL.sub('', line))
        if len(line) > cap:
            cut = line.rfind('。' if lang == 'zh' else '. ',0,cap)
            line = line[:cut+1] if cut > cap//2 else line[:cap]
        if total and total+len(line) > cap:
            break
        total += len(line)
        paragraphs.append(line)
        if total >= cap:
            break
    return unicodedata.normalize('NFC','\n'.join(paragraphs))


def extract(lang):
    converter = OpenCC('t2s') if lang == "zh" else None
    path = DATA/'raw'/f'{lang}.parquet'
    source = json.loads((ROOT/'configs/sources.json').read_bytes())[path.name]
    if digest(path) != source[-1]:
        raise ValueError(f"Unexpected source file {path.name}")
    doc_seen, para_seen = set(), set()
    stats = Counter()
    outputs = {part: (DOCS/f'{lang}_{part}.jsonl').open('w',encoding='utf8',newline='\n')
               for part in ('train','val','test')}
    budget = 72_000_000 if lang=='zh' else 195_000_000
    try:
        parquet = pq.ParquetFile(str(path))
        for batch in parquet.iter_batches(1000,columns=['id','title','text','url']):
            for row in batch.to_pylist():
                if stats['train_chars'] >= budget:
                    break
                raw = clean(row['text'], lang)
                if len(raw) < (100 if lang=='zh' else 200):
                    continue
                if converter:
                    if len(HAN.findall(raw[:300])) < min(300,len(raw))*0.45:
                        continue
                    raw = converter.convert(raw)
                lines = []
                for line in raw.splitlines():
                    stamp = hashlib.blake2b(line.casefold().encode(),digest_size=16).digest()
                    if stamp not in para_seen:
                        lines.append(line)
                        para_seen.add(stamp)
                    else:
                        stats['duplicate_paragraphs'] += 1
                text = '\n'.join(lines)
                if len(text) < (100 if lang=='zh' else 200):
                    continue
                key = lang + '/' + row['id']
                if key in doc_seen:
                    raise ValueError("Repeated article id")
                doc_seen.add(key)
                part = split_id(key)
                obj = {k:row[k] for k in ('id','title','url')}
                obj['text'] = text
                outputs[part].write(json.dumps(obj,ensure_ascii=False)+'\n')
                stats[part+'_chars'] += len(text)
                stats[part+'_docs'] += 1
            if stats['train_chars'] >= budget:
                break
    finally:
        for stream in outputs.values():
            stream.close()
    print(lang, dict(stats),flush=True)
    write(DOCS/f'{lang}.json',dict(stats))


def texts(path):
    with path.open(encoding='utf8') as src:
        for line in src:
            yield json.loads(line)['text']


def fitting_text():
    for lang, target in [('zh',4_000_000), ('en',13_000_000)]:
        count = 0
        for doc in itertools.islice(texts(DOCS/f'{lang}_train.jsonl'),0,None,6):
            yield doc
            count += len(doc)
            if count >= target:
                break


def train_tokenizer(iterator):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(r'\p{Han}'), behavior='isolated'),
        pre_tokenizers.ByteLevel(add_prefix_space=False)
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=12288, min_frequency=3, show_progress=False,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  special_tokens=SPECIAL)
    tok.train_from_iterator(iterator, trainer)
    return tok


def encode(tok, part):
    src = DOCS/(part+'.jsonl')
    out = TOK/(part+'.bin')
    temp = out.with_suffix('.partial')
    eos = tok.token_to_id(SPECIAL[1])
    docs = texts(src)
    count = 0
    with temp.open('wb') as f:
        while chunk := list(itertools.islice(docs,192)):
            for item in tok.encode_batch_fast(chunk,add_special_tokens=False):
                tokens = item.ids
                tokens.append(eos)
                f.write(np.asarray(tokens,dtype='<u2').tobytes())
                count += len(tokens)
    temp.replace(out)
    print(part,count,flush=True)
    return dict(tokens=count,sha256=digest(out),documents_sha256=digest(src))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--from-docs',action='store_true')
    args = cli.parse_args()
    DOCS.mkdir(exist_ok=True, parents=True)
    TOK.mkdir(exist_ok=True, parents=True)
    if not args.from_docs:
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(extract,('en','zh')))
    tokenizer = train_tokenizer(fitting_text())
    assert tokenizer.get_vocab_size() == 12288
    tokenizer.save(str(TOK/'tokenizer.json'))
    test = "我今天读了一本书。This is a bilingual test! 😊"
    assert tokenizer.decode(tokenizer.encode(test).ids)==test
    manifest = dict(tokenizer_sha256=digest(TOK/'tokenizer.json'),special=SPECIAL,vocab_size=12288)
    print('BPE trained',manifest['tokenizer_sha256'], flush=True)
    for part in ('zh_val','en_val','zh_test','en_test','en_train','zh_train'):
        manifest[part] = encode(tokenizer,part)
    write(TOK/'manifest.json',manifest)


if __name__ == '__main__':
    main()
