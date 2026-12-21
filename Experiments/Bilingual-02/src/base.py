from pathlib import Path
import hashlib,sys,os,json,re,unicodedata,shutil
P=Path(__file__).resolve().parents[1]
OLD=P.parent/'Bilingual-01'
DATA=P/'Data'
CFG=P/'configs'
REP=P/'Reports'
LOG=P/'Logs'
MOD=P/'Models'
for path in (DATA,CFG,REP,LOG,MOD):
    path.mkdir(exist_ok=True)
sys.path.extend([str(OLD/'.deps'),str(OLD/'src')])
os.environ['RAYON_NUM_THREADS']='6'
def read(path):
    return json.loads(Path(path).read_bytes())
def write(path,obj):
    path=Path(path)
    tmp=path.with_suffix('.pending')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    tmp.replace(path)
def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def key(s):
    return hashlib.blake2b(s.encode(),digest_size=16).hexdigest()
def norm(s):
    return re.sub(r'[\W_]+','',unicodedata.normalize('NFKC',s).casefold())
def lines(path):
    with Path(path).open(encoding='utf8') as f:
        for s in f:
            if s.strip(): yield json.loads(s)
def append(path,row):
    with path.open('a',encoding='utf8') as f:
        f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
def questions(which):
    return [s.strip().split('|') for s in (CFG/f'{which}.txt').read_text(encoding='utf8').splitlines() if s.strip()]
def forbidden():
    return [norm(q) for n in ['dev','heldout'] for a in questions(n) for q in a[2].split('~')]
def check_snapshot():
    paths=[p for sub in ('Models','Logs/pretrain','Logs/pilot','Logs/sft','src','configs','Reports','Data/sft','Data/tokens','Data/documents') for p in (OLD/sub).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    return {p.relative_to(OLD).as_posix():sha(p) for p in sorted(paths)}
if __name__=='__main__':
    orig=REP/'before.json'
    snap=check_snapshot()
    if orig.exists():
        assert read(orig)==snap
    else: write(orig,snap)
    print('Old experiment fingerprint',len(snap))
    assert sha(OLD/'Models/pretrain/best.pt')=='8355da7535f501f1d0fd3a2ea41850d63a05c912183b75fa64791fa32fb4dd75'
    assert sha(OLD/'Data/tokens/tokenizer.json')=='bb74a042197f14076e47d049ca2e47dbef231e7ba3066a3c648266643da8faa8'
    check=re.compile('|'.join(map(re.escape,forbidden())))
    doc_count=0
    for sub in ('documents','sft'):
        for record in lines(OLD/'Data'/sub/'train.jsonl') if sub=='sft' else (r for l in ('zh','en') for r in lines(OLD/'Data'/sub/f'{l}_train.jsonl')):
            s=record['text'] if sub!='sft' else '\n'.join(t for pair in record['turns'] for t in pair)
            k=check.search(norm(s))
            if k: raise ValueError(('overlap',k.group()))
            doc_count+=1
    print('Dev and held-out questions clear in',doc_count,'prior training records')
    freeze={p.name:sha(p) for p in [CFG/'protocol.md',CFG/'dev.txt',CFG/'heldout.txt',CFG/'sources.json']}
    freeze.update(originals=sha(orig),checked=doc_count)
    if (REP/'frozen.json').exists(): assert freeze==read(REP/'frozen.json')
    else: write(REP/'frozen.json',freeze)
