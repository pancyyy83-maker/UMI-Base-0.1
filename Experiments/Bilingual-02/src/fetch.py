"""Only pinned text tables, read using parquet. Never import any downloaded code."""
import sys,json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0,str(Path('../Bilingual-01/src').resolve()))
import download
download.RAW=Path('Data/raw')
download.RAW.mkdir(parents=True,exist_ok=True)
out=Path('configs/sources.json')
out.parent.mkdir(exist_ok=True)
sources={}
for repo, files in {
    'opencsg/smoltalk-chinese': ['everyday','information-seeking','advice-seeking','creative-writing','math'],
    'openai/gsm8k':['main/train-00000-of-00001'],
    'HuggingFaceTB/smol-smoltalk':['data/train-00000-of-00004'],
    'roneneldan/TinyStories':['data/train-00000-of-00004-2d5a1467fff1081b']}.items():
    d=json.loads((Path('Data/catalog')/(repo.replace('/','_')+'.json')).read_bytes())
    for f in files:
        name=f+'.parquet'
        meta=next(r for r in d['siblings'] if r['rfilename']==name)
        key=(f if '/' not in f else repo.split('/')[1])+'.parquet'
        sources[key]=[repo,d['sha'],name,meta['size'],meta['lfs']['sha256']]
if out.exists():
    assert json.loads(out.read_bytes())==sources
else:
    out.write_text(json.dumps(sources,indent=2))
with ThreadPoolExecutor(3) as pool:
    list(pool.map(download.fetch,sources.items()))
