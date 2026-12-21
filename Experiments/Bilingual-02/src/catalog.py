from urllib.request import urlopen, Request
from pathlib import Path
import json, sys
from concurrent.futures import ThreadPoolExecutor
out=Path('Data/catalog')
out.mkdir(parents=True,exist_ok=True)
def info(repo):
    try:
        req=Request('https://huggingface.co/api/datasets/'+repo+'?blobs=true', headers={'User-Agent':'UMI-local-study/2.0'})
        data=json.load(urlopen(req,timeout=25))
        name=repo.replace('/','_')
        (out/(name+'.json')).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
        print(repo,data['sha'],data.get('cardData',{}).get('license'),[(r['rfilename'],r.get('size')) for r in data['siblings'][:40]],flush=True)
    except Exception as exc:
        print(repo,str(exc)[:150])
with ThreadPoolExecutor(4) as pool:
    list(pool.map(info,sys.argv[1:]))
