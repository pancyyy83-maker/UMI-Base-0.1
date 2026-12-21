import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base import *
from urllib.request import Request,build_opener,ProxyHandler
url='http://127.0.0.1:8766/'
conn=build_opener(ProxyHandler({}))
def get(req):
    with conn.open(req,timeout=20) as response:
        assert response.status==200
        return response.read()
info=json.loads(get(url+'api/info'))
assert info['app']=='UMI-Bilingual-02' and info['stage']==read(REP/'serving.json')['selected']
assert b'UMI 02' in get(url) and b'api/chat' in get(url+'chat.js') and len(get(url+'style.css'))>100
all_replies=[]
for dialogue in [['你好，我叫白露。','我叫什么名字？'],['Hello, my name is Hazel.','What is my name?'],['你能用一句话介绍一下自己吗？'],['What is a square?']]:
    history=[]
    for q in dialogue:
        req=Request(url+'api/chat',data=json.dumps(dict(history=history,question=q,temperature=.50,limit=72)).encode(),headers={'Content-Type':'application/json','Origin':url[:-1]})
        rows=[json.loads(x) for x in get(req).splitlines()]
        assert rows[-1]['event']=='done'
        print(q,rows[-1]['text'])
        history.append([q,rows[-1]['text']])
        all_replies.append(dict(q=q,**rows[-1]))
out=REP/'web-test.json'
if out.exists(): out=REP/'web-recheck.json'
write(out,dict(service=info,temperature=.50,responses=all_replies))
