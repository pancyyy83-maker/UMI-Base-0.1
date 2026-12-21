import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from mentions import c
def main():
    data={}
    for p in c['panels']:
        rows=list(lines(DATA/(p+'.jsonl')))
        heads={}
        for tag in ['fixed','prefix','lexical']+[a+'-'+str(s) for s in c['seeds'] for a in ['direction-gpt','direction-join','direction-local','direction-marginal','original-join','cut-direction','frozen/join']]:
            d=read(((REP if tag=='lexical' else LOG)/tag)/(p+'.json'))
            assert [row['label'] for row in rows]==d['y']
            heads[tag]=''.join(map(str,d['pred']))
        data[p]=dict(labels=''.join(str(r['label']) for r in rows),models=heads,
            samples=[r['text'].removesuffix(' =').split('\n') for r in rows])
    free={}
    for key in read(REP/'free.json')['results']:
        free[key]=[r['text'] for r in read(LOG/'free'/(key+'.json'))]
    js=json.dumps(dict(data=data,free=free),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    html=(P/'src/viewer.html').read_text(encoding='utf8').replace('__ARCHIVE__',js)
    (REP/'explore.html').write_text(html,encoding='utf8')
if __name__=='__main__': main()
