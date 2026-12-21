import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base5 import *
"""Exercise the actual local chat server on ephemeral loopback, with no external network."""
from base import norm
from urllib.request import Request,build_opener,ProxyHandler
from threading import Thread
import app,inference
def test_streams():
    for lang in ('zh','en'):
        yield '01/documents/'+lang,(x['text'] for x in lines(ONE/'Data'/'documents'/(lang+'_train.jsonl')))
    yield '01/sft',(' '.join(q for pair in x['turns'] for q in pair) for x in lines(ONE/'Data/sft/train.jsonl'))
    yield '01/lessons',(ONE/'Data/lessons.tsv').read_text(encoding='utf8').splitlines()
    yield '02/train',(' '.join(x['turns']) for x in lines(TWO/'Data/sets/train.jsonl'))
    for src in ['answer_train','curriculum']:
        yield '02/'+src,(tok.decode(x['ids']) for x in lines(TWO/'Data/sets'/(src+'.jsonl')))
    yield '02/short',(TWO/'Data/short.txt').read_text(encoding='utf8').splitlines()
def scan(q):
    checks=[norm(x) for g in q for x in g]
    rec={}
    for k,src in test_streams():
        hits=set();n=0
        for raw in src:
            s=norm(raw);n+=1
            hits.update(j for j,needle in enumerate(checks) if needle in s)
        rec[k]=dict(records=n,hits=sorted(hits))
        print(k,n,sorted(hits),flush=True)
    return rec
def run(model,groups):
    path=TWO/'Models'/model/'best.pt'
    assert sha(path)==read(TWO/'Reports'/('serving.json' if model=='short' else 'selection.json'))['sha']
    app.NAME='UMI-Bilingual-02';app.WEB=TWO/'web'
    inference.ROOT=TWO;inference.TOKEN_DIR=TWO/'Data/tokens'
    engine=inference.LocalModel(path,'cuda')
    urlopen=build_opener(ProxyHandler({})).open
    records=[]
    with app.create_server(inference.Conversation(engine),0) as server:
        url=f'http://127.0.0.1:{server.server_port}'
        thr=Thread(target=server.serve_forever,daemon=True)
        thr.start()
        try:
            for route in ['/','/style.css','/chat.js']:
                with urlopen(url+route,timeout=10) as r:assert r.status==200 and r.read()
            with urlopen(url+'/api/info',timeout=10) as r:info=json.load(r)
            assert info['parameters']==31605760 and info['stage']==model
            for i,g in enumerate(groups):
                history=[]
                for j,q in enumerate(g):
                    body=json.dumps(dict(question=q,history=history,temperature=0,limit=48)).encode('utf8')
                    req=Request(url+'/api/chat',data=body,headers={'Content-Type':'application/json','Origin':url})
                    with urlopen(req,timeout=30) as r:output=[json.loads(v) for v in r if v.strip()]
                    z=output[-1]
                    assert z['event']=='done' and z['previous_turns']==j
                    if len(output)>1:assert output[-2]['text']==z['text']
                    hist=z['text']
                    history.append([q,hist])
                    ids=z['ids'];words=[tuple(ids[v:v+4]) for v in range(len(ids)-3)]
                    records.append(dict(group=i,turn=j,question=q,**z,repeat4=1-len(set(words))/len(words) if words else 0.))
        finally:
            server.shutdown()
            thr.join(10)
    return dict(records=records,info=info,checkpoint=sha(path))
def main():
    q=read(C/'chat.json')
    checks=scan(q)
    data={a:run(a,q) for a in ['mix','short']}
    report=dict(code=sha(Path(__file__)),questions=sha(C/'chat.json'),checks=checks,models=data)
    write(R/'chat.json',report)
    notes=['# 不经过关系提取的对话实测','','用 02 的本地聊天服务、同一套页面和消息格式，分别加载 mix 和 short。温度为零，每题最多 48 个新词元。每组单独开始，第二轮带上模型自己的前一轮回答。以下为逐条实测，只观察现有能力。两套权重均早于 05。','',
        '只在本机回环地址临时启动。自动核对首页、脚本、样式、服务信息、流式回答和历史轮数，测试结束后关闭。没有浏览器画面或人工交互测试。','',
        '逐条扫描两个项目的训练文档、问答、课程和短答材料，按 NFKC、大小写与标点空白归一后检查整句是否为子串。有命中的问题序号从 1 起算，结果为 '+str(sorted({j+1 for v in checks.values() for j in v['hits']}))+'。这不排除近义模板、局部重叠或记住常见答案。[扫描明细、原始输出和词元](chat.json)','']
    for a,m in data.items():
        z=m['records']
        notes.append(a+' 自行结束 '+str(sum(t['stopped_on_end'] for t in z))+'/'+str(len(z))+'，平均重复四词元比例 '+f"{np.mean([t['repeat4'] for t in z]):.2%}"+'。不足四个词元按零计，短而错误的回答同样可能没有重复。')
        notes.append('')
    for i,(x,y) in enumerate(zip(data['mix']['records'],data['short']['records'],strict=True)):
        assert x['question']==y['question']
        notes+=['## '+str(i+1)+'　'+x['question'],'','mix 生成','',*['> '+v for v in (x['text'] or '〈空〉').splitlines()],'','short 生成','',*['> '+v for v in (y['text'] or '〈空〉').splitlines()],'']
    (R/'chat.md').write_text('\n'.join(notes)+'\n',encoding='utf8')
    print('chat ok',flush=True)
if __name__=='__main__':main()
