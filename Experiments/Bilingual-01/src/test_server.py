from pathlib import Path
import sys,threading,json
from urllib.request import Request,build_opener,ProxyHandler
from urllib.error import HTTPError
sys.path.insert(0,str(Path(__file__).resolve().parent))
from app import create_server
from inference import LocalModel,Conversation
from streams import ROOT


def test():
    lm=LocalModel(ROOT/'Models/pilot/best.pt','cpu')
    server=create_server(Conversation(lm),0)
    url='http://127.0.0.1:'+str(server.server_port)
    urlopen=build_opener(ProxyHandler({})).open
    threading.Thread(target=server.serve_forever,daemon=True).start()
    try:
        assert b'UMI' in urlopen(url).read()
        assert json.load(urlopen(url+'/api/info'))['context']==256
        data=dict(question='你好',history=[],limit=12,temperature=0)
        def post(d,origin=url):
            return urlopen(Request(url+'/api/chat',data=json.dumps(d).encode(),
                           headers={'Origin':origin,'Content-Type':'application/json'}), timeout=30)
        rows=[json.loads(line) for line in post(data)]
        assert rows[-1]['event']=='done' and len(rows[-1]['ids'])<=12
        for body,origin,expected in [(data,'http://example.org',403),(dict(data,limit=500),url,400),
                                     (dict(data,question='天'*300),url,400)]:
            try: post(body,origin)
            except HTTPError as e: assert e.code==expected
            else: raise AssertionError('expected request refusal')
        quit_request=Request(url+'/api/shutdown',data=b'{}',headers={'Origin':url,'Content-Type':'application/json'})
        assert json.load(urlopen(quit_request,timeout=5))['stopping']
        print('HTTP UI, streaming, length validation, origin isolation and shutdown OK')
    finally:
        server.shutdown()
        server.server_close()


if __name__=='__main__':
    test()
