"""Offline chat page served only on loopback. No conversation persistence."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import build_opener, ProxyHandler
import argparse
import json
import secrets
import sys
import threading
import webbrowser
sys.path.insert(0,str(Path(__file__).resolve().parent))
from dialog import prompt_ids
from inference import LocalModel,Conversation
from streams import ROOT

WEB=ROOT/'web'
FILES={'/':('index.html','text/html'),'/style.css':('style.css','text/css'),'/chat.js':('chat.js','text/javascript')}
NAME='UMI-Bilingual-01'


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def allowed(self):
        authority = f'127.0.0.1:{self.server.server_port}'
        origin = self.headers.get('Origin')
        return self.headers.get('Host')==authority and (origin is None or origin=='http://'+authority)

    def respond(self,status,mime='application/json',body=None):
        self.send_response(status)
        self.send_header('Content-Type',mime+'; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy',"default-src 'self'; connect-src 'self'; img-src data: 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
        if body is not None:
            self.send_header('Content-Length',str(len(body)))
        self.end_headers()
        if body is not None:
            self.wfile.write(body)

    def answer(self,data,status=200):
        self.respond(status,body=json.dumps(data,ensure_ascii=False).encode('utf8'))

    def do_GET(self):
        if not self.allowed():
            return self.answer({'error':'仅接受本机请求。'},403)
        if self.path=='/api/info':
            engine=self.server.chat.engine
            return self.answer(dict(app=NAME,parameters=engine.parameters,context=engine.context,
                                    device=engine.device_name,stage=engine.phase,step=engine.step))
        if self.path not in FILES:
            return self.answer({'error':'找不到页面。'},404)
        file,mime=FILES[self.path]
        self.respond(200,mime,(WEB/file).read_bytes())

    def do_POST(self):
        if not self.allowed() or self.headers.get_content_type()!='application/json':
            return self.answer({'error':'仅接受本机 JSON 请求。'},403)
        if self.path=='/api/shutdown' and self.headers.get('Origin'):
            if self.server.access.locked():
                return self.answer({'error':'请先停止生成。'},409)
            self.answer({'stopping':True})
            self.server.shutdown()
            return
        if self.path!='/api/chat':
            return self.answer({'error':'找不到接口。'},404)
        chat=self.server.chat
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=65536:
                raise ValueError('消息过长，请开始新对话。')
            data=json.loads(self.rfile.read(size))
            q=data['question']
            history=data.get('history',[])
            limit=data.get('limit',72)
            temp=data.get('temperature',0.65)
            if not isinstance(q,str) or not isinstance(history,list) or len(history)>16:
                raise ValueError('消息格式不正确。')
            if any(not isinstance(p,list) or len(p)!=2 or not all(isinstance(v,str) for v in p) for p in history):
                raise ValueError('历史消息格式不正确。')
            if type(limit) is not int or not 1<=limit<=144 or type(temp) not in (int,float) or not 0<=temp<=1.2:
                raise ValueError('请检查回复长度和采样温度。')
            prompt_ids(chat.engine.tok,history,q,chat.engine.context-limit+1)
        except (KeyError,TypeError,ValueError,UnicodeError,RecursionError) as exc:
            return self.answer({'error':str(exc) if type(exc) is ValueError else '请检查消息内容。'},400)
        if not self.server.access.acquire(blocking=False):
            return self.answer({'error':'模型正在生成，请稍后再试。'},409)
        try:
            self.respond(200,'application/x-ndjson')
            def event(message):
                self.wfile.write((json.dumps(message,ensure_ascii=False)+'\n').encode('utf8'))
                self.wfile.flush()
            result=chat.reply(q,history,limit,temp,secrets.randbits(32),
                              update=lambda text:event({'event':'part','text':text}))
            event({'event':'done',**result})
        except (ConnectionError,TimeoutError):
            pass
        except RuntimeError:
            try:
                event({'event':'error','error':'推理失败。请检查显存，或使用 CPU 启动。'})
            except ConnectionError:
                pass
        finally:
            self.server.access.release()


def create_server(chat,port):
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    server.chat=chat
    server.access=threading.Lock()
    return server


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--port',type=int,default=8765)
    cli.add_argument('--device',choices=['cpu','cuda','auto'],default='auto')
    cli.add_argument('--open',action='store_true')
    args=cli.parse_args()
    url=f'http://127.0.0.1:{args.port}/'
    if args.open:
        try:
            with build_opener(ProxyHandler({})).open(url+'api/info',timeout=1) as page:
                if json.load(page).get('app')==NAME:
                    webbrowser.open(url)
                    return
        except (OSError,ValueError):
            pass
    model=LocalModel(ROOT/'Models/sft/best.pt',args.device)
    with create_server(Conversation(model),args.port) as server:
        print('UMI 已就绪',url,model.device_name,flush=True)
        print('按 Ctrl+C 可以关闭服务。',flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__=='__main__':
    main()
