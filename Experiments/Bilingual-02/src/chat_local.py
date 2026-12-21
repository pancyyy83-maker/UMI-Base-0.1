import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base import *
import app,inference,argparse,webbrowser
from urllib.request import build_opener,ProxyHandler
def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--port',default=8766,type=int)
    cli.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    cli.add_argument('--open',action='store_true')
    a=cli.parse_args()
    app.NAME='UMI-Bilingual-02'
    app.WEB=P/'web'
    inference.ROOT=P
    inference.TOKEN_DIR=DATA/'tokens'
    url=f'http://127.0.0.1:{a.port}/'
    selection=read(REP/'serving.json') if (REP/'serving.json').exists() else read(REP/'selection.json')
    path=MOD/selection['selected']/'best.pt'
    if sha(path)!=selection['sha']: raise ValueError('Weights do not match selection')
    try:
        with build_opener(ProxyHandler({})).open(url+'api/info',timeout=1) as page:
            info=json.load(page)
            if info.get('app')==app.NAME and info['stage']==selection['selected']:
                if a.open: webbrowser.open(url)
                print('Running',url)
                return
    except OSError: pass
    engine=inference.LocalModel(path,a.device)
    with app.create_server(inference.Conversation(engine),a.port) as server:
        print('UMI 02',engine.phase,engine.step,engine.device_name,url,flush=True)
        if a.open: webbrowser.open(url)
        try: server.serve_forever()
        except KeyboardInterrupt: pass
if __name__=='__main__': main()
