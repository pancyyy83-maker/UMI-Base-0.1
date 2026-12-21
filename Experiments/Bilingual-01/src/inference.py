"""Offline next-token inference. Optional adapters are injected by the caller only."""
import argparse
import json
from pathlib import Path
import sys
import time
from typing import Protocol
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from tokenizers import Tokenizer
from dialog import END, USER, ASSISTANT, PAD, SYSTEM, ordinary, prompt_ids
from model import build_model
from streams import ROOT,TOKEN_DIR,sha256,read_json


class Memory(Protocol):
    def recall(self,question:str) -> str: ...
    def remember(self,question:str,answer:str) -> None: ...


class Voice(Protocol):
    def transcribe(self,audio:bytes) -> str: ...
    def synthesize(self,text:str) -> bytes: ...


class LocalModel:
    def __init__(self,checkpoint,device='auto'):
        self.device = ('cuda' if torch.cuda.is_available() else 'cpu') if device=='auto' else device
        torch.set_num_threads(3)
        path = Path(checkpoint)
        manifest = ROOT/'Logs'/path.parent.name/'done.json'
        if not manifest.exists() or sha256(path)!=read_json(manifest)['weights_sha256']:
            raise ValueError('模型文件与本次训练记录不一致，或训练尚未结束。')
        state = torch.load(path,map_location='cpu',weights_only=True)
        if state['phase']!=path.parent.name or state['tokenizer']!=sha256(TOKEN_DIR/'tokenizer.json'):
            raise ValueError('Checkpoint, tokenizer and phase do not match.')
        self.tok = Tokenizer.from_file(str(TOKEN_DIR/'tokenizer.json'))
        self.model = build_model(state['model_cfg'])
        self.model.load_state_dict(state['model'],strict=True)
        self.model.to(self.device).eval()
        self.context = state['model_cfg']['context']
        self.phase = state['phase']
        self.step = state['step']
        self.parameters = sum(p.numel() for p in self.model.parameters())
        self.device_name = torch.cuda.get_device_name() if self.device=='cuda' else 'CPU'

    def text_input(self,text):
        return ordinary(self.tok,text)[-self.context:] or [END]

    def logits(self,ids):
        x = torch.tensor([ids[-self.context:]],device=self.device,dtype=torch.long)
        return self.model(x)[0,-1].float()

    @torch.inference_mode()
    def top(self,ids,k=5):
        with torch.autocast(self.device,dtype=torch.bfloat16,enabled=self.device=='cuda'):
            p,indices = self.logits(ids).softmax(-1).topk(k)
        return [dict(id=i,token=self.tok.decode([i],skip_special_tokens=False),probability=q)
                for q,i in zip(p.tolist(),indices.tolist())]

    @torch.inference_mode()
    def generate(self,ids,limit,temperature,seed,update=None):
        if not 1<=limit<=self.context or not 0<=temperature<=1.5:
            raise ValueError('Invalid generation settings')
        generated = []
        rng = torch.Generator(device=self.device).manual_seed(seed)
        started = time.perf_counter()
        stopped = False
        first = None
        with torch.autocast(self.device,dtype=torch.bfloat16,enabled=self.device=='cuda'):
            for _ in range(limit):
                logits = self.logits(ids+generated)
                logits[[PAD,USER,ASSISTANT,SYSTEM]] = -torch.inf
                if temperature==0:
                    token = int(logits.argmax())
                else:
                    values, indices = logits.topk(40)
                    pick = torch.multinomial((values/temperature).softmax(-1),1,generator=rng)
                    token = int(indices[pick].item())
                if first is None:
                    first = time.perf_counter()-started
                if token==END:
                    stopped=True
                    break
                generated.append(token)
                if update is not None:
                    partial = self.tok.decode(generated)
                    if not partial.endswith('\ufffd'):
                        update(partial)
        return dict(text=self.tok.decode(generated),ids=generated,stopped_on_end=stopped,
                    input_tokens=len(ids),seconds=time.perf_counter()-started,first_s=first)


class Conversation:
    def __init__(self,engine,memory:Memory|None=None,voice:Voice|None=None):
        self.engine = engine
        self.memory = memory
        self.voice = voice

    def reply(self,question,history,limit=72,temperature=0.65,seed=218,update=None):
        note = self.memory.recall(question) if self.memory else ''
        ids = prompt_ids(self.engine.tok,history,question,self.engine.context-limit+1,note)
        result = self.engine.generate(ids,limit,temperature,seed,update)
        result['previous_turns'] = ids.count(USER)-1
        if self.memory:
            self.memory.remember(question,result['text'])
        return result

    def voice_reply(self,audio,history,**settings):
        if self.voice is None:
            raise RuntimeError('No voice adapter is attached')
        text = self.voice.transcribe(audio)
        result = self.reply(text,history,**settings)
        return result,self.voice.synthesize(result['text'])


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
    cli.add_argument('--stage',choices=['sft','pretrain'],default='sft')
    cli.add_argument('--prompt')
    cli.add_argument('--next',action='store_true',help='Show full-vocabulary top five next tokens on raw text')
    cli.add_argument('--temperature',type=float,default=0.65)
    cli.add_argument('--seed',type=int,default=218)
    cli.add_argument('--limit',type=int,default=72)
    args=cli.parse_args()
    engine=LocalModel(ROOT/'Models'/args.stage/'best.pt',args.device)
    chat=Conversation(engine)
    history=[]
    while True:
        q = args.prompt if args.prompt is not None else input('你 > ').strip()
        if q=='/exit':
            break
        if q=='/clear':
            history.clear()
            if args.prompt is not None:
                break
            continue
        try:
            if args.next:
                print(json.dumps(engine.top(engine.text_input(q)),ensure_ascii=False,indent=2))
            elif args.stage=='pretrain':
                print(engine.generate(engine.text_input(q),args.limit,args.temperature,args.seed)['text'])
            else:
                result=chat.reply(q,history,args.limit,args.temperature,args.seed+len(history))
                print('UMI > '+result['text'])
                history.append((q,result['text']))
        except ValueError as err:
            print(err)
        if args.prompt is not None:
            break


if __name__=='__main__':
    main()
