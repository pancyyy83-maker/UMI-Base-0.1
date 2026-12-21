from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inference import LocalModel,Conversation
from streams import ROOT
from dialog import prompt_ids

lm=LocalModel(ROOT/'Models/pilot/best.pt','cpu')
ctx=lm.text_input("The Earth")
assert len(lm.top(ctx))==5
assert sum(v['probability'] for v in lm.top(ctx))<=1.001
a=lm.generate(ctx,8,0.0,317)
b=lm.generate(ctx,8,0.0,819)
assert a['ids']==b['ids'] and len(a['ids'])<=8
assert len(lm.text_input('中国'))>0
class LocalMemory:
    def recall(self,question): return "blue"
    def remember(self,q,a): self.last=(q,a)
mem=LocalMemory()
chat=Conversation(lm,memory=mem)
res=chat.reply('Hi.',[],limit=8,temperature=0)
assert mem.last==('Hi.',res['text'])
assert res['input_tokens']>len(prompt_ids(lm.tok,[],'Hi.',248))
print('local reload, greedy output, next token and isolated memory hook OK')
