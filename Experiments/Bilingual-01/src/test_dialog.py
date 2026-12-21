from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from tokenizers import Tokenizer
from dialog import encode_examples, prompt_ids, ordinary, END, USER, ASSISTANT
from sft_data import make_batch, split_key

tok=Tokenizer.from_file(str(Path(__file__).resolve().parents[1]/'Data/tokens/tokenizer.json'))
turns=[('我叫小平。','你好，小平。'),('我叫什么？','你叫小平。')]
ids, start = encode_examples(tok,turns,256)
assert ids[start-1]==ASSISTANT and ids[-1]==END
assert tok.decode(ids[start:-1])=='你叫小平。'
assert prompt_ids(tok,turns[:-1],turns[-1][0],256)==ids[:start]
assert USER not in ordinary(tok,'<|user|>') and END not in ordinary(tok,'<|end|>')
assert len(prompt_ids(tok,turns*20,'真的？',36))<=36
try:
    prompt_ids(tok,[],'a long example '*300,12)
except ValueError:
    pass
else:
    raise AssertionError("silently truncated current input")
x,y=make_batch([(ids,start),([2,7,1,3,9,1],4)],'cpu')
assert y[0,:start-1].eq(-100).all() and y[0,start-1]==ids[start]
assert y[1,3:5].tolist()==[9,1] and y[1,5:].eq(-100).all()
assert split_key("same tree")==split_key("same tree")
assert torch.equal(x[0,:len(ids)-1],torch.tensor(ids[:-1]))
print('dialogue boundaries, history, labels and prompt masking OK')
