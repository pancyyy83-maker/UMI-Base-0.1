"""Reload a trained UMI-Base checkpoint, predict one token or continue a prompt."""
import argparse
import json
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_factory import LanguageModel
from streams import TOKEN_DIR, sha256


def load_checkpoint(path, device='cuda'):
    state = torch.load(path, map_location='cpu', weights_only=True)
    tok_path=TOKEN_DIR/'tokenizer.json'
    if sha256(tok_path) != state['tokenizer_sha256']:
        raise ValueError('Checkpoint and tokenizer fingerprints differ')
    model=LanguageModel(state['config'],state['kind']).to(device).eval()
    model.load_state_dict(state['model'],strict=True)
    return model, Tokenizer.from_file(str(tok_path))


@torch.inference_mode()
def predict_next(model, tok, prompt, n=5):
    device=next(model.parameters()).device
    ids=tok.encode(prompt,add_special_tokens=False).ids or [tok.token_to_id('<eos>')]
    x=torch.tensor([ids[-model.cfg['context']:]],device=device)
    with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
        logits=model(x)[0,-1].float()
    values,indices=logits.softmax(-1).topk(n)
    return [{'id':i,'text':tok.decode([i],skip_special_tokens=False),'probability':p}
            for i,p in zip(indices.tolist(),values.tolist())]


@torch.inference_mode()
def continue_text(model, tok, prompt, count, seed, temperature, top_k):
    if count<0 or temperature<0 or top_k<1:
        raise ValueError('Expected nonnegative token count and temperature, positive top-k')
    device=next(model.parameters()).device
    rng=torch.Generator(device=device).manual_seed(seed)
    input_ids=tok.encode(prompt,add_special_tokens=False).ids or [tok.token_to_id('<eos>')]
    ids=torch.tensor([input_ids],device=device,dtype=torch.long)
    generated=[]; eos=tok.token_to_id('<eos>'); pad=tok.token_to_id('<pad>')
    for _ in range(count):
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
            logits=model(ids[:,-model.cfg['context']:])[0,-1].float()
        logits[pad]=-torch.inf
        if temperature==0:
            token=int(logits.argmax())
        else:
            values,indices=logits.topk(min(top_k,logits.numel()))
            chosen=torch.multinomial((values/temperature).softmax(-1),1,generator=rng)
            token=int(indices[chosen].item())
        if token==eos:
            break
        generated.append(token)
        ids=torch.cat([ids,ids.new_tensor([[token]])],dim=1)
    return {'prompt':prompt,'continuation':tok.decode(generated,skip_special_tokens=False),
            'ids':generated,'stopped_on_eos':len(generated)<count}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--checkpoint',type=Path,required=True)
    cli.add_argument('--prompt',required=True); cli.add_argument('--tokens',type=int,default=64)
    cli.add_argument('--temperature',type=float,default=.85); cli.add_argument('--top-k',type=int,default=40)
    cli.add_argument('--seed',type=int,default=631); cli.add_argument('--next',action='store_true')
    cli.add_argument('--device',choices=['cuda','cpu'],default='cuda'); args=cli.parse_args()
    model,tok=load_checkpoint(args.checkpoint,args.device)
    if args.next:
        print(json.dumps(predict_next(model,tok,args.prompt),indent=2,ensure_ascii=False))
    else:
        result=continue_text(model,tok,args.prompt,args.tokens,args.seed,args.temperature,args.top_k)
        print(args.prompt+result['continuation'])


if __name__=='__main__':
    main()
