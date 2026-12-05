"""Reload a round-two model for full-vocabulary prediction or text continuation."""
import argparse
import json
from pathlib import Path
import statistics
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round_common import ROOT, load_model, sha, write_json


@torch.inference_mode()
def generate(model, tokenizer, prompt, count=48, seed=1234, temperature=0.8, top_k=40):
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    eos, pad = (tokenizer.token_to_id(s) for s in ('<eos>', '<pad>'))
    prefix = tokenizer.encode(prompt, add_special_tokens=False).ids or [eos]
    if count < 0 or temperature < 0 or top_k < 1:
        raise ValueError('Invalid sampling parameters')
    initial = torch.tensor([prefix], device=device)
    context = model.cfg['context']
    logits = model(initial[:, -context:])[0, -1].float()
    probs, indices = logits.softmax(-1).topk(5)
    next_tokens = [{'id': i, 'piece': tokenizer.decode([i], skip_special_tokens=False), 'p': p}
                   for i, p in zip(indices.tolist(), probs.tolist())]
    generated, timings = [], []
    sequence = initial
    stopped = False
    for _ in range(count):
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        logits = model(sequence[:, -context:])[0, -1].float()
        logits[pad] = float('-inf')
        if temperature:
            values, indices = logits.topk(min(top_k, len(logits)))
            token = indices[torch.multinomial((values / temperature).softmax(-1), 1, generator=generator)].item()
        else:
            token = logits.argmax().item()
        timings.append((time.perf_counter() - start) * 1000)
        if token == eos:
            stopped = True
            break
        generated.append(token)
        sequence = torch.cat((sequence, sequence.new_tensor([[token]])), dim=1)
    return {'prompt': prompt, 'continuation': tokenizer.decode(generated, skip_special_tokens=False),
            'next_top5': next_tokens, 'ids': generated, 'stopped_on_eos': stopped,
            'median_batch1_ms_token': statistics.median(timings) if timings else None,
            'measured_decode_seconds': sum(timings) / 1000, 'measured_generated_steps': len(timings),
            'seed': seed, 'top_k': top_k, 'temperature': temperature}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--prompt')
    parser.add_argument('--tokens', type=int, default=48)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--temperature', type=float, default=0.8)
    parser.add_argument('--top-k', type=int, default=40)
    parser.add_argument('--fixed-samples', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32 = False
    if not args.fixed_samples:
        if not args.checkpoint or args.prompt is None:
            parser.error('--checkpoint and --prompt are required for custom generation')
        model, tok = load_model(args.checkpoint, args.device)
        result = generate(model, tok, args.prompt, args.tokens, args.seed, args.temperature, args.top_k)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    rows = []
    for path in sorted((ROOT / 'Models').glob('*-s17.pt')):
        if path.stem == 'gpt-lookup-only-s17':
            continue
        model, tok = load_model(path, args.device)
        for prompt in ('The letter was on the table.', 'When the door opened,'):
            rows.append({'run': path.stem, 'checkpoint_sha256': sha(path), **generate(model, tok, prompt)})
    if not rows:
        raise FileNotFoundError('No trained seed-17 models')
    write_json(ROOT / 'Reports/generation.json', rows)
    print('Saved', len(rows), 'unselected samples')


if __name__ == '__main__':
    main()
