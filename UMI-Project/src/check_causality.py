"""Check prefix causality, tied-parameter reload and usable gradients."""
import io
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_factory import LanguageModel


def check(kind):
    root = Path(__file__).resolve().parents[1]
    cfg = json.loads((root/'configs/round1.json').read_text())
    torch.manual_seed(11)
    net = LanguageModel(cfg, kind).cuda().eval()
    ids = torch.randint(0, cfg['vocab_size'], (2, 32), device='cuda')
    perturbed = ids.clone(); perturbed[:, 17:] = (ids[:, 17:] + 31) % cfg['vocab_size']
    first = net(ids)
    assert first.shape == (2, 32, cfg['vocab_size'])
    torch.testing.assert_close(first[:, :17], net(perturbed)[:, :17], rtol=0, atol=1e-6)
    first.square().mean().backward()
    for name, p in net.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.norm() > 0, name
    save = io.BytesIO(); torch.save(net.state_dict(), save); save.seek(0)
    restored = LanguageModel(cfg, kind).cuda().eval()
    restored.load_state_dict(torch.load(save, weights_only=True))
    torch.testing.assert_close(first, restored(ids), rtol=0, atol=0)
    print(f'{kind}: prefix causality, every gradient, strict reload OK; {sum(p.numel() for p in net.parameters()):,} parameters')


if __name__ == '__main__':
    for name in sys.argv[1:] or ['gpt']:
        check(name)
