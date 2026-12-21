import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from model import build_model, geometry

def test_causal():
    torch.manual_seed(317)
    cfg = geometry(512, 8)
    model = build_model(cfg).eval()
    assert 30_000_000 < sum(p.numel() for p in model.parameters()) < 35_000_000
    x = torch.randint(0, 12288, (2, 24))
    y = x.clone()
    y[:,12:] = 87
    with torch.inference_mode():
        torch.testing.assert_close(model(x)[:,:12], model(y)[:,:12], rtol=0, atol=0)
    print("causal test OK")

if __name__ == '__main__':
    test_causal()
