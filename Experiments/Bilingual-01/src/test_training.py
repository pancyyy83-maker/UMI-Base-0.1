import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from train import schedule, save_torch, PretrainBatches, heldout, BASE
from streams import ROOT, read_json
from tempfile import TemporaryDirectory

cfg = dict(BASE, warmup=4, steps=24, peak_lr=0.001, min_lr=0.0001)
assert schedule(cfg, 4) == .001
assert abs(schedule(cfg, 24)-.0001) < 1e-10
batches = PretrainBatches(cfg)
batches.get(5)
expected = batches.get(6)
restored = PretrainBatches(cfg).get(6)
assert torch.equal(expected[0], restored[0]) and torch.equal(expected[1],restored[1])
assert torch.equal(expected[0][:,1:], expected[1][:,:-1])
with TemporaryDirectory(dir=ROOT/'Models') as tmp:
    file = Path(tmp)/'snapshot.pt'
    save_torch(file, {'x':expected[1].cpu()})
    assert torch.equal(torch.load(file,weights_only=True)['x'],expected[1].cpu())
print('schedule, replay, shifted labels, atomic checkpoint OK')
