"""Measure complete CUDA training steps. Benchmark weights are always discarded."""
from pathlib import Path
import gc
import json
import platform
import subprocess
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parent))
import psutil
import torch
from torch.nn import functional as F
from model import geometry, build_model, optimizer_for
from streams import ROOT, write_json


def measure(cfg, batch):
    torch.manual_seed(111)
    torch.cuda.reset_peak_memory_stats()
    model = build_model(cfg).cuda()
    opt = optimizer_for(model, 0.0003, 0.1)
    inputs = torch.randint(cfg['vocab_size'], (batch, cfg['context']+1), device='cuda')
    for step in range(24):
        if step == 6:
            torch.cuda.synchronize()
            start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            pred = model(inputs[:, :-1])
            loss = F.cross_entropy(pred.flatten(0, 1), inputs[:, 1:].reshape(-1))
        del pred
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return dict(parameters=sum(p.numel() for p in model.parameters()), measured_steps=18,
                tokens_s=round(batch*cfg['context']*18/elapsed), elapsed_s=elapsed,
                peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20),
                peak_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20),
                free_mib=round(torch.cuda.mem_get_info()[0]/2**20), finite=bool(loss.isfinite()))


def main():
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.set_num_threads(2)
    profile = dict(python=platform.python_version(), os=platform.platform(), torch=str(torch.__version__),
                   cuda=torch.version.cuda, driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'], text=True).strip(),
                   gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
                   free_total_bytes=torch.cuda.mem_get_info(), ram=psutil.virtual_memory().total,
                   disk_free=psutil.disk_usage(str(ROOT)).free, plugged=psutil.sensors_battery().power_plugged,
                   test='BF16 autocast, AdamW FP32 master, clip 1, random full softmax', runs=[])
    for width, layers in [(512,8),(640,12)]:
        cfg = geometry(width, layers)
        for batch in [8,16,32]:
            gc.collect()
            torch.cuda.empty_cache()
            row = dict(cfg=cfg, batch=batch)
            try:
                row.update(measure(cfg,batch))
            except torch.cuda.OutOfMemoryError:
                row["oom"] = True
            print(json.dumps(row),flush=True)
            profile['runs'].append(row)
            write_json(ROOT/'Reports/hardware.json', profile)
            if row.get('oom') or row.get('free_mib',0) < 2000:
                break


if __name__ == '__main__':
    main()
