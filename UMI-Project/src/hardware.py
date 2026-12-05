"""Snapshot the actual Windows/GPU runtime; perform a real CUDA backward pass."""
import ctypes
import datetime as dt
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import torch


def command(*args):
    proc = subprocess.run(args, capture_output=True, text=True, errors='replace')
    return (proc.stdout + proc.stderr).strip()


def collect():
    ram = ctypes.create_string_buffer(64)
    ctypes.c_ulong.from_buffer(ram).value = 64
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ram):
        raise OSError('GlobalMemoryStatusEx failed')
    gpu = torch.cuda.get_device_properties(0)
    sample = torch.arange(16, device='cuda', dtype=torch.float32).reshape(4, 4).requires_grad_()
    (sample @ sample.T).sum().backward()
    torch.cuda.synchronize()
    root = Path(__file__).resolve().parents[1]
    return {'at_utc':dt.datetime.now(dt.timezone.utc).isoformat(), 'os':platform.platform(),
            'cpu':platform.processor(), 'python':sys.version, 'executable':sys.executable,
            'torch':str(torch.__version__), 'torch_cuda':torch.version.cuda,
            'cuda_available':torch.cuda.is_available(), 'gpu_name':gpu.name,
            'compute_capability':list(torch.cuda.get_device_capability()),
            'gpu_bytes':gpu.total_memory, 'cuda_free_and_total_bytes':list(torch.cuda.mem_get_info()),
            'backward_finite':torch.isfinite(sample.grad).all().item(),
            'gpu_inventory':command('nvidia-smi','--query-gpu=name,memory.total,memory.free,driver_version,compute_cap','--format=csv'),
            'nvidia_smi':command('nvidia-smi'), 'nvcc':command('nvcc','--version'),
            'system_ram_total_bytes':int.from_bytes(ram.raw[8:16],'little'),
            'system_ram_available_bytes':int.from_bytes(ram.raw[16:24],'little'),
            'disk':dict(shutil.disk_usage(root)._asdict())}


if __name__ == '__main__':
    out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8') as f:
        json.dump(collect(), f, indent=2, ensure_ascii=False)
