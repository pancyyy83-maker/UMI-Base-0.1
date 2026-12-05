"""Seal all selection, training and scoring dependencies before the first optimizer step."""
from datetime import datetime, timezone
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round_common import ROOT, read_json, sha, write_json


def main():
    files = ['configs/round2.json', 'Experiments/protocol.md']
    files += [f'src/{name}.py' for name in ('freeze_round', 'decide', 'prepare_base', 'make_data',
               'round_common', 'batches', 'check_batches', 'train_binding', 'binding_eval',
               'test_binding_eval', 'name_probe', 'generate', 'run_evaluations')]
    files += sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / 'src/architecture').glob('*.py'))
    files += sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / 'Data').iterdir() if p.is_file())
    fingerprint = {name: sha(ROOT / name) for name in sorted(set(files))}
    path = ROOT / 'Experiments/freeze.json'
    if path.exists():
        if read_json(path)['files'] != fingerprint:
            raise ValueError('Sealed dependencies changed')
        print('Freeze verified', sha(path))
        return
    if list((ROOT / 'Experiments/runs').glob('*/summary.json')) or list((ROOT / 'Models').glob('*.pt')):
        raise ValueError('Weights or training results already existed before initial freeze')
    for name, entry in read_json(ROOT / 'Data/manifest.json')['files'].items():
        if fingerprint['Data/' + name] != entry['sha256']:
            raise ValueError(f'Data manifest mismatch in {name}')
    smi = subprocess.check_output(['nvidia-smi',
        '--query-gpu=name,driver_version,memory.total,memory.free,compute_cap',
        '--format=csv,noheader,nounits'], text=True, encoding='utf-8').strip()
    cuda = torch.cuda.is_available()
    if not cuda:
        raise RuntimeError('Local CUDA unavailable')
    test = torch.ones(8, device='cuda', requires_grad=True)
    test.square().sum().backward()
    hardware = {'os': platform.platform(), 'python': sys.version, 'python_executable': sys.executable,
                'torch': torch.__version__, 'torch_cuda_runtime': torch.version.cuda, 'cuda_available': cuda,
                'gpu': torch.cuda.get_device_name(), 'compute_capability': list(torch.cuda.get_device_capability()),
                'torch_total_gpu_bytes': torch.cuda.get_device_properties(0).total_memory,
                'cuda_backward_verified': bool((test.grad == 2).all()), 'bfloat16': torch.cuda.is_bf16_supported(),
                'nvidia_smi_name_driver_total_mib_free_mib_sm': smi, 'ram_bytes': psutil.virtual_memory().total,
                'ram_available_bytes': psutil.virtual_memory().available, 'project_disk_free_bytes': shutil.disk_usage(ROOT).free}
    write_json(path, {'sealed_utc': datetime.now(timezone.utc).isoformat(), 'files': fingerprint, 'hardware': hardware})
    print('Sealed', len(fingerprint), 'files;', smi, 'SHA-256', sha(path))


if __name__ == '__main__':
    main()
