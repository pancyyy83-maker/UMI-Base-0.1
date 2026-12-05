"""Fingerprint both upstream releases, every experimental design dependency and the CUDA environment."""
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from project import ROOT, read, save_json, sha


def main():
    data_files = ['tokenizer.json', 'manifest.json', 'schema.md']
    data_files += [f'{stage}_{split}.jsonl' for stage in ('lookup','event') for split in ('train','val')]
    data_files += [f'{stage}_{piece}.jsonl' for stage in ('lookup','event','transfer') for piece in ('inputs','key')]
    source = ('make_data','backbone','readouts','project','train','predict','score_round','test_inputs','test_readouts','test_score','freeze')
    paths = [ROOT/'Data'/name for name in data_files] + [ROOT/'src'/f'{name}.py' for name in source]
    paths += [ROOT/'configs/round3.json', ROOT/'Experiments/protocol.md']
    files = {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(paths)}
    parents = {'round1':'e8a1bf1b4b5a4a074de7d730cf79b97e9918b9694e967b4bfe6e84c748ff496e',
               'round2':'5515c9482fe178a71b78bee0167358ba868a8db8169605de3a889c14c19a68da'}
    previous = ROOT.parents[1]/'round2/UMI-Project'
    first = ROOT.parents[2]/'UMI-Project'
    for name, folder in (('round1',first),('round2',previous)):
        if sha(folder/'MANIFEST.sha256') != parents[name]:
            raise ValueError('Unexpected upstream release '+name)
    if sha(previous/'Data/tokenizer.json') != files['Data/tokenizer.json'] or sha(previous/'src/architecture/network.py') != files['src/backbone.py']:
        raise ValueError('Tokenizer or untrained architecture copy changed')
    out = ROOT/'Experiments/freeze.json'
    if out.exists():
        if read(out)['files'] != files or read(out)['parents'] != parents:
            raise ValueError('Round differs from existing freeze')
        print('Existing freeze verified:', sha(out))
        return
    if list((ROOT/'Models').glob('*.pt')) or list((ROOT/'Experiments/runs').glob('*/configuration.json')):
        raise ValueError('Training artifacts already exist')
    smi = subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total,memory.free,compute_cap','--format=csv,noheader,nounits'],text=True).strip()
    test = torch.ones(8,device='cuda',requires_grad=True)
    test.square().sum().backward()
    hardware = {'os':platform.platform(),'python':sys.version,'executable':sys.executable,'torch':str(torch.__version__),
                'cuda':torch.version.cuda,'cuda_available':torch.cuda.is_available(),'bf16':torch.cuda.is_bf16_supported(),
                'actual_backward':bool((test.grad==2).all()),'smi_name_driver_total_free_mib_sm':smi,
                'torch_gpu_bytes':torch.cuda.get_device_properties(0).total_memory, 'ram_bytes':psutil.virtual_memory().total,
                'available_ram_bytes':psutil.virtual_memory().available, 'disk_free_bytes':shutil.disk_usage(ROOT).free,
                'packages':{p:version(p) for p in ('torch','numpy','tokenizers','psutil')}}
    save_json(out,{'utc':datetime.now(timezone.utc).isoformat(),'hardware':hardware,'parents':parents,'files':files})
    print('Sealed',len(files),'files,',smi,'SHA-256',sha(out))


if __name__ == '__main__':
    main()
