"""Run all 27 readers on the fresh test texts on CUDA. Requires the mix and readers ZIPs."""
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
B=ROOT/'Experiments'/'Bilingual-05'
sys.path.insert(0,str(B/'src'))
from base5 import read,torch,backbone,cfg
from encode5 import online
from restore5 import restore
from train5 import predict

def main():
    if not torch.cuda.is_available():
        raise SystemExit('The published reader implementation requires CUDA.')
    root=B/'Fresh'
    tests=read(root/'cases.json')['tests']
    rows=[(r['passage'],r['question']) for group in tests.values() for r in group]
    if len(rows)!=3072:raise ValueError('Wrong input size')
    bank,feat,vocabulary=online(rows,backbone().cuda())
    # predict() strips this last placeholder. Targets never go into the model.
    batch=feat+[torch.zeros(len(rows),device='cuda')]
    changed=total=runs=0
    for mode in ['primary','Joint']:
        for arm in cfg['arms'][int(mode=='Joint'):]:
            for seed in cfg['seeds']:
                key=f'{mode}-{arm}-{seed}'
                model=restore(mode,arm,seed)
                p=predict(model,bank,batch)[0]
                if not torch.isfinite(p).all():raise ValueError(key)
                out=[v[i] for v,i in zip(vocabulary,p.argmax(1).tolist(),strict=True)]
                saved=read(root/(key+'.json'))['outputs']
                expected=[s for k in tests for s in saved[k]]
                diff=sum(a!=b for a,b in zip(out,expected,strict=True))
                runs+=1
                changed+=diff
                total+=len(out)
                print(key,'different top answers:',diff)
                del model
    print('Readers:',runs,'rows:',total,'changed:',changed)
    if runs!=27 or total!=82944 or changed:
        raise SystemExit('Check release hashes and hardware / precision differences.')

if __name__=='__main__':main()
