import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from core import *
from train import predict,summary,identity,validate
from reader import fromdisk,instantiate
from transfer_train import load,transfer_id
from transfer_data import BR,BD,BL,BM,diets,tests
from chain import split_query
from probe import compact
import gc
def main():
    validate()
    stats=[];replay=0
    diff=0.
    for ext in [False,True]:
        bank,sets=load() if ext else fromdisk()
        for d in diets if ext else ['main']:
            for a in cfg['arms']:
                for s in cfg['seeds']:
                    tag=f'{d}-{a}-{s}' if ext else f'{a}-{s}'
                    md=(BM if ext else M)/tag
                    lg=(BL if ext else L)/tag
                    unit=read(lg/'done.json')
                    ck=md/'resume.pt'
                    assert unit['checkpoint']==sha(ck)
                    st=torch.load(ck,map_location='cpu',weights_only=True)
                    assert st['id']==read(lg/'run.json')==(transfer_id(a,s,d) if ext else identity(a,s))
                    assert st['curve']==read(lg/'curve.json') and st['step']==768 and st['curve'][-1]['step']==768
                    assert st['digest']==unit['order']==read(L/f'soft-{s}'/'done.json')['order']
                    assert st['rng'].numel() and st['cuda'].numel()
                    m=instantiate(a,s)
                    m.load_state_dict(st['model'])
                    opt=torch.optim.AdamW(m.parameters(),fused=True)
                    opt.load_state_dict(st['optimizer'])
                    assert all(int(v['step'])==768 for v in opt.state.values()) and len(opt.state)==len(list(m.parameters()))
                    assert unit['params']==sum(x.numel() for x in m.parameters())==127811
                    for k in tests if ext else cfg['panels']:
                        for cut in [False,True] if a=='join' else [False]:
                            saved=torch.load(lg/(k+('-cut' if cut else '')+'.pt'),weights_only=True,map_location='cpu')
                            pred=predict(m,bank,sets[k],'marginal' if cut else None)
                            assert torch.equal(pred[0].argmax(1),saved[0].argmax(1))
                            for x,y in zip(saved,pred):
                                diff=max(diff,float((x-y).abs().max()))
                                assert torch.allclose(x,y,atol=1.e-6,rtol=1.e-5)
                            if not cut: assert summary(pred)['both']==unit['metrics'][k]['both']
                            replay+=len(saved[-1])
                    stats.append(dict(name=tag,seconds=unit['seconds'],inputs=unit['train_input'],n=unit['examples'],mib=unit['peak'],start=st['curve'][0]['val']['nll'],end=st['curve'][-1]['val']['nll'],last=st['curve'][-1]['loss'],sha=unit['checkpoint']))
                    del m,opt,st
            print('Verified',d,replay,flush=True)
        del bank,sets
        gc.collect()
        torch.cuda.empty_cache()
    rows=[r for p in tests for r in lines(BD/(p+'.jsonl'))]
    result=read(BR/'transfer.json')
    assert sha(P/'src/probe.py')==result['code']
    for tag,b in result['scores'].items():
        items=read(BL/(tag+'.json'))
        assert len(rows)==len(items)==1280
        for sample,r in zip(items,rows):
            first,tpl=split_query(r['question'])
            assert sample['first_question']==first and sample['second_question']==tpl.replace('{}',sample['first'])
            assert sample['first'] in r['passage'] and sample['answer'] in r['passage']
        assert compact(items,rows)[0]==b
    speech=read(R/'generation.json')
    assert speech['code']==sha(P/'src/generation.py')
    for t in ['short','mix']:
        a=read(L/f'gen-{t}.json')
        assert len(a)==2560 and all(tok.decode(i['tokens'])==i['text'] for i in a)
    prior=read(R/'prior.json')
    assert fingerprint()==prior and not list(P.rglob('*.pending'))
    v=dict(runs=len(stats),training_seconds=sum(x['seconds'] for x in stats),input_counter=sum(x['inputs'] for x in stats),answers=sum(x['n'] for x in stats),peak_train_mib=max(x['mib'] for x in stats),prior_files=len(prior),replayed=replay,max_error=diff,additional_chains=len(rows)*len(result['scores']),free_texts=5120,backbone=sha(source),archives=sum(x.stat().st_size for f in [M,BM] for x in f.rglob('resume.pt')),torch=torch.__version__,python=sys.version.split()[0],gpu=torch.cuda.get_device_name())
    print(v)
    write(R/'verified.json',dict(**v,details=stats))
if __name__=='__main__':main()
