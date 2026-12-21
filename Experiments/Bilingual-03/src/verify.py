import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from mentions import Reader,c,tensorize
from run import validate
from gpt import GPT
import gc
def examine(path,gold,stats,logits=None):
    v=read(path)
    p=np.asarray(v['probabilities'])
    a=np.asarray(v['pred'])
    y=np.asarray(v['y'])
    assert p.shape==(len(y),4) and np.all(np.isfinite(p)) and p.min()>=0 and p.max()<=1 and np.allclose(p.sum(1),1)
    assert np.array_equal(y,gold) and np.array_equal(p.argmax(1),a)
    hit=(a==y)
    assert int(hit.sum())==stats['correct'] and int(hit.reshape(-1,2).all(1).sum())==stats['both']
    assert abs(float(-np.log(p[np.arange(len(y)),y]).mean())-stats['nll'])<2e-5
    assert abs(np.mean(np.sum((p-np.eye(4)[y])**2,axis=-1))-stats['brier'])<1.e-5
    bins=(p.max(1)*10).astype(int).clip(max=9)
    recal=sum(abs((hit-p.max(1))[bins==i].sum()) for i in range(10))/len(y)
    assert abs(float(recal)-stats['ece'])<.001
    if logits is not None:
        assert torch.equal(logits.softmax(-1),torch.tensor(v['probabilities'])),str(path)
    return len(y)
@torch.inference_mode()
def replay(m,pack):
    m.eval()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        return torch.cat([m(*[a[j:j+64] for a in pack[:-1]]) for j in range(0,len(pack[0]),64)]).cpu()
def main():
    validate()
    assert read(REP/'inputs.json')['generator']==sha(P/'src/build.py')
    init=load_state()
    prev=read(REP/'previous.json')
    assert snapshot()==prev
    print('Prior files',len(prev))
    cur={k:tensorize(k) for k in c['panels']}
    previous={p:packed(p) for p in old.cfg['panels']}
    ids={}
    n=restored=opt_count=0
    mcheck={}
    logs=sorted(LOG.glob('*/run.json'))
    assert len(logs)==30
    for f in logs:
        folder=f.parent
        name=folder.name
        info=read(f)
        meta=read(folder/'done.json')
        cross=name.startswith('cross-')
        archive=MOD/name/'resume.pt'
        h=sha(archive)
        assert h==meta['resume' if cross else 'sha']
        ck=torch.load(archive,map_location='cpu',weights_only=True)
        assert ck['ident' if cross else 'id']==info
        assert ck['step']==meta['steps']==512
        assert ck['rng'].numel() and ck['cuda_rng' if cross else 'cuda'].numel()
        assert ck['curve']==read(folder/'curve.json')
        assert ck['curve'][-1]['step']==512
        assert info['initial']==sha(source)
        assert ck['opt']['state'] and all(int(row['step'])==512 for row in ck['opt']['state'].values())
        assert meta['labels']==16384 and meta['padded']==1441792
        s=info['order_seed' if cross else 'seed']
        assert meta['order']==read(OLD/'Logs'/f'bind-gpt-{s}'/'done.json')['order']
        if cross:
            assert sha(P/'src/cross.py')==info['code'] and info['protocol']==sha(CFG/'cross.md')
            assert info['data']==sha(OLD/'Reports/tasks.json')
            arm=old.Bound(init,'umi')
            sets=previous
        else:
            isgpt=info['arm']=='gpt'
            assert info['trainer']==sha(P/'src'/('gpt.py' if isgpt else 'run.py'))
            assert info['common']==sha(P/'src/common.py') and info['audit']==sha(REP/'audit.json')
            assert info['config']==c
            arm=GPT(init,'gpt') if isgpt else Reader(init,info['arm'])
            sets=cur
        diet=info.get('diet','original')
        if diet not in ids: ids[diet]=meta['inputs']
        assert ids[diet]==meta['inputs']==2*read(REP/'inputs.json')['splits'][diet]['tokens']
        arm.load_state_dict(ck['model'])
        assert sum(q.numel() for q in arm.parameters())==meta['params']
        arm.cuda()
        groups=[dict(params=list(arm.model.parameters()))]
        if info['arm']!='gpt':
            groups.append(dict(params=[v for k,v in arm.named_parameters() if not k.startswith('model.')]))
        opt=torch.optim.AdamW(groups,fused=True)
        opt.load_state_dict(ck['opt'])
        assert len(opt.state)==len(list(arm.parameters()))
        opt_count+=1
        del ck,opt
        for p,pack in sets.items():
            path=folder/(p+'.json')
            if cross and info['seed']==s: assert read(path)==read(OLD/'Logs'/f'bind-umi-{s}'/(p+'.json'))
            count=examine(path,pack[-1].cpu().numpy(),meta['metrics'][p],replay(arm,pack))
            n+=count
            restored+=count
        mcheck[name]=h
        del arm
        gc.collect()
        if len(mcheck)%5==0: print('Exact reloads',len(mcheck))
    extra=0
    for q in LOG.glob('*/done.json'):
        if (q.parent/'run.json').exists(): continue
        info=read(q)
        assert info['code']==sha(P/'src'/('probes.py' if q.parent.name=='prefix' else 'controls.py'))
        assert info['audit']==sha(REP/'audit.json')
        for p,pack in cur.items():
            n+=examine(q.parent/(p+'.json'),pack[-1].cpu().numpy(),info['metrics'][p])
        extra+=1
    assert extra==17
    lex=read(REP/'lexical/results.json')
    assert lex['code']==sha(P/'src/shortcut.py')
    for p,pack in cur.items():
        n+=examine(REP/'lexical'/(p+'.json'),pack[-1].cpu().numpy(),lex['metrics'][p])
    extra+=1
    free=read(REP/'free.json')
    assert free['code']==sha(P/'src/probes.py') and free['diagnostics']==sha(CFG/'diagnostics.md')
    for tag,meta in free['results'].items():
        free_rows=read(LOG/'free'/(tag+'.json'))
        assert len(free_rows)==256
        assert all(tok.decode(r['tokens'])==r['text'] for r in free_rows)
        assert all(sum(int(r[k]) for r in free_rows)==meta[k] for k in ['hit','sole','exact','end'])
    assert not list(MOD.rglob('*.pending'))
    out=dict(cuda=torch.cuda.get_device_name(),pytorch=torch.__version__,runtime=sys.version.split()[0],
             previous_files=len(prev),input_totals=ids,reloaded_optimizers=opt_count,identical_probabilities=restored,
             classified=n,free_texts=len(free['results'])*256,controls=extra,checkpoints=mcheck,
             bytes=sum(f.stat().st_size for f in MOD.rglob('*.pt')))
    write(REP/'verified.json',out)
    print({k:v for k,v in out.items() if k!='checkpoints'})
if __name__=='__main__':main()
