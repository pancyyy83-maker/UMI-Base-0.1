import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base5 import *
from train5 import predict,choose_order,optimizer,id_for
from restore5 import restore,paths
from metrics5 import data_for,openpt,panels,orientation,arms,seeds
from encode5 import load_data
from scoring import generate,prompt_ids
import gc
def clamp(m,mode,bank,pack,info,rev):
    """Privileged intervention only. Replace argument weights, leave query scoring intact."""
    m.eval()
    normal=m.encode
    gt=info['gold']
    if rev:gt=gt.flip(2)
    weights=(info['key'][:,:,None,:]==gt[:,:,:,None]).float()
    assert weights.sum(-1).min()>0
    weights=(weights/weights.sum(-1,keepdim=True)).cuda()
    arr=[]
    try:
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for i in range(0,len(gt),64):
                def replace(*args):
                    val=normal(*args)
                    s=weights[i:i+64]
                    q=(s,val[1],val[2])
                    if mode=='Joint':q+=(s[:,:,0,:,None]*s[:,:,1,None,:],)
                    return q
                m.encode=replace
                arr.append(m(bank,[a[i:i+64] for a in pack[:-1]])[0].float().cpu())
    finally:
        m.encode=normal
    p=torch.cat(arr)
    ok=p.argmax(1)==pack[-1].long().cpu()
    return dict(both=int(ok.view(-1,2).all(1).sum()),single=int(ok.sum()),pred=p.argmax(1).tolist())
def main():
    bank,sets,_,_=load_data()
    valid=data_for('val')
    diag=['active','passive','cleft','direct']
    calibration={k:data_for(k) for k in diag}
    allstats=[]; intervention={}
    maxdiff=0.;n=0;baseline_n=0
    for mode in ['primary','Joint']:
        for a in (arms if mode=='primary' else arms[1:]):
            for s in seeds:
                name=f'{a}-{s}'
                path,log=paths(mode,name)
                state=openpt(path)
                result=read(log/'done.json')
                m=restore(mode,a,s)
                opt=optimizer(m)
                opt.load_state_dict(state['opt'])
                assert state['step']==result['steps']==1152
                assert state['order']==result['order']==choose_order(s)[1]
                assert state['curve']==read(log/'curve.json')
                assert state['rng'].numel() and state['cuda'].numel()
                assert all(int(w['step'])==1152 for w in opt.state.values()) and len(opt.state)==len(list(m.parameters()))
                assert sum(q.numel() for q in m.parameters())==result['params']
                assert result['training_answers']==36864 and result['inputs']==2844258
                if a!='flat':
                    flip=orientation(openpt(log/'val.pt')[3],valid)
                    intervention[mode+'-'+name]={}
                if a!='flat' and mode=='primary':
                    extra=P/'Decode'/'Logs'/name
                    extra.mkdir(parents=True,exist_ok=True)
                    decoded=restore('Decode',a,s)
                for p in ['val',*panels]:
                    out=predict(m,bank,sets[p])
                    saved=openpt(log/(p+'.pt'))
                    assert torch.equal(saved[0].argmax(1),out[0].argmax(1))
                    for x,y in zip(saved,out):
                        maxdiff=max(maxdiff,float((x-y).abs().max()))
                        assert torch.allclose(x,y,rtol=1.e-4,atol=1.e-5)
                    n+=len(out[0])
                    if a!='flat':
                        if p in diag:
                            intervention[mode+'-'+name][p]=clamp(m,mode,bank,sets[p],calibration[p],flip)
                        if mode=='primary':
                            alt=predict(decoded,bank,sets[p])
                            assert torch.isfinite(alt[0]).all() and torch.allclose(alt[0].sum(-1),torch.ones_like(alt[2]),atol=2.e-5)
                            store(extra/(p+'.pt'),alt)
                            baseline_n+=len(alt[0])
                allstats.append({k:v for k,v in result.items() if k!='metrics'}|dict(mode=mode,start=state['curve'][0]['val']['nll'],end=state['curve'][-1]['val']['nll'],nll=state['curve'][-1]['train_nll']))
                del m,opt,state
                gc.collect()
            print(mode,a,n,maxdiff,flush=True)
    write(R/'oracle.json',dict(code=sha(Path(__file__)),by_run=intervention))
    meta=dict(count=len(allstats),reloaded=n,decode_n=baseline_n,oracle_n=24*4*384,max_error=maxdiff,
        seconds=sum(x['seconds'] for x in allstats),peak=max(x['peak'] for x in allstats),bytes=sum(x.stat().st_size for x in P.rglob('resume.pt')),
        inputs=sum(x['inputs'] for x in allstats),answers=sum(x['training_answers'] for x in allstats),torch=torch.__version__,python=sys.version.split()[0],gpu=torch.cuda.get_device_name())
    print(meta)
    write(R/'replayed.json',dict(**meta,runs=allstats))
if __name__=='__main__':main()
