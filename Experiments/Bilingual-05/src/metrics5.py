import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base5 import *
from collections import Counter
panels=cfg['panels']
seeds=cfg['seeds']
arms=cfg['arms']
def openpt(path):
    return torch.load(path,map_location='cpu',weights_only=True)
def tbl(xs):return ['| '+' | '.join(xs)+' |','|'+'---|'*len(xs)]
def line(xs):return '| '+' | '.join(map(str,xs))+' |'
def page(name,txt):(R/name).write_text('\n'.join(txt)+'\n',encoding='utf8')
def data_for(p):
    rows=list(lines(D/(p+'.jsonl')))
    events=read(R/(p+'-events.json'))
    vocab=read(D/(p+'.vocab.json'))
    key=np.zeros((len(rows),N,T*U),np.int32)
    gold=np.zeros((len(rows),N,2),np.int32)
    for j,row in enumerate(rows):
        code,words=featurize(row['passage'],row['question'],{})
        assert words==vocab[j]
        key[j]=code[3].reshape(N,T*U)
        for z,(a,verb,b) in enumerate(events[j]):
            gold[j,z]=[words.index(a),words.index(b)]
            assert gold[j,z,0] in key[j,z] and gold[j,z,1] in key[j,z]
    ans=np.array([v.index(r['answer']) for v,r in zip(vocab,rows)])
    mid=np.array([v.index(r['mid']) for v,r in zip(vocab,rows)])
    return dict(rows=rows,events=events,vocab=vocab,key=torch.from_numpy(key).long(),gold=torch.from_numpy(gold).long(),ans=ans,mid=mid)
def tops(slot,info):
    key=info['key']
    scores=torch.zeros(len(slot),N,2,H+1)
    scores.scatter_add_(-1,key.unsqueeze(-2).expand(-1,-1,2,-1),slot)
    return scores.argmax(-1)
def orientation(slot,info):
    z=tops(slot,info)
    return bool((z.flip(2)==info['gold']).sum()>(z==info['gold']).sum())
def same_index(x,y):
    # Per-clause distributions are matched by exact span text, including non-names.
    a=np.zeros((len(x['rows']),H+1),np.int64)
    for k,(v,w) in enumerate(zip(x['vocab'],y['vocab'])):
        m={s:i for i,s in enumerate(w)}
        a[k,:len(v)]=[m.get(s,0) for s in v]
    return torch.from_numpy(a)
def state_overlap(x,y,ix,iy,mapping):
    m=mapping[:,None,:].expand(-1,N,-1).gather(2,ix['key'])
    def merge(slot,key):
        s=torch.zeros(len(slot),N,2,H+1)
        return s.scatter_add_(-1,key.unsqueeze(2).expand(-1,-1,2,-1),slot)
    a,b=merge(x,m),merge(y,iy['key'])
    return float((1.-(a*b).sqrt().sum(-1)).clamp_min(0).mean())
def as_text(ids,vocab):
    return np.array([v[i] for v,i in zip(vocab,ids)],dtype=object)
def performance(out,info,rev=False):
    y=info['ans']
    p,first,g=[q.numpy() for q in out[:3]]
    a=p.argmax(1);q=first.argmax(1)
    z=np.arange(len(y))
    ok=(a==y)
    pair=ok.reshape(-1,2).all(1)
    r=info['rows']
    target=info['mid']
    pred=as_text(a,info['vocab'])
    msg=as_text(q,info['vocab'])
    mx=p.max(1)
    ece=sum(abs((mx-ok)[np.minimum((mx*10).astype(int),9)==k].sum()) for k in range(10))/len(y)
    s=dict(n=len(y),accuracy=float(ok.mean()),pair=float(pair.mean()),both=int(pair.sum()),zh=int(pair[::2].sum()),en=int(pair[1::2].sum()),
           both_steps=int((ok&(q==target)).reshape(-1,2).all(1).sum()),mid=float((q==target).mean()),gate=float(g.mean()),changed=float((pred[::2]!=pred[1::2]).mean()),
           nll=float(-np.log(np.maximum(p[z,y],1.e-30)).mean()),brier=float((1+(p*p).sum(1)-2*p[z,y]).mean()),ece=float(ece))
    for l in ['first','second']:
        mask=np.array([row['layer']==l for row in r[::2]])
        s[l]=int(pair[mask].sum())
    rec=dict(answers=pred.tolist(),intermediate=msg.tolist(),confidence=mx.tolist())
    if len(out)==4:
        roles=tops(out[3],info)
        if rev:roles=roles.flip(2)
        rm=roles==info['gold']
        chosen=np.array([[[v[int(i)],v[int(j)]] for i,j in k] for k,v in zip(roles.tolist(),info['vocab'])],object)
        rec['slots']=chosen.tolist()
        eq=rm.all(2)
        s.update(role=float(rm.float().mean()),edge=float(eq.float().mean()),graph=float(eq.all(1).float().mean()),
            distinct=float((roles[:,:,0]!=roles[:,:,1]).float().mean()),
            graph_zh=float(eq.reshape(-1,2,N)[::2].float().mean()),graph_en=float(eq.reshape(-1,2,N)[1::2].float().mean()))
        actual=np.array(info['events'],dtype=object)
        mask=(actual[::2,:,0]!=actual[1::2,:,0])&(actual[::2,:,1]==actual[1::2,:,1])
        if mask.any():
            s['swap_sensitivity']=float(((chosen[::2]==chosen[1::2,:,::-1]).all(2)&(chosen[::2,:,0]!=chosen[::2,:,1]))[mask].mean())
            s['swap_correct']=float((eq[::2]&eq[1::2]).numpy()[mask].mean())
    return s,pair,rec
def compare(x):
    delta=x.mean(0)
    sims=np.random.default_rng(8720).integers(0,len(delta),(5000,len(delta)))
    return dict(mean=float(x.mean()),ci=np.quantile(delta[sims].mean(1),[.025,.975]).tolist(),seeds=x.mean(1).tolist())
def main(mode='primary'):
    assert mode in ['primary','Joint','Decode']
    directory=P if mode=='primary' else P/mode
    target=R if mode=='primary' else directory
    arms=cfg['arms'] if mode=='primary' else cfg['arms'][1:]
    data={k:data_for(k) for k in ['val',*panels]}
    aliases={k:same_index(data['active'],data[k]) for k in ['passive','cleft','object']}
    measures={}; match={}; aligned={}; guesses={};avg={};ar={}
    for a in arms:
        mat=[]
        for s in seeds:
            name=f'{a}-{s}'
            folder=directory/'Logs'/name
            gain=orientation(openpt(folder/'val.pt')[3],data['val']) if a!='flat' else False
            measures[name]={};flags={}; answers={}; stat=dict(reverse_calibration=gain)
            for p in panels:
                out=openpt(folder/(p+'.pt'))
                score,mask,rec=performance(out,data[p],gain)
                measures[name][p]=score
                flags[p]=mask
                answers[p]=rec
                if p=='active' and a!='flat':src=out[3]
                if p in aliases and a!='flat':
                    stat[p+'_H2']=state_overlap(src,out[3],data['active'],data[p],aliases[p])
                    a1=np.array(answers['active']['slots'],object)
                    a2=np.array(rec['slots'],object)
                    stat[p+'_unchanged']=float((a1==a2).all(2).mean())
            flags['four']=flags['active']&flags['passive']
            flags['six']=flags['four']&flags['cleft']
            flags['ten']=flags['six']&flags['object']&flags['mixed']
            exact=np.asarray([all(Counter(tok.encode(data[z]['rows'][i]['passage']).ids)==Counter(tok.encode(data[z]['rows'][i+1]['passage']).ids) for z in ('active','passive','cleft')) for i in range(0,len(data['active']['rows']),2)])
            stat['bpe_six']=int(flags['six'][exact].sum());stat['bpe_n']=int(exact.sum())
            for key in ['four','six','ten']:
                v=flags[key]
                stat[key]=[int(v.sum()),int(v[::2].sum()),int(v[1::2].sum())]
            for k in ['active','passive','cleft']:
                z=np.array(answers[k]['intermediate'])==np.array([v['mid'] for v in data[k]['rows']])
                if k=='active':tight=flags['six'].copy()
                tight &= z.reshape(-1,2).all(1)
            stat['six_both_steps']=int(tight.sum())
            aligned[name]=stat
            mat.append(flags)
            write(folder/'answers.json',answers)
        match[a]={p:np.array([m[p] for m in mat],float) for p in mat[0]}
        avg[a]={p:float(m.mean()) for p,m in match[a].items()}
        if a!='flat':
            ar[a]={p:{q:float(np.mean([measures[f'{a}-{s}'][p][q] for s in seeds])) for q in ['role','edge','graph','distinct','mid','nll']} for p in panels}
        print(a,[round(q*100,2) for q in avg[a].values()],flush=True)
    deltas={p:{a:compare(match['paired'][p]-match[a][p]) for a in arms[:-1]} for p in match['paired']}
    primary=deltas['six']['augment']
    absolute=[float(match['paired']['six'][:,i::2].mean()) for i in range(2)]
    success=bool(min(absolute)>=.5 and min(primary['seeds'])>0 and primary['mean']>=.05 and primary['ci'][0]>0)
    write(target/'summary.json',dict(avg=avg,role=ar,individual=measures,aligned=aligned,comparisons=deltas,absolute=absolute,passed=success,code=sha(Path(__file__))))
if __name__=='__main__':main(*sys.argv[1:])
