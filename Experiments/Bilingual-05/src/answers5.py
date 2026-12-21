import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base5 import *
from encode5 import online
from restore5 import restore
from metrics5 import tops,orientation,data_for,openpt
from scoring import generate,prompt_ids
from base import norm
from train5 import predict
def collect(rows,model):
    bank,features,vocab=online(rows,model)
    return bank,[*features,torch.zeros(len(vocab),dtype=torch.int16,device='cuda')],vocab
def extract(m,batch,flip):
    bank,pack,vocab=batch
    res=predict(m,bank,pack)
    p,first,gate=res[:3]
    if not torch.allclose(p.sum(1),torch.ones_like(gate),atol=1.e-5):raise ValueError('正文中找不到可用的片段对。')
    ids=p.argmax(1).tolist()
    mid=first.argmax(1).tolist()
    out=[dict(answer=v[k],first=v[i],score=float(q[k]),gate=float(g)) for v,k,i,q,g in zip(vocab,ids,mid,p,gate)]
    if len(res)==4:
        slots=tops(res[3],dict(key=pack[3].long().cpu().view(len(ids),N,T*U)))
        if flip:slots=slots.flip(2)
        for r,w,ids in zip(out,vocab,slots.tolist()):
            r['roles']=[[w[i],w[j]] for i,j in ids if i and j]
    return out
def free(model,rows):
    prompts=[prompt_ids(tok,[],r['passage']+(' ' if r['language']=='en' else '')+r['question'],232) for r in rows]
    ans=[None]*len(rows)
    order=sorted(range(len(rows)),key=lambda j:len(prompts[j]))
    for k in range(0,len(order),48):
        which=order[k:k+48]
        for j,v in zip(which,generate(model,[prompts[i] for i in which],limit=24,temp=0.)):
            ans[j]=dict(**v,exact=norm(rows[j]['answer'])==norm(v['text']),contains=norm(rows[j]['answer']) in norm(v['text']))
    return ans
def main():
    checks=read(C/'manual.json')
    raw=[dict(passage=p,question=q,answer=y,language='en' if re.match(r'[A-Za-z]',p) else 'zh') for p,q,y in checks]
    lm=backbone().cuda()
    manual=collect([(p,q) for p,q,_ in checks],lm)
    val=data_for('val')
    report={}
    for mode in ['primary','Joint','Decode']:
        for arm in (cfg['arms'] if mode=='primary' else cfg['arms'][1:]):
            for seed in cfg['seeds']:
                m=restore(mode,arm,seed)
                key=f'{arm}-{seed}'
                folder=(P if mode=='primary' else P/mode)/'Logs'/key
                flip=orientation(openpt(folder/'val.pt')[3],val) if arm!='flat' else False
                answer=extract(m,manual,flip)
                report[mode+'-'+key]=answer
                del m
    before=free(lm,raw)
    mix=[v['text'] for v in before]
    path=TWO/'Models/short/best.pt'
    assert sha(path)==read(TWO/'Reports/serving.json')['sha']
    m=backbone()
    m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'])
    short=free(m.cuda().eval(),raw)
    write(R/'manual.json',dict(cases=checks,outputs=report,mix=before,short=short,program=sha(Path(__file__))))
    print('manual', {k:sum(t['answer']==case[2] for t,case in zip(v,checks)) for k,v in report.items() if 'paired' in k},flush=True)
    rows=[r for p in cfg['panels'] for r in lines(D/(p+'.jsonl'))]
    t=time.perf_counter()
    answers=free(lm,rows)
    stats=dict(n=len(rows),exact=sum(v['exact'] for v in answers),pairs=sum(x['exact'] and y['exact'] for x,y in zip(answers[::2],answers[1::2])),
               contains=sum(v['contains'] for v in answers),seconds=time.perf_counter()-t)
    write(R/'free.json',dict(**stats,weights=sha(source),panels=cfg['panels'],records=answers))
    print(stats,flush=True)
if __name__=='__main__':main()
