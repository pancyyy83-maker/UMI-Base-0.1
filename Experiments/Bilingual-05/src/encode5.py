import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base5 import *
from contextlib import redirect_stdout
import io
def raw(text,q,bank):
    (ix,qi,match,ids,edges),v=featurize(text,q,bank)
    # Every raw substring is eligible, including partial names, function words and verbs.
    words=set()
    qa=atoms(q)
    for i,m in enumerate(qa):
        for w in range(min(len(qa)-i,U)):
            words.add(q[m.start():qa[i+w].end()].casefold())
    present=np.array([s.casefold() in words for s in v],dtype=np.uint8)
    return [ix,qi,match,ids,edges,present[ids]],v
def stack(features):
    return [torch.from_numpy(np.stack(a)) for a in zip(*features)]
def online(stories,model):
    assert len(stories)
    bank={}
    xs=[];names=[]
    for s,q in stories:
        x,v=raw(s,q,bank)
        xs.append(x);names.append(v)
    with redirect_stdout(io.StringIO()):h=encode_bank(list(bank),model)
    return h.cuda(),[x.cuda() for x in stack(xs)],names
def aligned(items,texts):
    # Training-only correspondence. No answer, predicate, role, or name list here.
    mapids=np.zeros((4,N,T*U),np.int16)
    for j in range(N):
        d={}
        for b in range(4):
            codes=items[b][3].reshape(N,T*U)[j]
            for pos,key in enumerate(codes):
                if key:
                    s=texts[b][int(key)]
                    mapids[b,j,pos]=d.setdefault(s,len(d)+1)
    return mapids
def main():
    assert not (D/'cache.pt').exists() and not any(M.iterdir())
    audit=read(R/'audit.json')
    assert audit['inputs']==sha(R/'data.json') and audit['code']==sha(P/'src/check_data.py')
    bank={};packs={};maps=[]
    extra={}
    for panel in read(R/'data.json')['splits']:
        rows=list(lines(D/(panel+'.jsonl')))
        data=[];alphabet=[]
        for r in rows:
            feat,v=raw(r['passage'],r['question'],bank)
            data.append(feat+[np.int16(v.index(r['answer']))])
            alphabet.append(v)
        if panel=='train':
            for j in range(0,len(rows),4):maps.append(aligned(data[j:j+4],alphabet[j:j+4]))
        else:
            f=D/(panel+'.vocab.json')
            write(f,alphabet)
            extra[panel]=[sha(f),sha(R/(panel+'-events.json'))]
        packs[panel]=stack(data)
        print(panel,len(bank),flush=True)
    t=time.perf_counter()
    h=encode_bank(list(bank),backbone().cuda())
    archive=D/'cache.pt'
    store(archive,dict(bank=h,sets=packs,align=torch.from_numpy(np.stack(maps)),reverse=torch.tensor(read(D/'switch.json'),dtype=torch.bool)))
    write(R/'features.json',dict(cache=sha(archive),origin=sha(source),audit=sha(R/'audit.json'),code=sha(Path(__file__)),extra=extra,bank=len(bank),seconds=time.perf_counter()-t))
def load_data():
    meta=read(R/'features.json')
    data=read(R/'data.json')
    assert data['protocol']==sha(C/'plan.md') and data['config']==sha(C/'plan.json')
    assert data['code']==sha(P/'src/worlds.py') and data['switch']==sha(D/'switch.json')
    assert data['manual']==sha(C/'manual.json') and data['names']==sha(D/'names.json')
    assert data['base']==sha(FOUR/'src/dataset.py')
    assert meta['audit']==sha(R/'audit.json') and meta['origin']==sha(source)
    assert meta['code']==sha(Path(__file__)) and meta['cache']==sha(D/'cache.pt')
    assert read(R/'audit.json')['inputs']==sha(R/'data.json')
    for panel,d in data['splits'].items():
        assert d['sha']==sha(D/(panel+'.jsonl'))
        if panel!='train':
            assert meta['extra'][panel]==[sha(D/(panel+'.vocab.json')),sha(R/(panel+'-events.json'))]
    x=torch.load(D/'cache.pt',map_location='cpu',weights_only=True)
    return x['bank'].cuda(),{k:[z.cuda() for z in p] for k,p in x['sets'].items()},x['align'].cuda(),x['reverse'].cuda()
if __name__=='__main__':main()
