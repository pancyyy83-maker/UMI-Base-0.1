import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from core import *
# Inputs to featurize() are only raw strings. No generator, parser or lexicon.
T=14
U=3
N=6
H=N*T*U
def split_story(s):
    chunks=[x.strip() for x in re.split(r'[。.!?！？]',s) if x.strip()]
    if not 2<=len(chunks)<=N:raise ValueError('正文需要 2 到 6 个短句。')
    return chunks+['']*(N-len(chunks))
def atoms(s):
    return list(re.finditer(r"[A-Za-z]+|[\u3400-\u9fff]|[0-9]+",s))
def encode_piece(text):
    e=tok.encode(text,add_special_tokens=False)
    if len(e.ids)>128:raise ValueError('单段超过 128 个词元。')
    return e.ids or [0],e.offsets
def featurize(passage,question,bank):
    q=[m.group().casefold() for m in atoms(question)]
    if not q:raise ValueError('问题不能为空。')
    qindex={}
    for t in range(len(q)):
        for w in range(1,min(len(q)-t,U)+1):qindex.setdefault(tuple(q[t:t+w]),t)
    feat=np.zeros((N,T),np.uint8)
    keys=np.zeros(H,np.int16)
    occur=np.zeros((H+1,N),np.uint8)
    codes={}; names=['']
    seq=[]
    for j,text in enumerate(split_story(passage)):
        seq.append(bank.setdefault(text,len(bank)))
        a=atoms(text)
        if not 1<=len(a)<=T and text:raise ValueError('每个短句须包含 1 到 14 个汉字或英文单词。')
        units=[m.group().casefold() for m in a]
        feat[j,:len(a)]=1
        for k,b in enumerate(a):
            for w in range(1,min(U,len(a)-k)+1):
                word=tuple(units[k:k+w])
                val=text[b.start():a[k+w-1].end()]
                if val not in codes:
                    codes[val]=len(names)
                    names.append(val)
                ix=(j*T+k)*U+w-1
                cid=codes[val]
                keys[ix]=cid
                occur[cid,j]=1
                if word in qindex:
                    level=2+(w-1)*4+min(3,4*qindex[word]//len(q))
                    for h in range(k,k+w):feat[j,h]=max(int(feat[j,h]),level)
    # Compare an unlabelled substring with all other clauses.
    edges=occur[keys].copy()
    edges[np.arange(H),np.arange(H)//(T*U)]=0
    return [np.array(seq,np.int32),np.int32(bank.setdefault(question,len(bank))),feat,keys,edges],names
@torch.no_grad()
def encode_bank(texts,model,chunk=192):
    t=time.perf_counter()
    records=[]
    for s in texts:
        ids,off=encode_piece(s)
        points=[max(i for i,(a,b) in enumerate(off) if a<m.end()) for m in atoms(s)[:T]]
        records.append((ids,points+[0]*(T-len(points))+[len(ids)-1]))
    seq=torch.empty((len(texts),T+1,512),dtype=torch.bfloat16,device='cpu')
    order=sorted(range(len(texts)),key=lambda j:len(records[j][0]))
    for k in range(0,len(order),chunk):
        sel=order[k:k+chunk]
        rows=[records[i] for i in sel]
        n=8*math.ceil(max(len(x[0]) for x in rows)/8)
        ids=torch.tensor([x+[0]*(n-len(x)) for x,_ in rows],device='cuda')
        at=torch.tensor([v for _,v in rows],device='cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h=model.token(ids)+model.position(torch.arange(n,device='cuda'))
            for b in model.blocks:h=b(h)
            h=model.final_norm(h)
        seq[sel]=h[torch.arange(len(sel),device='cuda')[:,None],at].to('cpu',dtype=torch.bfloat16)
        if k%(chunk*50)==0: print('cache',k,len(texts),round(time.perf_counter()-t,1),flush=True)
    print('cache MiB',seq.nbytes//1048576)
    return seq
def normalize(inputs):
    s,q,match,key,edges=inputs
    return s.long(),q.long(),match.long(),key.long(),edges.float()
def pack(rows,bank):
    items=[]; alphabets=[]
    for r in rows:
        features,names=featurize(r['passage'],r['question'],bank)
        items.append(features+[np.int16(names.index(r['answer']))])
        alphabets.append(names)
    return [torch.from_numpy(np.stack(arr)) for arr in zip(*items)],alphabets
def load_inputs():
    m=read(R/'features.json')
    assert m['audit']==sha(R/'audit.json') and m['code']==sha(Path(__file__))
    assert m['initial']==sha(source) and sha(D/'cache.pt')==m['sha']
    for key,stats in read(R/'data.json')['splits'].items():assert sha(D/(key+'.jsonl'))==stats['sha']
    return torch.load(D/'cache.pt',map_location='cpu',weights_only=True)
def main():
    assert not any(M.iterdir()) and not (D/'cache.pt').exists()
    assert read(R/'audit.json')['data']==sha(R/'data.json')
    model=backbone().cuda()
    bank={}
    sets={}
    total=0
    for k in ['train','val']+cfg['panels']:
        rows=list(lines(D/(k+'.jsonl')))
        sets[k],names=pack(rows,bank)
        if k in cfg['panels']: write(D/(k+'.vocab.json'),names)
        if k=='train':total=sum(len(tok.encode(r['passage']).ids)+len(tok.encode(r['question']).ids) for r in rows)
        print(k,len(bank),flush=True)
    t=time.perf_counter()
    h=encode_bank(list(bank),model)
    store(D/'cache.pt',dict(bank=h,sets=sets))
    write(R/'features.json',dict(code=sha(Path(__file__)),initial=sha(source),audit=sha(R/'audit.json'),sha=sha(D/'cache.pt'),text_count=len(bank),raw_train_tokens=total,seconds=time.perf_counter()-t))
if __name__=='__main__':main()
