"""Check saved top answers against source labels, file hashes, code and report links. CPU only."""
from pathlib import Path
import sys,re,hashlib,json
P=Path(__file__).resolve().parents[1]
R=P/'Reports'
D=P/'Data'
def read(p):return json.loads(p.read_bytes())
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def evaluate(gold,answers,fresh):
    pair={};n=0
    for k,ref in gold.items():
        pred=answers[k] if fresh else answers[k]['answers']
        ok=[a['answer']==b for a,b in zip(ref,pred,strict=True)]
        n+=len(ok)
        pair[k]=[a and b for a,b in zip(ok[::2],ok[1::2],strict=True)]
    def both(*keys):return [all(v) for v in zip(*(pair[k] for k in keys),strict=True)]
    pair['four']=both('active','passive')
    pair['six']=both('four','cleft')
    if fresh:pair['new_six']=both('four','front')
    else:pair['ten']=both('six','object','mixed')
    return pair,n
def main():
    assert __debug__,'run with standard checks'
    for p in (P/'src').glob('*.py'):compile(p.read_bytes(),p.name,'exec')
    files=read(R/'data.json');pre=read(R/'prior.json');meta=read(R/'features.json')
    assert digest(P.parent/'Bilingual-02'/'Models'/'mix'/'best.pt')==meta['origin']
    assert digest(P.parent/'Bilingual-02'/'Models'/'short'/'best.pt')==read(P.parent/'Bilingual-02'/'Reports'/'serving.json')['sha']
    assert digest(D/'cache.pt')==meta['cache']
    assert digest(P/'configs'/'plan.json')==files['config']
    assert digest(P/'configs'/'plan.md')==files['protocol']
    assert digest(P/'configs'/'manual.json')==files['manual']
    assert digest(D/'names.json')==files['names']
    assert digest(R/'data.json')==read(R/'audit.json')['inputs']
    assert digest(R/'audit.json')==meta['audit']
    for name,source in [('manual','answers5'),('oracle','replay5'),('intervention','intervention5'),('depth','depth5')]:
        d=read(R/(name+'.json'))
        assert d.get('code',d.get('program'))==digest(P/'src'/(source+'.py'))
    chat=read(R/'chat.json')
    assert digest(P/'src'/'chat5.py')==chat['code'] and digest(P/'configs'/'chat.json')==chat['questions']
    for k,group in chat['models'].items():
        assert len(group['records'])==12 and group['checkpoint']==digest(P.parent/'Bilingual-02'/'Models'/k/'best.pt')
    rows={};training=set()
    for k,obj in files['splits'].items():
        path=D/(k+'.jsonl')
        assert digest(path)==obj['sha']
        records=list(map(json.loads,path.read_text(encoding='utf8').splitlines()))
        assert len(records)==obj['records']
        if k=='train':training={(r['passage'],r['question']) for r in records}
        else:
            assert all((r['passage'],r['question']) not in training for r in records)
            if k!='val':rows[k]=records
    total=0
    for d in (P,P/'Decode',P/'Joint'):
        score=read((R if d==P else d)/'summary.json')
        assert score['code']==digest(P/'src'/'metrics5.py')
        for name,val in score['individual'].items():
            log=d/'Logs'/name
            flags,n=evaluate(rows,read(log/'answers.json'),False)
            total+=n
            for k,mask in flags.items():
                counts=[sum(mask),sum(mask[::2]),sum(mask[1::2])]
                if k in rows:assert counts==[val[k][s] for s in ['both','zh','en']]
                else:assert counts==score['aligned'][name][k]
    f=P/'Fresh';lock=read(f/'lock.json');fresh=read(f/'results.json');cases=read(f/'cases.json')
    assert digest(f/'lock.json')==fresh['lock'] and lock['code']==digest(P/'src'/'fresh5.py')
    assert digest(P/'configs'/'fresh.md')==lock['protocol'] and digest(f/'cases.json')==lock['inputs']
    original={w for group in read(D/'names.json').values() for lang in group.values() for w in lang}
    novel={w for lang in cases['pool'].values() for w in lang}
    assert len(novel)==256 and not novel.intersection(original)
    checks=0
    for name,sha in lock['models'].items():
        mode,key=name.split('-',1)
        root=P if mode=='primary' else P/'Joint'
        assert digest(root/'Models'/key/'resume.pt')==sha==read(root/'Logs'/key/'done.json')['checkpoint']
        pred=read(f/(name+'.json'))['outputs']
        flags,n=evaluate(cases['tests'],pred,True)
        checks+=n
        ref=fresh['reports'][mode]['runs'][key]
        for k,v in flags.items():assert sum(v)==ref[k]
        assert sum(flags['six'][::2])==ref['zh'] and sum(flags['six'][1::2])==ref['en']
    assert checks==27*3072 and total==39*3456
    for fn in [P/'README.md',*R.glob('*.md'),f/'scores.md']:
        for url in re.findall(r'\]\(([^)\n]+)\)',fn.read_text(encoding='utf8')):
            target=(fn.parent/url.split('#')[0]).resolve()
            assert target==R/'verified.json' or target.exists(),(fn,url)
    assert len(pre)>0
    for k,sha in pre.items():
        assert digest(P.parent/k)==sha,k
    # Hash outputs except machine-specific font caches and this manifest.
    path=R/'verified.json'
    listed={p.relative_to(P).as_posix():digest(p) for p in sorted(P.rglob('*')) if p.is_file() and
             p!=path and 'plot' not in p.parts and '__pycache__' not in p.parts and p.name not in ('task_plan.md','progress.md')}
    obj=dict(prior=len(pre),models=len(lock['models']),checked_answers=total,fresh_answers=checks,files=len(listed),sha256=listed)
    if path.exists():
        existing=read(path)
        for k,h in existing['sha256'].items():assert listed.get(k)==h,k
    else:path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print({k:v for k,v in obj.items() if k!='sha256'},'OK')
if __name__=='__main__':main()
