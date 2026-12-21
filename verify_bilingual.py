"""Check bilingual public files, reproduce answer counts and optionally install verified checkpoints."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parent
EX=ROOT/'Experiments'
B=EX/'Bilingual-05'
META=EX/'BILINGUAL-RELEASE.json'

def require(ok,message):
    if not ok: raise ValueError(str(message))

def load(p):
    return json.loads(p.read_bytes())

def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def dest(name):
    rel=PurePosixPath(name)
    require(name==rel.as_posix() and not rel.is_absolute() and not set(rel.parts)&{'..','.'}
        and ':' not in name and '\\' not in name, 'Unexpected path '+name)
    path=ROOT.joinpath(*rel.parts).resolve()
    require(path.is_relative_to(ROOT) and path!=ROOT, 'Path outside checkout')
    return path

def verify_files():
    n=0
    for line in (ROOT/'PUBLIC-SHA256.txt').read_text(encoding='utf8').splitlines():
        stamp,name=line.split('  ',1)
        if not name.startswith(('Experiments/Bilingual-','Experiments/BILINGUAL','verify_bilingual','replay_bilingual','train_bilingual')):continue
        require(digest(dest(name))==stamp,name)
        n+=1
    require(n>0,'Missing bilingual files')
    print(f'Verified {n} published bilingual files.')

def pair_counts(data,pred,fresh):
    flags={}
    count=0
    for k,refs in data.items():
        guess=pred[k] if fresh else pred[k]['answers']
        ok=[r['answer']==a for r,a in zip(refs,guess,strict=True)]
        count+=len(ok)
        flags[k]=[a and b for a,b in zip(ok[::2],ok[1::2],strict=True)]
    def both(*names):
        return [all(v) for v in zip(*(flags[k] for k in names),strict=True)]
    flags['four']=both('active','passive')
    flags['six']=both('four','cleft')
    if fresh:flags['new_six']=both('four','front')
    else:flags['ten']=both('six','object','mixed')
    return flags,count

def check_scores():
    plan=load(B/'configs/plan.json')
    main={k:list(map(json.loads,(B/'Data'/(k+'.jsonl')).read_text(encoding='utf8').splitlines())) for k in plan['panels']}
    original=load(B/'Data/names.json')
    sets=[{name for lang in group.values() for name in lang} for group in original.values()]
    fresh=load(B/'Fresh/cases.json')
    sets.append({name for lang in fresh['pool'].values() for name in lang})
    require(len(set.union(*sets))==sum(map(len,sets)),'Training / validation / test name overlap')
    lock=load(B/'Fresh/lock.json')
    test=load(B/'Fresh/results.json')
    require(lock['inputs']==digest(B/'Fresh/cases.json') and test['lock']==digest(B/'Fresh/lock.json'),'Fresh input fingerprint')
    total=new=0
    for where in ('primary','Joint','Decode'):
        base=B if where=='primary' else B/where
        report=load((B/'Reports' if where=='primary' else base)/'summary.json')
        out={}
        for arm in plan['arms'][int(where!='primary'):]:
            values=[]
            for seed in plan['seeds']:
                key=f'{arm}-{seed}'
                pred=load(base/'Logs'/key/'answers.json')
                masks,n=pair_counts(main,pred,False)
                total+=n
                values.append(masks)
                for k,mask in masks.items():
                    counts=[sum(mask),sum(mask[::2]),sum(mask[1::2])]
                    if k in main:
                        rec=report['individual'][key][k]
                        require(counts==[rec[q] for q in ['both','zh','en']],(where,key,k))
                    else:require(counts==report['aligned'][key][k],(where,key,k))
                if where=='Decode':continue
                pred2=load(B/'Fresh'/(where+'-'+key+'.json'))['outputs']
                extra,n=pair_counts(fresh['tests'],pred2,True)
                new+=n
                rec=test['reports'][where]['runs'][key]
                for k,mask in extra.items():
                    require(sum(mask)==rec[k],(where,key,k))
                require([sum(extra['six'][i::2]) for i in (0,1)]==[rec['zh'],rec['en']],key)
            for k in values[0]:
                rate=sum(sum(v[k]) for v in values)/sum(len(v[k]) for v in values)
                require(math.isclose(rate,report['avg'][arm][k],abs_tol=1e-12),(where,arm,k))
            if where!='Decode':
                rep=test['reports'][where]
                for k,v in rep['means'][arm].items():
                    denom=128 if k in ('zh','en') else 256
                    score=sum(rep['runs'][f'{arm}-{s}'][k] for s in plan['seeds'])/(denom*len(values))
                    require(math.isclose(score,v,abs_tol=1e-12),(where,arm,k))
                out[arm]=round(rep['means'][arm]['six']*100,2)
        if out:print(where,'fresh six-answer accuracy (%)',out)
    require((total,new)==(134784,82944),'Missing runs')
    print('Recomputed pair scores from',total,'original and',new,'fresh predictions.')

def check_archive(path,asset,restore):
    require(path.stat().st_size==asset['size'] and digest(path)==asset['sha256'],path)
    with zipfile.ZipFile(path) as archive:
        files=asset['files']
        require(sorted(archive.namelist())==sorted(files),'Incorrect ZIP members')
        for name,stamp in files.items():
            require(re.fullmatch(r'Experiments/(?:Bilingual-02/Models/(?:mix|short)/best|Bilingual-05/(?:Joint/)?Models/[a-z]+-(?:17|41|73)/resume)\.pt',name),name)
            target=dest(name)
            with archive.open(name) as stream:
                require(hashlib.file_digest(stream,'sha256').hexdigest()==stamp,name)
            if not restore:continue
            if target.exists():
                require(digest(target)==stamp,'Existing checkpoint differs: '+name)
                continue
            target.parent.mkdir(exist_ok=True,parents=True)
            with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as fh:
                tmp=Path(fh.name)
                try:
                    with archive.open(name) as member:shutil.copyfileobj(member,fh)
                except BaseException:
                    fh.close()
                    tmp.unlink(missing_ok=True)
                    raise
            try:
                require(digest(tmp)==stamp,name)
                if os.name=='nt':
                    # On Windows rename is atomic and refuses an existing destination.
                    tmp.rename(target)
                else:
                    with tmp.open('rb') as src, target.open('xb') as dst:
                        try:shutil.copyfileobj(src,dst)
                        except BaseException:
                            dst.close()
                            target.unlink(missing_ok=True)
                            raise
                require(digest(target)==stamp,name)
            finally:tmp.unlink(missing_ok=True)
    print('Restored or verified' if restore else 'Verified',asset['name'],len(files),'checkpoints.')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--assets',type=Path,help='Local directory containing one or more bilingual release ZIP files')
    ap.add_argument('--restore',action='store_true',help='Restore matching assets without overwriting files')
    ap.add_argument('--checkpoints',action='store_true',help='Require all 29 restored checkpoint files')
    args=ap.parse_args()
    if args.restore and not args.assets:ap.error('--restore requires --assets')
    verify_files()
    check_scores()
    assets=load(META)['assets']
    if args.assets:
        found=False
        for asset in assets:
            local=args.assets/asset['name']
            if local.is_file():
                check_archive(local,asset,args.restore)
                found=True
        require(found,'No matching bilingual release ZIPs found')
    if args.checkpoints:
        entries={name:stamp for a in assets for name,stamp in a['files'].items()}
        require(len(entries)==29,'Wrong checkpoint count')
        for name,stamp in entries.items():require(digest(dest(name))==stamp,name)
        print('Verified 29 extracted checkpoints.')

if __name__=='__main__':main()
