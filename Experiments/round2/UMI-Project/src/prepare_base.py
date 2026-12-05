"""Copy only the explicitly used, verified round-one dependencies into round two."""
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parents[2] / 'UMI-Project'
FILES = {**{f'src/{name}': f'src/architecture/{name}' for name in ('network.py','candidate.py','model_factory.py')},
         'Data/tokens/tokenizer.json':'Data/tokenizer.json',
         'Data/tokens/natural_full_train.bin':'Data/natural_train.bin',
         'Data/tokens/natural_val.bin':'Data/natural_val.bin',
         'Data/Project-Gutenberg-License.md':'Data/Project-Gutenberg-License.md'}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    manifest = {name:h for h,name in (line.split('  ',1) for line in (BASE/'MANIFEST.sha256').read_text(encoding='utf-8').splitlines())}
    record = {}
    for name, dest in FILES.items():
        source, target = BASE/name, ROOT/dest
        if digest(source)!=manifest[name]:
            raise ValueError(f'Round-one dependency changed: {name}')
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and digest(target)!=manifest[name]:
            raise ValueError(f'Round-two dependency already differs: {dest}')
        if not target.exists():
            shutil.copyfile(source,target)
        record[dest]={'source':name,'sha256':digest(target)}
    data=json.loads((BASE/'Data/data_manifest.json').read_text(encoding='utf-8'))
    summary={'round1_manifest_sha256':digest(BASE/'MANIFEST.sha256'),'dependencies':record,
             'natural_sources':data['sources'],'natural_validation_chapter_offsets':data['streams']['natural_val']['document_offsets']}
    (ROOT/'Data/base-source.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print('Verified and staged',len(record),'dependencies')


if __name__=='__main__':
    main()
