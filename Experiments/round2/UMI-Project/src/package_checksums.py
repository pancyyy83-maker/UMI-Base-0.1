"""Write or verify the portable release SHA-256 manifest, including trained weights."""
import argparse
import hashlib
from pathlib import Path


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=['write','verify']); cli.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]); args=cli.parse_args()
    root=args.root.resolve(); manifest=root/'MANIFEST.sha256'
    paths=sorted(p for p in root.rglob('*') if p.is_file() and p!=manifest and '__pycache__' not in p.parts)
    lines=[file_hash(p)+'  '+p.relative_to(root).as_posix() for p in paths]
    if args.mode=='write':
        manifest.write_bytes(('\n'.join(lines)+'\n').encode('utf-8'))
    elif manifest.read_text(encoding='utf-8').splitlines()!=lines:
        raise SystemExit('Package differs from MANIFEST.sha256')
    print(f'{args.mode}: {len(paths)} files, {sum(p.stat().st_size for p in paths):,} bytes excluding manifest. Manifest SHA-256 {file_hash(manifest)}')


if __name__=='__main__':
    main()
