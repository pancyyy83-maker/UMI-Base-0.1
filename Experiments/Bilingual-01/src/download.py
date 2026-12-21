"""Fetch pinned, checksum-verified text data. No model files, credentials or executable downloads."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen
import hashlib
import json
import time

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT/'Data/raw'


def valid(path, size, sha):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest() == sha


def fetch(item):
    name, (repo, revision, source, size, digest) = item
    target = RAW/name
    if valid(target, size, digest):
        print(name, 'already verified')
        return
    partial = target.with_suffix('.part')
    url = source if repo == "ManyThings" else f'https://huggingface.co/datasets/{repo}/resolve/{revision}/{source}'
    for attempt in range(5):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset >= size:
            if valid(partial, size, digest):
                partial.replace(target)
                return
            partial.unlink()
            offset = 0
        try:
            headers = {'User-Agent': 'UMI-local-language-study/1.0', 'Accept-Encoding': 'identity'}
            if offset:
                headers['Range'] = f'bytes={offset}-'
            with urlopen(Request(url, headers=headers), timeout=60) as page:
                if page.status == 206:
                    if not page.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                        raise ValueError('Unexpected byte range')
                else:
                    offset = 0
                with partial.open('ab' if offset else 'wb') as dest:
                    while chunk := page.read(1024*1024):
                        dest.write(chunk)
            if valid(partial, size, digest):
                partial.replace(target)
                print('verified', name, size, digest, flush=True)
                return
        except (OSError, ValueError) as exc:
            print(name, type(exc).__name__, getattr(exc, 'code', ''), flush=True)
        time.sleep(2+attempt)
    raise OSError(f'Incomplete or corrupt file: {name}')


if __name__ == '__main__':
    RAW.mkdir(exist_ok=True, parents=True)
    sources = json.loads((ROOT/'configs/sources.json').read_bytes())
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch,sources.items()))
