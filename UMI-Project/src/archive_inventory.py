"""Read archive bytes and ZIP CRCs; never execute archived models or programs."""
import argparse
import csv
import hashlib
import json
import zipfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    issues, archives, rows = [], [], []
    for path in sorted(args.source.rglob('*')):
        if not path.is_file():
            continue
        name = path.relative_to(args.source).as_posix()
        try:
            data = path.read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            if path.suffix.lower() == '.zip':
                with zipfile.ZipFile(path) as z:
                    bad = z.testzip()
                    archives.append({'path':name, 'entries':len(z.infolist()), 'bad_member':bad})
                    if bad:
                        issues.append([name, f'CRC: {bad}'])
            rows.append((name, len(data), sha))
        except Exception as e:
            issues.append([name,str(e)])
    with (args.out/'archive-files.csv').open('w',encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f); w.writerow(('archive_relative_path','bytes','sha256')); w.writerows(rows)
    result = {'source':str(args.source), 'readable_files':len(rows),
              'unique_sha256':len({row[2] for row in rows}),
              'bytes':sum(row[1] for row in rows),'archives':archives,'errors':issues}
    (args.out/'archive-inspection.json').write_text(json.dumps(result, indent=2, ensure_ascii=False),encoding='utf-8')
    print(json.dumps(result, ensure_ascii=True))


if __name__=='__main__':
    main()
