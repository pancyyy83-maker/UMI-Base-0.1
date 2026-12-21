"""Check the actual split files for document, instruction and labeling overlap."""
import sys, hashlib, json, itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from make_sft import norm
from sft_data import read_split
from streams import ROOT,write_json
from dialog import ASSISTANT, END


def require_disjoint(sets):
    for a,b in itertools.combinations(sets,2):
        assert not sets[a].intersection(sets[b]), (a,b)


def main():
    parts = ['train','val','test']
    report = {}
    for lang in ('zh','en'):
        ids = {}
        paragraphs = {}
        for part in parts:
            ids[part], paragraphs[part] = set(),set()
            path = ROOT/'Data/documents'/f'{lang}_{part}.jsonl'
            for line in path.open(encoding='utf8'):
                row = json.loads(line)
                assert row['id'] not in ids[part]
                ids[part].add(row['id'])
                for text in row['text'].splitlines():
                    h=hashlib.blake2b(text.casefold().encode(),digest_size=16).digest()
                    assert h not in paragraphs[part]
                    paragraphs[part].add(h)
        require_disjoint(ids)
        require_disjoint(paragraphs)
        report[lang] = {p:dict(articles=len(ids[p]),paragraphs=len(paragraphs[p])) for p in parts}
    inputs,groups,queries={},{},{}
    for part in parts:
        inputs[part],groups[part],queries[part]=set(),set(),set()
        for row in read_split(part):
            start = row['start']
            assert row['ids'][start-1]==ASSISTANT and row['ids'][-1]==END and len(row['ids'])<=257
            inputs[part].add(tuple(row['ids'][:start]))
            groups[part].add((row['source'],row['group']))
            queries[part].add(norm(row['turns'][-1][0]))
    for sets in (inputs,groups,queries):
        require_disjoint(sets)
    report['sft'] = {p:dict(groups=len(groups[p]),queries=len(queries[p])) for p in parts}
    report['cross_split_exact_matches'] = 0
    print(report)
    write_json(ROOT/'Reports/isolation.json',report)


if __name__=='__main__':
    main()
