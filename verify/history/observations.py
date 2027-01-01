"""Collect diagnostic CI artifacts without counting replays as independent samples."""
from collections import Counter
import json
from pathlib import Path
import sys


def collect(root):
    seen={}
    for path in sorted(Path(root).glob('*/traces.jsonl')):
        sha=(path.parent/'product').read_text().strip()
        for line in path.read_text().splitlines():
            row=json.loads(line)
            key=(sha,row['seed'])
            if key in seen:
                raise ValueError(f'duplicate observation {key}')
            seen[key]=row
    return seen


def main(root):
    rows=collect(root)
    print(Counter(sha for sha,_ in rows))
    print(Counter(row['rule'] for row in rows.values()))
    print('runner seconds',round(sum(row['seconds'] for row in rows.values()),1))
    examples=set()
    for (_,seed),row in sorted(rows.items()):
        key=(row['family'],row['rule'])
        if key[1]=='pass' or key in examples:
            continue
        examples.add(key)
        same=sum(result==key[1] for result,_,_ in row.get('proof',[]))
        print(seed,*key, f'{same}/3' if 'proof' in row else 'unconfirmed',
              row.get('small',row['steps'][:row['index']+1]),row['detail'][:220])


if __name__=='__main__':
    main(sys.argv[1])
