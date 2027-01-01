"""Merge timing rows from downloaded artifacts. Keep invalid attempts out of allocation."""
import sys
from pathlib import Path
from collections import Counter
root, finish = map(Path,sys.argv[1:])
observed=Counter()
for base,pattern in [(root,'held-*'), (finish,'finish-*')]:
    for shard in sorted(base.glob(pattern)):
        if shard.name in ['finish-marker','finish-sessions']:
            continue
        for row in (shard/'results.tsv').read_text().splitlines():
            name,suite,trial,rc,elapsed=row.split('\t')
            if name=='baseline': continue
            if base==root and (name=='hA4' or (suite=='real' and name in ('hE1','hE2','hE4','hE7R'))): continue
            observed[name,suite,trial]+=1
            print(row)
assert all(n==1 for n in observed.values())
