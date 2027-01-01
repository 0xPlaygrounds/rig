"""Print Wilson intervals only after reconciling judgments with original and witness logs."""
import math
from pathlib import Path
import sys

sha = 'd9efdc286c8981c91ffd7961ee8406a489d5c71c'
base = Path(__file__).parent


def rows(path):
    return [line.split('\t') for line in path.read_text().splitlines()]


def interval(k, n):
    z = 1.959963984540054
    p = k / n
    c = (k + z*z / 2) / (n + z*z)
    h = z * math.sqrt(n*p*(1-p) + z*z / 4) / (n + z*z)
    return f'{k}/{n} {p:.1%} ({max(0,c-h):.1%}–{min(1,c+h):.1%})'


faults = {key: severity for key, severity, _, _ in rows(base/'draw.tsv')}
assert len(faults)==48
shards = {}
for root in sys.argv[1:]:
    for plan in Path(root).glob('*/plan'):
        d = plan.parent
        assert plan.read_text().split()[0]==sha and d.name not in shards
        shards[d.name] = d
scores = {}
for key, verdict, shard, suite, note in rows(base/'judgments.tsv'):
    assert key in faults and key not in scores and note, key
    d = shards[shard]
    results = rows(d/'results.tsv')
    if verdict=='caught':
        codes = {trial:int(rc) for k,test,trial,rc,_ in results if k==key and test==suite}
        assert all(int(rc)==0 for k,_,_,rc,_ in results if k=='baseline'), key
        assert any(k=='baseline' and test==suite for k,test,*_ in results), key
        assert sorted(codes)==['1','2','3'] and all(codes.values()), key
        for trial in codes:
            text = (d/f'{key}-{suite}-{trial}.log').read_text(errors='replace')
            assert 'could not compile' not in text, key
    else:
        assert verdict=='survived' and suite=='pair', key
        proof = [(trial,rc) for k,trial,rc in results if k==key]
        assert proof[0]==('control','0') and len(proof)==4, key
        for i,(trial,rc) in enumerate(proof[1:],1):
            assert trial==str(i) and rc in ('1','101'), key
            text = (d/f'{key}-{trial}.log').read_text(errors='replace')
            assert ('AssertionError: '+key+' ' if rc=='1' else 'WITNESS '+key) in text, key
    scores[key] = verdict=='caught'
assert scores.keys()==faults.keys(), faults.keys()-scores.keys()
for level in ('serious','all'):
    for label,prefix in [('adaptive','k'),('fresh','j'),('combined','')]:
        group=[scores[k] for k,s in faults.items() if k.startswith(prefix) and level in ('all',s)]
        print(level, label, interval(sum(group),len(group)))
