"""Summarize manually adjudicated evidence, never infer detection from exit codes."""

import math
import sys
from collections import Counter
from pathlib import Path


def wilson(k, n):
    if not n:
        return 'n/a'
    z = 1.959963984540054
    p = k / n
    center = (k + z*z / 2) / (n + z*z)
    radius = z * math.sqrt(n*p*(1-p) + z*z / 4) / (n + z*z)
    return f'{k}/{n} ({p:.1%}, 95% Wilson {max(0, center-radius):.1%}–{min(1, center+radius):.1%})'


root = Path(__file__).parent
faults = {}
for path in sorted(root.glob('first.tsv')):
    for row in path.read_text().splitlines():
        name, severity, file, harm = row.split('\t')
        if name in faults:
            sys.exit(f'duplicate fault {name}')
        faults[name] = severity, harm

scores = {}
for path in sys.argv[1:]:
    for row in Path(path).read_text().splitlines():
        name, result, evidence = row.split('\t')
        if name not in faults or name in scores or not evidence.strip():
            sys.exit(f'invalid or duplicate observation {name}')
        if result not in ('caught', 'survived', 'excluded'):
            sys.exit(f'invalid observation {result}')
        scores[name] = result, evidence

if set(faults) != set(scores):
    sys.exit(f'missing: {sorted(faults.keys() - scores.keys())}')

for area in ['h'+x for x in 'ABCDEF'] + ['']:
    for level in ('serious', ''):
        counts = Counter(scores[name][0] for name, (severity, _) in faults.items()
                         if name.startswith(area) and severity.startswith(level))
        n = counts['caught'] + counts['survived']
        print(area or 'total', level or 'all', wilson(counts['caught'], n),
              f"excluded={counts['excluded']}")

for name, (result, evidence) in sorted(scores.items()):
    if result != 'caught':
        print(name, result, faults[name][1], evidence, sep='\t')
