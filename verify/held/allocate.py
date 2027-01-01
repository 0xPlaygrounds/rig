"""One per area, then largest remainders of stage-one survivors per warm runner minute."""

from collections import Counter
from fractions import Fraction
from pathlib import Path
import sys


areas = ['h'+a for a in 'ABCDEF']
seconds = Counter()
survivors = Counter()
results = {}
for row in Path(sys.argv[1]).read_text().splitlines():
    fault, verdict, evidence = row.split('\t')
    results[fault] = verdict
    if verdict == 'survived':
        survivors[fault[:2]] += 1

observed = set()
for file in sys.argv[2:]:
    for row in Path(file).read_text().splitlines():
        fault, suite, attempt, status, elapsed = row.split('\t')
        if fault == 'baseline' or results[fault] == 'excluded':
            continue
        observed.add(fault)
        seconds[fault[:2]] += int(elapsed)

for area in areas:
    if sum(name.startswith(area) for name in observed) != 7:
        sys.exit(f'{area} needs seven scored interventions')

rate = {a: Fraction(60 * survivors[a], max(1, seconds[a])) for a in areas}
weights = rate if sum(rate.values()) else dict.fromkeys(areas, Fraction(1))
quota = {a: 22 * weights[a] / sum(weights.values()) for a in areas}
allocation = {a: 1 + int(quota[a]) for a in areas}
priority = sorted(areas, key=lambda a: quota[a] % 1, reverse=True)
for a in priority[:28 - sum(allocation.values())]:
    allocation[a] += 1
for a in areas:
    print(a, survivors[a], seconds[a], float(rate[a]), allocation[a], sep='\t')
