"""Group witness log excerpts for inspection. A nonzero exit alone is not a catch."""

from collections import defaultdict
from pathlib import Path
import re
import sys


expected = {line.split('\t')[0] for line in Path(__file__).with_name('first.tsv').read_text().splitlines()
            if '\tsurvived\t' in line}
seen = set()
for root in sys.argv[1:]:
    for shard in sorted(Path(root).glob('witness-*')):
        print((shard / 'plan').read_text().strip())
        evidence = defaultdict(dict)
        for row in (shard / 'results.tsv').read_text().splitlines():
            fault, trial, code = row.split('\t')
            if fault not in expected or trial in evidence[fault]:
                sys.exit(f'unexpected result {row}')
            path = shard / f'{fault}-{trial}.log'
            text = re.sub(r'\x1b\[[0-9;]*m', '', path.read_text(errors='replace'))
            lines = [line.strip()[:180] for line in text.splitlines() if re.search(
                r'^error\[|panicked at|^assertion|^  left:|^ right:|^AssertionError|^expected Ok|^\s+(?:actual|expected):', line)]
            evidence[fault][trial] = (code, lines)
        for fault, trials in sorted(evidence.items()):
            seen.add(fault)
            print(fault, {trial: code for trial, (code, _) in trials.items()})
            if set(trials) != {'control', '1', '2', '3'} or trials['control'][0] != '0':
                print('  incomplete or failed control')
            for trial, (code, lines) in trials.items():
                if trial != 'control' or code != '0':
                    print(' ', trial, ' | '.join(lines[:5]) or 'inspect log')
if seen != expected:
    sys.exit(f'no evidence: {sorted(expected - seen)}')
