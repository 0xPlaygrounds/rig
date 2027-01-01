"""Print CI failure signatures for human adjudication, not automatic scoring."""

import re
import sys
from collections import Counter, defaultdict
from pathlib import Path


for run in sys.argv[1:]:
    outcomes = defaultdict(Counter)
    costs = Counter()
    for shard in sorted(Path(run).glob('held-*')):
        for row in (shard / 'results.tsv').read_text().splitlines():
            name, suite, trial, code, elapsed = row.split('\t')
            if name == 'baseline' and code == '0':
                continue
            costs[name] += int(elapsed)
            log = (shard / f'{name}-{suite}-{trial}.log').read_text(errors='replace')
            if code == '0':
                outcomes[name][suite + ' pass'] += 1
                continue
            log = re.sub(r'\x1b\[[0-9;]*m', '', log)
            tests = re.findall(r'^test (\S+) \.\.\. FAILED|^\s*FAIL \[[^\n]*?\] \([^)]*\) \S+ (\S+)', log, re.M)
            errors = {rust or nextest for rust, nextest in tests}
            if suite=='real':
                errors.update(re.findall(r'^FAIL .*|^\w*Error:.*|^  File "scripts/held.py", line .*',log,re.M))
            for error in errors or {'unclassified'}:
                outcomes[name][f'{suite} {code} {error}'] += 1
    for fault, result in sorted(outcomes.items()):
        print(fault, costs[fault], '; '.join(f'{v}x {k}' for k, v in result.items()))
