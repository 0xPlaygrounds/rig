"""Fixed D allocation. Only the initial attempts count toward rates."""

import json
import os
from pathlib import Path
import random
import re
import subprocess as sp
import sys
import time

LAB = Path(os.environ['LAB'])
SHARD = int(sys.argv[1])
CASES = ['before', 'crash', 'after', 'detach', 'removed', 'repaired', 'starting', 'reload', 'blink', 'receipt']


def plan():
    rng = random.Random(SHARD)
    cases = CASES * 2
    rng.shuffle(cases)
    for number, case in enumerate(cases):
        seed = rng.getrandbits(64)
        r = random.Random(seed)
        params = {}
        if case in ('before', 'crash', 'after', 'repaired', 'starting', 'reload'):
            params['KILL_MS'] = r.randrange(2501)
        if case == 'detach':
            params['CLOSED_MS'] = r.randrange(12001)
        if case in ('removed', 'repaired'):
            params['REMOVE_MS'] = r.randrange(6001)
        if case == 'blink':
            params.update(CUT_MS=r.randrange(3501), HEAL_MS=r.randrange(12001))
        if case in ('blink', 'receipt'):
            # One good and one poor link per story and runner, random order.
            poor = bool(cases[:number].count(case)) ^ bool(SHARD % 2)
            params.update(SHAPE='heal' if case == 'blink' else 'type',
                          DELAY_MS=r.randint(160, 500) if poor else r.randint(1, 75),
                          LOSS=r.randint(10, 50) / 10 if poor else r.randint(0, 5) / 10)
        yield dict(number=number, seed=seed, case=case, params=params)


def trial(row, attempt):
    case = row['case']
    suffix = f"-{row['number']}-{attempt}"
    args = ['story', str(LAB / 'public.json'), '8'] if case == 'receipt' else [case]
    env = dict(os.environ, TRIAL=suffix, **{k: str(v) for k, v in row['params'].items()})
    print('START', row, 'attempt', attempt, flush=True)
    began = time.monotonic()
    file = LAB / f'trial{suffix}.log'
    with file.open('w') as out:
        status = sp.run(['timeout', '-k', '10', '400', 'bash', 'scripts/nodes-e2e/run.sh', *args],
                        env=env, stdout=out, stderr=sp.STDOUT).returncode
    if 'SHAPE' in row['params']:
        tc = ['sudo', '-n', 'tc']
        stats = sp.check_output(tc + ['-s', 'qdisc', 'show', 'dev', 'lo'], text=True)
        print(stats)
        with file.open('a') as out:
            print(stats, file=out)
        if 'prio 1:' in stats:
            sp.run(tc + ['qdisc', 'del', 'dev', 'lo', 'root'], check=True)
        if not re.search(r'netem 30:.*?Sent [1-9]', stats, re.S):
            print('netem saw no relay traffic')
            status = status or 125
    log = file.read_text(errors='replace')
    metrics = re.findall(r'METRIC (\w+) ([\d.]+)', log)
    story_status = status
    if 'STALE prior pairing chat' in log:
        status = status or 126
    result = dict(row, attempt=attempt, story_status=story_status, status=status, seconds=round(time.monotonic() - began, 3),
                  metrics=metrics)
    with (LAB / 'results.jsonl').open('a') as out:
        print(json.dumps(result), file=out)
    print('RESULT', result, flush=True)
    if status:
        print('::error::', case, row['seed'], 'attempt', attempt, 'exit', status, flush=True)
        print(log[-2600:], flush=True)
    return status


rows = list(plan())
print('SHARD', SHARD, json.dumps(rows), flush=True)
(LAB / 'plan.json').write_text(json.dumps(rows))
if sys.argv[2:] == ['restart']:
    row, = (r for r in rows if r['seed'] == 16158732138306128711)
    assert row['case'] == 'repaired' and row['params'] == dict(KILL_MS=947, REMOVE_MS=3771)
    failures = [attempt for attempt in range(1, 21) if trial(row, attempt)]
    if failures:
        sys.exit(f'Failed restart repeats: {failures}')
    sys.exit(0)

if sys.argv[2:] == ['replay']:
    seeds = json.loads(Path(__file__).with_name('failures.json').read_text())[str(SHARD)]
    selected = [row for row in rows if row['seed'] in seeds]
    assert len(selected) == len(seeds) and {row['seed'] for row in selected} == set(seeds)
    failures = [(row['seed'], a) for row in selected for a in range(1, 4) if trial(row, a)]
    if failures:
        sys.exit(f'Failed replays: {failures}')
    sys.exit(0)

failures = []
for row in rows:
    if trial(row, 0):
        failures.append(row)
        for attempt in range(1, 4):
            trial(row, attempt)
if failures:
    sys.exit(f'Failed primary trials: {failures}')
