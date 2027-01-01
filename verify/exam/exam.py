"""Exam of the sealed history model: a fault counts when a history that passes 3/3 on the clean build fails 3/3, by one rule, on the faulty one."""
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, os.environ['FIXTURE'])
import terminal

from run import play, generate, family_of
FIRST, COUNT = int(os.environ.get('FIRST', 910000)), 216
mode, name, clean, out = sys.argv[1:5]
NO = ('pass', 'invalid', 'driver')

def on(path, agent, steps):
    terminal.RIG = Path(path).resolve()/'rig'
    terminal.HOLD = Path(path).resolve()/'rig-hold'
    os.environ['SCRIPTED_AGENT'] = str(Path(agent).resolve())
    return play(steps)

if mode == 'clean':
    rows = {}
    for seed in range(FIRST, FIRST+COUNT):
        rows[seed] = on(clean, clean+'/agent', generate(seed))
    Path(out).write_text(json.dumps(rows))
    sys.exit()
known = {int(k): v for k, v in json.loads(Path(sys.argv[5]).read_text()).items()}
began, tried, near, found = time.monotonic(), 0, [], None
for seed in range(FIRST, FIRST+COUNT):
    if known[seed][0] != 'pass':
        continue
    tried += 1
    steps = generate(seed)
    got = on('target/debug', 'target/debug/agent', steps)
    if got[0] in NO:
        if got[0] == 'driver': near.append((seed, got))
        continue
    again = [on('target/debug', 'target/debug/agent', steps) for _ in range(2)]
    ok = [on(clean, clean+'/agent', steps) for _ in range(2)]
    if all(x[0] == got[0] for x in again) and all(x[0] == 'pass' for x in ok):
        found = dict(seed=seed, family=family_of(seed), rule=got[0], index=got[1], detail=got[2][:400], steps=steps[:got[1]+1])
        break
    near.append((seed, got, [x[0] for x in again], [x[0] for x in ok]))
row = dict(fault=name, tried=tried, found=found, near=near[:6], seconds=round(time.monotonic()-began, 1))
with open(out, 'a') as f: f.write(json.dumps(row)+'\n')
print(name, tried, found and (found['rule'], found['seed']), len(near), row['seconds'], flush=True)
