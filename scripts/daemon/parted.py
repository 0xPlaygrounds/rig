"""The companion and a partner on another machine: that machine goes away and comes back, and then its
session ends. DRIVER=parted companion.sh, after build.sh with COMPANION=1."""
import json
import os
import subprocess as sp
import time
from lab import LAB, Machine, pair, wait
from model import serve

checked, failed = [], []


def check(name, ok, *more):
    checked.append(name)
    print('PASS' if ok else 'FAIL', name, *(() if ok else more), flush=True)
    if not ok:
        failed.append(name)


def until(fn, seconds=30):
    try:
        return bool(wait(fn, seconds))
    except TimeoutError:
        return False


def sessions(m):
    return m.ask({'call': dict(node='local', session='', agent='', op='Sessions')})['Sessions']


def start(m, key):
    op = {'Start': dict(id=key, folder=str(m.work), resume=None)}
    assert m.ask({'call': dict(node='local', session='', agent='', op=op)}) == 'Starting'
    return wait(lambda: next((row for row in sessions(m) if row['start'] == key and row['agents']), None), 90)


def seen():
    path = LAB / 'parted-seen'
    lines = path.read_text().split('\n')[:-1] if path.exists() else []
    return [s for s in map(json.loads, lines) if 'mood' in s]


def says(what, seconds=30):
    return until(lambda: seen() and what in (seen()[-1]['said'] or ''), seconds)


serve()
a, b = Machine('alpha'), Machine('bravo')
a.start(); b.start()
fox = hand = None
try:
    pair(a, b)
    peer = a.ask({'status': True})['peers'][0][0]
    here, there = start(a, 'here'), start(b, 'there')
    old = dict(node=peer, session=there['id'], agent=there['agents'][0]['agent'])
    revision = a.ask({'pick': True})['revision']
    a.ask({'set_pick': dict(revision=revision, target=old, name='Cedar on bravo')})
    env = {**os.environ, 'RIG_HOME': str(a.home), 'COMPANION_LOG': str(LAB / 'parted-seen')}
    out = open(LAB / 'companion.log', 'w')
    fox = sp.Popen([LAB / 'rig-companion'], env=env, stdin=sp.DEVNULL, stdout=out, stderr=out)
    hand = sp.Popen([LAB / 'rig-companion', 'hand'], env=env, text=True, stdin=sp.PIPE, stdout=sp.PIPE)

    def tap():
        hand.stdin.write('click 1244 611\n'); hand.stdin.flush(); hand.stdout.readline()

    check('she is for the one on the other machine', until(lambda: seen() and seen()[-1]['pick'] == old and seen()[-1]['reached']), seen()[-2:])
    b.proc.kill(); b.proc.wait(10); time.sleep(15)
    check('a machine that is away has not ended', not any('has ended' in (s['said'] or '') for s in seen()), seen()[-3:])
    b.start()
    wait(lambda: sessions(b), 60)
    time.sleep(10)
    check('nor one that is back', not any('has ended' in (s['said'] or '') for s in seen()), seen()[-3:])
    op = {'Stop': dict(id='stop-there', incarnation=there['incarnation'])}
    assert b.ask({'call': dict(node='local', session=there['id'], agent='', op=op)}) == 'Stopping'
    check('its session ends, and she says so', says('Cedar on bravo has ended. Tap me to talk to', 90), seen()[-3:])
    check('and who the next one is', 'talk to agent in ' in seen()[-1]['said'] and seen()[-1]['said'].endswith(' here.'), seen()[-1])
    check('the pick is as it was', a.ask({'pick': True})['target'] == old, a.ask({'pick': True}))
    time.sleep(3)
    sp.run(['grim', '-s', '2', '-g', '700,420 580x300', 'target/parted.png'], check=True)
    tap()
    check('a tap turns to the one here', until(lambda: a.ask({'pick': True})['target']['session'] == here['id']), a.ask({'pick': True}))
    check('and so does she', until(lambda: seen()[-1]['pick']['session'] == here['id'] and 'ended' not in (seen()[-1]['said'] or '')), seen()[-1])
finally:
    for it in (fox, hand):
        if it:
            it.kill()
    for m in (a, b):
        if m.proc.poll() is None:
            m.proc.terminate(); m.proc.wait(5)
print('FAILED', failed, 'of', len(checked))
raise SystemExit(bool(failed))
