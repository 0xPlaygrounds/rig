"""Two lines at the fox, the second at once after the first, with a stand-in for the node."""
import json, os, socket, subprocess as sp, threading, time
from pathlib import Path

LAB = Path(os.environ['LAB']); home = LAB / 'line'; (home / 'node').mkdir(parents=True)
target = {'node': 'local', 'session': 's', 'agent': 'a'}


def serve(stream):
    lines = stream.makefile('rb')
    asked = json.loads(lines.readline())
    say = lambda what: stream.sendall(json.dumps(what).encode() + b'\n')
    if 'companion' in asked:
        say({'pick': {'revision': 1, 'target': target}, 'computer': None})
        lines.readline()
    else:
        say({'error': 'nothing here'})


door = socket.socket(socket.AF_UNIX); door.bind(str(home / 'node/control.sock')); door.listen()
def doors():
    while True:
        threading.Thread(target=serve, args=(door.accept()[0],), daemon=True).start()
threading.Thread(target=doors, daemon=True).start()
env = {**os.environ, 'RIG_HOME': str(home), 'COMPANION_LOG': str(LAB / 'seen')}
out = open(LAB / 'companion.log', 'w')
fox = sp.Popen([LAB / 'rig-companion'], env=env, stdin=sp.DEVNULL, stdout=out, stderr=out)
hand = sp.Popen([LAB / 'rig-companion', 'hand'], env=env, text=True, stdin=sp.PIPE, stdout=sp.PIPE)


def does(what):
    hand.stdin.write(what + '\n'); hand.stdin.flush(); assert hand.stdout.readline() == 'done\n'


def seen():
    path = LAB / 'seen'
    return [json.loads(l) for l in path.read_text().split('\n')[:-1]] if path.exists() else []


def until(holds, since, seconds=6):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if any(holds(s) for s in seen()[since:]):
            return True
        time.sleep(.005)
    return False


def write(text, types=.7):
    at = len(seen())
    does('click 1244 684')
    assert until(lambda s: s.get('line') is True, at), 'no line'
    time.sleep(types)
    does('text ' + text); does('key Return')
    until(lambda s: s.get('line') is False, at + 1)
    did = [s['did'] for s in seen()[at:] if 'Wrote' in s.get('did', '')]
    ok = did == ['Wrote(Some("%s"))' % text]
    print('PASS' if ok else 'FAIL', text, did, flush=True)
    return ok


failed = 0
assert until(lambda s: 'mood' in s, 0, 30), (LAB / 'companion.log').read_text()
time.sleep(2)
for round, types in enumerate((.7, .7, .1)):
    if round == 1:
        sp.Popen(['foot', 'sh', '-c', 'cat > ' + str(LAB / 'foot.txt')], stdout=out, stderr=out)
        time.sleep(3)
    for n in range(4):
        failed += not write(f'first{round}{n}', types)
        failed += not write(f'second{round}{n}', types)
        time.sleep(1.5)
fox.terminate(); hand.terminate()
print('LINES FAILED', failed)
print('\n'.join(l for l in (LAB / 'companion.log').read_text().split('\n') if 'TRACE' in l)[:9000])
raise SystemExit(bool(failed))
