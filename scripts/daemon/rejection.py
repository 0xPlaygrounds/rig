"""Two machines with a daemon each, for the rejection tests. One JSON line each way.

`lab.py` and `terminal.py` are the crossing's own. What kills, stops or looks for a
process is here, and asks no daemon."""
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).parent))
import lab  # noqa: E402

machines, daemons = {}, {}


def owners(name):
    """The agent processes of a home, by what the kernel has of them."""
    home, found = str(machines[name].home), []
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            # The launcher runs its own copy of the build, and may have removed it since.
            exe = os.readlink(entry / 'exe')
            if not (exe.startswith(home + '/run/') and '/builds/' in exe):
                continue
            if b'--node-owner' not in (entry / 'cmdline').read_bytes().split(b'\0'):
                continue
            pairs = (entry / 'environ').read_bytes().decode(errors='replace').split('\0')
            env = dict(pair.split('=', 1) for pair in pairs if '=' in pair)
            stat = (entry / 'stat').read_text().rsplit(')', 1)[1].split()
        except OSError:
            continue
        if env.get('RIG_HOME') == home and env.get('RIG_SESSION') and stat[0] != 'Z':
            found.append(dict(session=env['RIG_SESSION'], incarnation=env.get('CROSS_RUN', ''), pid=int(entry.name)))
    return found


def sid(pid):
    return int(Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[3])


def kill(name):
    daemon = daemons[name]
    # What the kernel does to the others then is told by this.
    before = [(it['session'], it['pid'], sid(it['pid'])) for it in owners(name)]
    daemon.kill()
    daemon.wait()
    time.sleep(.5)
    after = {it['pid'] for it in owners(name)}
    for session, pid, where in before:
        print('daemon', daemon.pid, 'died, owner', pid, 'of OS session', where,
              'lives' if pid in after else 'DIED', file=sys.stderr, flush=True)


def start(name):
    daemons[name] = machines[name].start()


def soon(ask):
    """Asks without waiting. What it came to is in the list, if anything."""
    came = []

    def work():
        try:
            came.append(ask())
        except Exception as error:
            came.append({'error': str(error)})
    threading.Thread(target=work, daemon=True).start()
    return came


def do(what, it):
    name = it.get('name')
    if what == 'setup':
        for name, spec in it['machines'].items():
            machine = machines[name] = lab.Machine(name)
            machine.env.update(spec['env'])
            for folder, text in spec['folders'].items():
                (machine.work / folder).mkdir(parents=True, exist_ok=True)
                (machine.work / folder / 'AGENTS.md').write_text(text)
            start(name)
    elif what == 'pair':
        names = {name: pairing for pairing, name in machines['alpha'].ask({'status': True})['peers']}
        if 'bravo' in names:
            machines['alpha'].ask({'unpair': 'bravo'})
        lab.pair(machines['alpha'], machines['bravo'])
    elif what == 'ask':
        return machines[name].ask(it['ask'])
    elif what == 'terminal':
        run = sp.run([sys.executable, str(Path(__file__).with_name('terminal.py'))],
                     input=json.dumps(it['ask']) + '\n', text=True, stdout=sp.PIPE,
                     env={**os.environ, **machines[name].env}, timeout=20)
        return json.loads(run.stdout)
    elif what == 'cut':
        came = soon(lambda: machines[name].ask(it['ask']))
        time.sleep(it['after'])
        kill('bravo')
        return came
    elif what == 'unpair':
        peers = machines[name].home / 'node/self/peers'
        before = peers.stat().st_ino
        came = soon(lambda: machines[name].ask({'unpair': it['peer']}))
        until = time.monotonic() + 20
        while time.monotonic() < until:
            if it['dies'] and peers.stat().st_ino != before:
                kill(name)
                return {'died': True}
            if came and not it['dies']:
                return came[0]
            time.sleep(0 if it['dies'] else .01)
        raise TimeoutError('the registry was not replaced')
    elif what == 'owners':
        return owners(name)
    elif what == 'signal':
        os.kill(it['pid'], getattr(signal, it['signal']))
    elif what == 'kill':
        kill(name)
    elif what == 'start':
        start(name)
    elif what == 'update':
        rig = Path(os.environ['LAB']) / 'rig'
        new = rig.with_name('rig.new')
        new.write_bytes(rig.read_bytes())
        new.chmod(0o755)
        new.replace(rig)
    else:
        raise ValueError(what)


try:
    for line in sys.stdin:
        it = json.loads(line)
        try:
            print(json.dumps({'ok': do(it['do'], it)}), flush=True)
        except Exception as error:
            print(json.dumps({'failed': f'{type(error).__name__}: {error}'}), flush=True)
finally:
    for name in machines:
        for owner in owners(name):
            os.kill(owner['pid'], signal.SIGCONT)
            os.kill(owner['pid'], signal.SIGKILL)
        if daemons[name].poll() is None:
            daemons[name].kill()
