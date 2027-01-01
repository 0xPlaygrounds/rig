"""Black-box launcher checks in an isolated GitHub runner home."""

import fcntl
import os
from pathlib import Path
import signal
import subprocess as sp
import time

home = Path(os.environ['RIG_HOME'])
lab = home.parent
os.chdir(lab / 'work')
(home / 'settings.toml').write_text('[model]\ndefault = "ollama/qwen3"\n')
failures = []


def check(name, ok, detail=''):
    print('PASS' if ok else 'FAIL', name, detail)
    if not ok:
        failures.append(name)


def until(label, probe, timeout=30):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = probe()
        if value:
            return value
        time.sleep(.1)
    raise TimeoutError(label)


def run(*args, ok=True, timeout=45):
    result = sp.run(args, stdin=sp.DEVNULL, stdout=sp.PIPE, stderr=sp.STDOUT,
                    text=True, timeout=timeout)
    if ok and result.returncode:
        raise RuntimeError((args, result.stdout[-1600:]))
    return result


def node(*args, **kwargs):
    return run('rig', 'node', *args, **kwargs)


def status():
    return node('status', ok=False).stdout.strip()


def tmux(*args):
    return run('tmux', '-S', str(lab / 'tmux'), '-f', '/dev/null', *args).stdout.strip()


def window(command):
    return tmux('new-window', '-dP', '-F', '#{pane_id}', '-c', os.getcwd(), 'exec ' + command)


def text(pane):
    return tmux('capture-pane', '-pt', pane)


def expect(pane, word):
    try:
        until(word, lambda: word in text(pane))
    except TimeoutError:
        print(text(pane)[-1400:])
        raise


def exited(pane):
    return tmux('display-message', '-pt', pane, '#{pane_dead}') == '1'


def holder():
    for proc in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            if proc.read_bytes().split(b'\0')[1:2] == [b'--notify-ready-v2']:
                return int(proc.parent.name)
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            pass


def stop():
    node('stop', '--yes')
    until('absent', lambda: status() == 'none')


tmux('new-session', '-d', '-s', 'held', '-x', '150', '-y', '50', 'sleep 1800')
tmux('set-option', '-gw', 'remain-on-exit', 'on')
run('rig-hold', 'start', 'node', '--', '/bin/cat')
check('private holder namespace', status() == 'none', status())
run('rig-hold', 'stop', 'node')
run('rig', 'build', timeout=650)
with (home / 'bin/lock').open('r+') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    starts = [sp.Popen(['rig', 'node', 'start'], stdin=sp.DEVNULL) for _ in range(2)]
    pid = until('holder', holder)
    until('loser', lambda: any(p.poll() is not None for p in starts))
    check('starting', status() == 'starting', status())
    check('not ready yet', sum(p.poll() is None for p in starts) == 1)
    os.kill(pid, signal.SIGSTOP)
    try:
        time.sleep(.2)
        check('unresponsive', status() == 'not answering', status())
    finally:
        os.kill(pid, signal.SIGCONT)
check('one winner', sum(p.wait(timeout=90) == 0 for p in starts) == 1)
until('running', lambda: status() == 'running')
first = window('rig node attach')
expect(first, 'qwen3')
late = window('rig node stop')
expect(late, '[y/N]')
stop()
node('start')
tmux('send-keys', '-t', late, 'y', 'Enter')
until('stop returned', lambda: exited(late))
check('late yes cannot stop replacement', status() == 'running', text(late))
if status() == 'none':
    node('start')
check('nonterminal stop refused', node('stop', ok=False, timeout=35).returncode != 0)
if status() != 'none':
    stop()
(home / 'settings.toml').write_text('bad = [')
check('failed start reported', node('start', ok=False).returncode != 0)
print('Failures:', failures)
assert not failures
