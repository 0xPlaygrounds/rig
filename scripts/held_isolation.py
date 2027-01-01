"""Check holder identity, launcher arguments and terminal delivery in isolated homes."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import pty
import select
import signal
import socket
import struct
import subprocess as sp
import tempfile
import time

rig = Path('target/debug/rig').resolve()
hold = rig.with_name('rig-hold')


def demand(value, detail):
    print(case, detail, flush=True)
    if not value:
        raise AssertionError(case + ' ' + str(detail))


def wait(probe):
    end = time.monotonic() + 5
    while time.monotonic() < end:
        value = probe()
        if value:
            return value
        time.sleep(0.02)
    raise TimeoutError(probe)


def node(*args, **kw):
    return sp.run([rig, 'node', *args], stdout=sp.PIPE, stderr=sp.PIPE, timeout=8, **kw)


@contextmanager
def terminal(root, user=False, script='exec cat'):
    args = [hold] if user else [rig]
    args += ['--notify-ready-v2', '262144', '200000000', '50000000', 'run', 'node', '--', 'sh', '-c', script]
    link, child = socket.socketpair()
    link.settimeout(5)
    proc = sp.Popen(args, env={**os.environ, 'RIG_HOME': str(root)}, stdin=child, stdout=sp.PIPE)
    child.close()
    try:
        assert proc.stdout.readline() == b'OK\n'
        link.sendall(b'+')
        if not user:
            assert len(link.recv(4, socket.MSG_WAITALL)) == 4
        assert proc.stdout.read(1) == b'+'
        yield link if case == "presence" else proc
    finally:
        link.close()
        if proc.poll() is None:
            proc.terminate()
        proc.wait(timeout=5)


def attach_elsewhere():
    other = {'workspace': home, 'default-home': lab / '.rig', 'parent-home': home.parent, 'alias': lab / 'other', 'linked-sockets': lab / 'other'}[case]
    with terminal(other, case == 'workspace') as old:
        if case == 'workspace':
            demand((home/'hold/node.ctl').is_socket() and not (home/'held/node.ctl').exists(),
                   'rig-hold starts in the workspace directory')
        if case == 'alias':
            (home / 'held').symlink_to(other / 'held', target_is_directory=True)
        elif case == 'linked-sockets':
            (home / 'held').mkdir(mode=0o700)
            for name in ('term-node.sock', 'node.ctl'):
                (home / 'held' / name).symlink_to(other / 'held' / name)
        result = node('attach', input=b'\x1c\x1c')
        if case in ('alias', 'linked-sockets'):
            status = node('status')
            stop = node('stop', '--yes')
            demand(status.stdout.strip() == b'not answering', ('alias status', status.stdout))
            demand(result.returncode and stop.returncode and (old.poll() is None), 'other home remains private')
        else:
            demand(result.returncode and old.poll() is None, (result.returncode, result.stderr))


def launcher():
    (home / 'bin').mkdir()
    for i, name in enumerate(('older', 'latest'), 1):
        saved = home / 'sessions' / str(i)
        saved.mkdir(parents=True)
        (saved / 'saved').touch()
        (saved / 'name').write_text(name)
        log = saved / 'agent.log'
        log.touch()
        os.utime(log, (i, i))
    if case == 'other-ready':
        old = home / 'run/9999999'
        old.mkdir(parents=True)
        (old / 'ready').touch()
        (old / 'screen').touch()
    with (home / 'bin/lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        args = {'named': ['-r', 'older'], 'unknown': ['-r', 'absent']}.get(case, [])
        env = {**os.environ, 'WAYLAND_DISPLAY': 'wayland-ci'}
        start = sp.Popen([rig, 'node', 'start', *args], stdin=sp.DEVNULL, env=env)
        try:
            def leader():
                if start.poll() is not None and case != 'other-ready':
                    return 'ended'
                with socket.socket(socket.AF_UNIX) as sock:
                    try:
                        sock.connect(str(home / 'held/node.ctl'))
                    except (ConnectionRefusedError, FileNotFoundError):
                        return None
                    sock.sendall(b'w')
                    pid, ending = struct.unpack('<IB', sock.recv(5, socket.MSG_WAITALL))
                    assert not ending
                    return pid
            pid = wait(leader)
            if case == 'unknown':
                demand(pid == 'ended' and start.returncode != 0, ('unknown resume must not launch', pid))
                return
            assert pid != 'ended'
            words = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\x00')[1:-1]
            if case == 'named':
                demand(words[-2:] == [b'--resume', b'1'], ('named resume selected', words))
            elif case == 'other-ready':
                status = node('status').stdout.strip()
                demand(status == b'starting', ('other ready marker', status))
            else:
                demand(b'--terminal' in words, ('desktop child argv', words))
        finally:
            if start.poll() is None or case == 'other-ready':
                node('stop', '--yes')
                start.wait(timeout=6)


def prefix():
    path = home / 'held/term-node.sock'
    path.parent.mkdir(mode=0o700)
    with socket.socket(socket.AF_UNIX) as sock:
        sock.bind(str(path))
        sock.listen()
        sock.settimeout(5)
        view = sp.Popen([rig, 'node', 'attach'], stdin=sp.PIPE, stdout=sp.PIPE)
        with sock.accept()[0] as stream:
            assert stream.recv(5, socket.MSG_WAITALL)[:1] == b'\x01'
            ready = b''
            stream.sendall(struct.pack('<BI', 0, len(ready)) + ready)
            stream.sendall(struct.pack('<BI', 0, 8) + b'\x1b[?1006l')
            assert select.select([view.stdout], [], [], 3)[0]
            time.sleep(.1)
            view.communicate(b'keep\x1c\x1c', timeout=5)
            assert view.returncode == 0
            wire = stream.makefile('rb').read()
            demand(wire == struct.pack('<BI', 0, 4) + b'keep', ('detach prefix', wire))


def readiness_history():
    cargo = lab/'cargo'
    cargo.write_text("""#!/bin/sh
touch "$HOME/building"
while ! test -f "$HOME/release"; do sleep .02; done
""")
    cargo.chmod(0o755)
    agent = home/'target/debug/rig-harness-agent'
    agent.parent.mkdir(parents=True)
    agent.write_text(r"""#!/bin/sh
if test -n "$RIG_DESCRIBE"; then echo 'rig-describe 1' > "$RIG_DESCRIBE"; exit; fi
stty raw -echo
touch "$RIG_RUN/screen"
printf '\033[?1006h'
if ! test -f "$HOME/reload"; then
    touch "$HOME/early"
    while ! test -f "$HOME/go"; do sleep .02; done
    touch "$RIG_RUN/ready"
    dd bs=1 count=4 of="$HOME/emoji" 2>/dev/null
    while ! test -f "$HOME/reload"; do sleep .02; done
    printf reload > "$RIG_RUN/end"
    exit 75
fi
touch "$HOME/again"
while ! test -f "$HOME/resume"; do sleep .02; done
touch "$RIG_RUN/ready"
exec cat > "$HOME/paste"
""")
    agent.chmod(0o755)
    master, slave = pty.openpty()
    view = sp.Popen([rig, 'node', 'start'], stdin=slave, stdout=slave, stderr=slave,
                    env={**os.environ, 'PATH': str(lab)+':'+os.environ['PATH']})
    try:
        wait((lab/'building').exists)
        stop_result = node('stop', '--yes')
        (lab/'release').touch()
        wait((lab/'early').exists)
        if case == 'status-input':
            run = next(home.glob('run/*/screen')).parent
            launcher = int(run.name)
            os.kill(launcher, signal.SIGSTOP)
            try:
                wait(lambda: 'State:\tT' in Path(f'/proc/{launcher}/status').read_text())
                (lab/'go').touch()
                wait((run/'ready').exists)
                before = node('status').stdout.strip()
            finally:
                os.kill(launcher, signal.SIGCONT)
            wait(lambda: node('status').stdout.strip() == b'running')
            result = node('attach', input=b'fast\x1c\x1c')
            time.sleep(.2)
            got = (lab/'emoji').read_bytes()
            demand(before == b'starting' and result.returncode == 0 and got == b'fast',
                   ('status before input, first attached bytes', before, result.returncode, got))
            return
        time.sleep(.2)
        os.write(master, b'\x1b[A')
        time.sleep(.15)
        (lab/'go').touch()
        wait(lambda: node('status').stdout.strip() == b'running')
        fox = '🦊'.encode()
        os.write(master, fox[:3])
        time.sleep(.14)
        os.write(master, fox[3:])
        time.sleep(.2)
        demand((lab/'emoji').read_bytes() == fox, 'no early arrow and intact paused emoji')
        (lab/'reload').touch()
        wait((lab/'again').exists)
        paste = b'\x1b[200~first\rsecond\nlast\x1b[201~'
        os.write(master, paste[:5])
        time.sleep(.3)
        (lab/'resume').touch()
        wait(lambda: node('status').stdout.strip() == b'running')
        os.write(master, paste[5:])
        time.sleep(.2)
        demand((lab/'paste').read_bytes() == paste, 'complete marked paste across reload readiness')
        demand(stop_result.returncode == 0 and b'nothing is held yet' in stop_result.stdout.lower(),
               ('stop during foreground build', stop_result))
    finally:
        (lab/'release').touch()
        node('stop', '--yes')
        view.wait(timeout=6)
        os.close(master)
        os.close(slave)


def fallback():
    (home/'bin').mkdir()
    cargo = lab/'cargo'
    cargo.write_text('#!/bin/sh\nexit 1\n')
    cargo.chmod(0o755)
    good = home/'bin/good'
    good.write_text("""#!/bin/sh
if test -n "$RIG_DESCRIBE"; then echo 'rig-describe 1' > "$RIG_DESCRIBE"; exit; fi
stty raw -echo
touch "$RIG_HOME/old"
dd bs=1 count=4 of="$RIG_HOME/got" 2>/dev/null
""")
    good.chmod(0o755)
    master, slave = pty.openpty()
    view = sp.Popen([rig, 'node', 'start'], stdin=slave, stdout=slave, stderr=slave,
                    env={**os.environ, 'PATH': str(lab)+':'+os.environ['PATH']})
    try:
        wait((home/'old').exists)
        time.sleep(.5)
        os.write(master, b'kept')
        time.sleep(.5)
        wire = os.read(master, 8192)
        demand((home/'got').read_bytes() == b'kept' and b'previous build' in wire and b'input enabled' in wire, ('older build accepts input', wire[-500:]))
    finally:
        if view.poll() is None:
            node('stop', '--yes')
        view.wait(timeout=6)
        os.close(master)
        os.close(slave)


def shell_tail():
    generic = case == 'generic-tail'
    path = home/('hold' if generic else 'held')/'term-node.sock'
    path.parent.mkdir(mode=0o700)
    master, slave = pty.openpty()
    with socket.socket(socket.AF_UNIX) as sock:
        sock.bind(str(path))
        sock.listen()
        sock.settimeout(5)
        view = sp.Popen([hold, 'attach', 'node'] if generic else [rig, 'node', 'attach'], stdin=slave, stdout=slave)
        with sock.accept()[0] as stream:
            assert stream.recv(5, socket.MSG_WAITALL)[:1] == b'\x01'
            os.kill(view.pid, signal.SIGSTOP)
            os.waitpid(view.pid, os.WUNTRACED)
            os.write(master, b'never-execute\n')
            stream.sendall(struct.pack('<Bi', 2, 1))
            os.kill(view.pid, signal.SIGCONT)
            assert view.wait(timeout=5) == 1
        os.write(master, b'shell\n')
        demand(os.read(slave, 128) == b'shell\n', 'no shell typeahead after failure')
    os.close(master)
    os.close(slave)


def losing_start():
    with terminal(home) as old:
        result = node('start', stdin=sp.DEVNULL)
        assert result.returncode != 0
        time.sleep(0.15)
        demand(old.poll() is None, ('winner exit', old.poll()))


def late_input():
    path = home / 'held/term-node.sock'
    path.parent.mkdir(mode=0o700)
    with socket.socket(socket.AF_UNIX) as first, socket.socket(socket.AF_UNIX) as replacement:
        first.bind(str(path))
        first.listen()
        first.settimeout(5)
        view = sp.Popen([rig, 'node', 'attach'], stdin=sp.PIPE)
        with first.accept()[0] as stream:
            assert stream.recv(5, socket.MSG_WAITALL)[:1] == b'\x01'
            path.unlink()
            replacement.bind(str(path))
            replacement.listen()
            view.stdin.write(b'late\n')
        received = b''
        if select.select([replacement], [], [], 1.5)[0]:
            with replacement.accept()[0] as second:
                view.stdin.flush()
                second.settimeout(3)
                received = second.recv(15, socket.MSG_WAITALL)
        status = view.wait(timeout=5)
        try:
            view.stdin.close()
        except BrokenPipeError:
            pass
        demand(status != 0 and (not received), ('new owner got old input', received))


def stop():
    if case == 'empty-confirm':
        with terminal(home) as old:
            master, slave = pty.openpty()
            os.write(master, b'\n')
            result = node('stop', stdin=slave)
            assert b'[y/N]' in result.stderr
            demand(result.returncode == 0 and old.poll() is None, ('empty answer', result.stdout, old.poll()))
    elif case == 'ordinary-stop':
        with terminal(home, user=True) as user:
            result = node('stop', '--yes')
            demand(result.returncode != 0 and user.poll() is None, ('absent node', result.stdout, user.poll()))
    else:
        with terminal(home, user=True) as user, terminal(home) as ours:
            result = node('stop', '--yes')
            time.sleep(0.15)
            demand(result.returncode == 0 and user.poll() is None and (ours.poll() is not None), ('workspace/node exit', user.poll(), ours.poll()))


def connect():
    s = socket.socket(socket.AF_UNIX)
    s.connect(str(home / 'held/term-node.sock'))
    s.sendall(struct.pack('<BHH', 1, 80, 24))
    return s


def replay():
    def submit(s, data):
        s.sendall(struct.pack('<BI', 0, len(data)) + data)
    script = 'while read -r word; do echo "$word" >> ledger; if test "$word" = pay; then while ! test -f release; do sleep .02; done; echo receipt; touch sent; fi; done'
    with terminal(home, script=script):
        with connect() as first:
            submit(first, b'pay\n')
            wait(Path('ledger').exists)
        time.sleep(0.15)
        Path('release').touch()
        wait(Path('sent').exists)
        time.sleep(0.15)
        with connect() as second:
            time.sleep(0.1)
            submit(second, b'fence\n')
            wait(lambda: 'fence' in Path('ledger').read_text())
            ledger = Path('ledger').read_text().splitlines()
            demand(ledger == ['pay', 'fence'], ('effect ledger', ledger))


problems = []
for case in ['workspace', 'default-home', 'parent-home', 'named', 'unknown', 'other-ready', 'losing-start', 'failed-start', 'absent', 'graphical', 'replay', 'replacement', 'empty-confirm', 'ordinary-stop', 'both-stop', 'alias', 'linked-sockets', 'shell-tail', 'generic-tail', 'prefix', 'fallback', 'history', 'presence', 'status-input']:
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        lab = Path(tmp)
        home = lab / 'custom' / 'nested'
        home.mkdir(parents=True)
        os.environ.update(HOME=tmp, RIG_HOME=str(home))
        os.chdir(tmp)
        if case in ('workspace', 'default-home', 'parent-home', 'alias', 'linked-sockets'):
            attach_elsewhere()
        elif case in ('named', 'unknown', 'other-ready', 'graphical'):
            launcher()
        elif case == 'failed-start':
            master, slave = pty.openpty()
            try:
                os.write(master, b'never-execute\n')
                result = node('start', '-r', 'absent', stdin=slave)
                assert result.returncode != 0
                os.write(master, b'shell\n')
                demand(os.read(slave, 128) == b'shell\n', 'failed start discards typeahead')
            finally:
                os.close(master)
                os.close(slave)
        elif case == 'absent':
            result = node('attach', input=b'')
            demand(result.returncode != 0, ('attach absent', result.returncode))
        elif case == 'presence':
            with terminal(home) as view, socket.socket(socket.AF_UNIX) as events:
                events.settimeout(3)
                events.connect(str(home / 'held/node.ctl'))
                events.sendall(b'V')
                demand(events.recv(1) == b'+', 'initial view visible')
                view.close()
                demand(events.recv(1) == b'-', 'last view closed')
                with connect() as first:
                    demand(events.recv(1) == b'+', 'new view visible')
                    with connect():
                        first.settimeout(3)
                        while first.recv(4096):
                            pass
                        demand(not select.select([events], [], [], .1)[0], 'no false detach on takeover')
                demand(events.recv(1) == b'-', 'lost last view')
        elif case in ('history', 'status-input'):
            readiness_history()
        elif case == 'replacement':
            late_input()
        elif case in ('shell-tail', 'generic-tail', 'prefix', 'fallback'):
            try:
                {'prefix': prefix, 'fallback': fallback}.get(case, shell_tail)()
            except AssertionError:
                problems.append(case)
        elif case == 'losing-start':
            losing_start()
        elif case in ('empty-confirm', 'ordinary-stop', 'both-stop'):
            stop()
        elif case == 'replay':
            replay()
        else:
            raise ValueError(case)
        os.chdir(rig.parent)

assert not problems, problems
