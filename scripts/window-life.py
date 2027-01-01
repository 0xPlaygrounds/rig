"""Close and reopen the primary winit window in one running Rig."""
import json
import os
from pathlib import Path
import subprocess as sp
import socket
import sys
import tempfile
import time

mac = sys.platform == 'darwin'
fox = 'FOX' in os.environ
fixed = 'FIXED' in os.environ
cycles = int(os.environ.get("CYCLES", 20 if mac else 100))
root = Path(tempfile.mkdtemp())
(root/'home').mkdir()
(root/'home/window-close').write_text('keep')
channel, agent_end = socket.socketpair()
channel.settimeout(12)
channel.sendall(b'\0')
app = sp.Popen(['target/debug/examples/life', '--window'], stdin=agent_end,
               env=dict(os.environ, RIG_LIFE=str(root), RIG_WINDOW_CONTROL='1', RIG_HOME=str(root/'home')))
agent_end.close()


def send(action):
    print('request', action)
    (root/'tmp').write_text(action)
    (root/'tmp').rename(root/'request')


def until(label, ok, timeout=12):
    end = time.monotonic() + timeout
    state = None
    while time.monotonic() < end and app.poll() is None:
        if (root/'report').exists():
            state = json.loads((root/'report').read_text())
            if ok(state):
                return state
        time.sleep(.05)
    raise RuntimeError(label, state, app.poll(), (root/'request').exists())


def measure(label):
    def sample():
        if not mac:
            proc = Path(f'/proc/{app.pid}')
            ticks = (proc/'stat').read_text().rsplit(')', 1)[1].split()
            return int((proc/'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')//1024, (int(ticks[11])+int(ticks[12]))/os.sysconf('SC_CLK_TCK')
        rss, cpu = sp.check_output(['ps', '-p', str(app.pid), '-o', 'rss=,time='], text=True).split()
        seconds = 0
        for part in cpu.split(':'):
            seconds = seconds * 60 + float(part)
        return int(rss), seconds
    def counts():
        file = root/'counts'
        file.unlink(missing_ok=True)
        send('sample')
        until('frame counts', lambda _: file.exists() and len(file.read_text().split()) == 4)
        return list(map(int, file.read_text().split()))
    time.sleep(2)
    first = counts()
    t = time.monotonic()
    _, start = sample()
    time.sleep(5 if mac else 20)
    rss, end = sample()
    elapsed = time.monotonic()-t
    diff = [b-a for a,b in zip(first, counts())]
    print('IDLE', label, 'fox', fox, 'seconds', round(elapsed,2), 'cpu%', round(100*(end-start)/elapsed,2), 'frames,fox,terminal,fox-without-sprite-change', diff)
    print('MEASURE', label, 'KiB', rss, 'CPU %', round(100*(end-start)/(time.monotonic()-t), 2))


def keys(n):
    clip = f'p{n:02}'
    if mac:
        sp.run(['pbcopy'], input=clip.encode(), check=True)
        sp.run(['osascript', '-e', 'tell application "System Events" to keystroke "x"',
                '-e', 'delay 0.2', '-e', 'tell application "System Events" to keystroke "v" using command down'], check=True)
    else:
        sp.run(['wl-copy', clip], check=True)
        sp.run(['wtype', '-s', '300', 'x', '-s', '200', '-M', 'ctrl', '-M', 'shift', '-k', 'v', '-s', '200'], check=True)
    return 'x' + clip


try:
    state = until('initial window', lambda s: s['primary'] and s['fox'] == fox, 50)
    agent = state['agent']
    print('started', app.pid, state)
    draft = ''
    measure('visible before')
    if 'STOCK' in os.environ:
        send('close')
        time.sleep(1)
        assert not (root/'request').exists()
        send('sample')
        time.sleep(5)
        print('STOCK after extra wake', json.loads((root/'report').read_text()), 'wake pending', (root/'request').exists())
        assert app.poll() is None
        sys.exit(0)
    for n in range(1, cycles + 1):
        old = state['primary']
        if not fixed:
            send('close')
            until('destroyed', lambda s: s['primary'] is None and s['removed'])
        if not fixed and n in (1, cycles):
            measure(f'closed {n}')
        send(f'turn{n:02}')
        state = until('answered while closed', lambda s: f'answer{n:02}' in s['answers'])
        assert state['agent'] == agent and (state['primary'] == old if fixed else not state['primary']) and state['fox'] == fox, state
        if not fixed:
            assert channel.recv(1) == b'-'
            channel.sendall(b'S')
            assert channel.recv(1) == b'+'
            state = until('recreated', lambda s: s['primary'] and s['primary'] != old)
        time.sleep(1)
        draft += keys(n)
        state = until('keys and paste: '+draft, lambda s: s['input'] == draft)
        print('PASS', n, app.pid, state['primary'], agent)
        if not mac and (n == 1 or n % 10 == 0):
            send('sample')
            until('sampled', lambda s: not (root/'request').exists())
            proc = Path(f'/proc/{app.pid}')
            stats = [line for line in (proc/'smaps_rollup').read_text().splitlines() if line.split(':')[0] in ('Rss','Pss_Anon','Pss_File','Pss_Shmem')]
            print('MEM', fox, fixed, n, len(list((proc/'fd').iterdir())), stats)
    measure('visible after')
    send('exit')
    assert app.wait(timeout=12) == 0
finally:
    if app.poll() is None:
        app.kill()
        app.wait()
