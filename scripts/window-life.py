"""Close and reopen the primary winit window in one running Rig."""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import time

mac = sys.platform == 'darwin'
fox = 'FOX' in os.environ
root = Path(tempfile.mkdtemp())
app = sp.Popen(['target/debug/examples/life', '--window'], stdin=sp.DEVNULL,
               env=dict(os.environ, RIG_LIFE=str(root), RIG_HOME=str(root/'home')))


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
        rss, cpu = sp.check_output(['ps', '-p', str(app.pid), '-o', 'rss=,time='], text=True).split()
        seconds = 0
        for part in cpu.split(':'):
            seconds = seconds * 60 + float(part)
        return int(rss), seconds
    time.sleep(2)
    t = time.monotonic()
    _, start = sample()
    time.sleep(5)
    rss, end = sample()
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
    for n in range(1, 21):
        old = state['primary']
        send('close')
        until('destroyed', lambda s: s['primary'] is None and s['removed'])
        if n in (1, 20):
            measure(f'closed {n}')
        send(f'turn{n:02}')
        state = until('answered while closed', lambda s: f'answer{n:02}' in s['answers'])
        assert state['agent'] == agent and not state['primary'] and state['fox'] == fox, state
        send('open')
        state = until('recreated', lambda s: s['primary'] and s['primary'] != old)
        time.sleep(1)
        draft += keys(n)
        state = until('keys and paste: '+draft, lambda s: s['input'] == draft)
        print('PASS', n, app.pid, state)
    measure('visible after')
    send('exit')
    assert app.wait(timeout=12) == 0
finally:
    if app.poll() is None:
        app.kill()
        app.wait()
