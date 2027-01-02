#!/usr/bin/env python3
"""Whether Rig's window opens whatever the one before left behind, and ends cleanly by a signal: lock.py WINDOW.

Chromium marks its folder with a link named after the machine and its process. Run it on the desktop
of desk.sh, with a window built with `inspect`."""
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import time
from measure import targets

LOCK = Path(os.environ['RIG_HOME'])/'window/SingletonLock'
AWAY = 'another-name.example'
bad = []


def says(what, holds, more=''):
    print('PASS' if holds else 'WRONG', what, more, flush=True)
    if not holds:
        bad.append(what)


def within(seconds, holds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        try:
            if found := holds():
                return found
        except (OSError, StopIteration, ValueError):
            pass
        time.sleep(.2)


def windows():
    def all(node):
        yield node
        for under in node['nodes'] + node['floating_nodes']:
            yield from all(under)
    return [it for it in all(json.loads(sp.check_output(['swaymsg', '-r', '-t', 'get_tree']))) if it.get('pid') and it['type'] in ('con', 'floating_con')]


def start():
    return sp.Popen([sys.argv[1]], stdout=sp.DEVNULL)


def is_open(child):
    page = within(20, lambda: any(it['type'] == 'page' and '127.0.0.1' in it['url'] for it in targets()))
    return page and within(5, lambda: [it['app_id'] for it in windows() if it['pid'] == child.pid] == ['rig-window'])


def mark(text):
    LOCK.unlink(missing_ok=True)
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    LOCK.symlink_to(text)


def opens(what):
    child = start()
    says(what, is_open(child), [(it['app_id'], it['name']) for it in windows()])
    return child


def ends(child, how):
    """Its exit code, or nothing if it is still there."""
    if child.poll() is None:
        child.send_signal(how)
    try:
        return child.wait(10)
    except sp.TimeoutExpired:
        child.kill()
        child.wait()


def marked():
    return os.path.lexists(LOCK)


gone = sp.Popen(['true'])
gone.wait()
child = opens('it opens with nothing left behind')
says('it has its mark', marked() and os.readlink(LOCK).endswith(f'-{child.pid}'))
for how in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
    code = ends(child, how)
    says(f'{how.name} closes it, and its mark is gone', code == 0 and not marked(), (code, marked()))
    child = opens(f'it opens after {how.name}')
ends(child, signal.SIGKILL)
says('one that is killed leaves its mark', marked())
mark(f'{AWAY}-{child.pid}')
child = opens('it opens after that, though the machine has another name now')
ends(child, signal.SIGKILL)
mark(f'{AWAY}-{gone.pid}')
child = opens('it opens where a machine of another name had a process that is gone')
ends(child, signal.SIGKILL)
other = sp.Popen(['sleep', '100'])
mark(f'{AWAY}-{other.pid}')
child = opens('it opens where that process is another program now')
says('the other program goes on', other.poll() is None)
other.kill()
mark(f'{AWAY}-{child.pid}')
second = start()
try:
    code = second.wait(15)
except sp.TimeoutExpired:
    code = None
    second.kill()
says('a second start shows the window there is, under any name', code == 0 and child.poll() is None and marked() and len(windows()) == 1, (code, child.poll(), marked(), len(windows())))
early = ends(child, signal.SIGTERM)
child = start()
time.sleep(.3)
early = ends(child, signal.SIGTERM)
says('a signal while it starts ends it', early is not None, early)
child = opens('and it opens after that')
ends(child, signal.SIGTERM)
print('## lock', len(bad), flush=True)
