"""Histories of the resident window: the real launcher, holder and window view on Sway, a scripted model."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess as sp
import time

from model import Violation, check, require
from terminal import await_, live, parent

CARGO = '''#!/bin/sh
set -eu
case "$1" in
  tree) exit 0 ;;
  build) test -x "$RIG_LIFE/home/target/debug/rig-harness-agent" ;;
  *) exit 64 ;;
esac
'''
SLOW = 20


def generate(r):
    pick = r.choice
    steps = []

    def add(op, *args):
        steps.append([0, 'win-'+op, *args])

    add('launch', pick([1, 1, 2, 3]))
    for _ in range(r.randint(4, 8)):
        op = pick(['close', 'close', 'close', 'show', 'show', 'turn', 'type', 'prefer', 'reload', 'elsewhere',
                   'refuse', 'pause', 'start', 'twin', 'named'])
        if op == 'close':
            add(op, pick(['keep', 'keep', 'keep', 'esc', 'quit']), pick([1, 2]))
        elif op == 'show':
            add(op, pick(['--window', 'attach']), pick([1, 1, 2]))
        elif op == 'prefer':
            add(op, pick(['keep', 'keep', 'ask', 'quit']))
        elif op == 'reload':
            add(op, pick(['same', 'update']))
        elif op == 'refuse':
            add(op, pick(['n', '', 'yes', 'yesterday']))
        elif op == 'pause':
            add(op, pick(['agent', 'launcher', 'holder']))
        else:
            add(op)
    add(pick(['stop', 'stop', 'quit', 'late', 'kill']), pick(['agent', 'launcher', 'holder']))
    return steps


class Window:
    def __init__(self, path, bins):
        self.lab = path
        self.home = path/'home'
        self.bin = path/'bin'
        self.bin.mkdir(parents=True)
        self.rig = self.bin/'rig'
        self.bins = bins
        shutil.copy2(bins/'rig', self.rig)
        target = self.home/'target/debug/rig-harness-agent'
        target.parent.mkdir(parents=True)
        os.link(bins/'life', target) if os.stat(bins).st_dev == os.stat(path).st_dev else shutil.copy2(bins/'life', target)
        cargo = path/'cargo'
        cargo.write_text(CARGO)
        cargo.chmod(0o755)
        keep = {k: os.environ[k] for k in ('XDG_RUNTIME_DIR', 'WAYLAND_DISPLAY', 'SWAYSOCK')}
        self.env = dict(keep, HOME=str(path), RIG_HOME=str(self.home), RIG_LIFE=str(path), RIG_SOURCE=str(Path.cwd()),
                        PATH=f'{path}:/usr/bin:/bin', LANG='C.UTF-8', TERM='xterm-256color')
        self.up = self.open = False
        self.choice = ''
        self.pid = 0
        self.answers = []
        self.turns = 0
        self.draft = ''
        self.session = ''
        self.fresh = False

    # Observations
    def call(self, *args, text=None, env=None, timeout=SLOW+10):
        return sp.run([self.rig, *args], env=env or self.env, cwd=self.lab, input=text, stdin=None if text is not None else sp.DEVNULL,
                      stdout=sp.PIPE, stderr=sp.PIPE, text=True, timeout=timeout)

    def report(self):
        try:
            return json.loads((self.lab/'report').read_text())
        except (FileNotFoundError, ValueError):
            return {}

    def until(self, rule, want, probe, seconds=SLOW):
        if not await_(lambda: probe(self.report()), seconds):
            seen = self.report()
            raise Violation(rule, want, {k: seen.get(k) for k in ('pid', 'primary', 'asking', 'answers', 'input', 'session')})
        return self.report()

    def status(self):
        return self.call('node', 'status').stdout.strip()

    def send(self, action):
        (self.lab/'tmp').write_text(action)
        (self.lab/'tmp').rename(self.lab/'request')
        if not await_(lambda: not (self.lab/'request').exists(), SLOW):
            raise Violation('agent-listens', action, 'not taken')

    def agents(self):
        found = set()
        token = b'RIG_LIFE='+os.fsencode(self.lab)
        for proc in Path('/proc').glob('[0-9]*'):
            try:
                if (b'\0RIG_RUN=' in b'\0'+(proc/'environ').read_bytes() and token in (proc/'environ').read_bytes().split(b'\0')
                        and os.readlink(proc/'exe').startswith(str(self.home/'run')) and live(int(proc.name))):
                    found.add(int(proc.name))
            except OSError:
                pass
        return found

    def born(self, old):
        seen = self.until('agent-starts', 'a new agent', lambda s: s.get('pid') not in (None, *old))
        self.pid = seen['pid']
        self.launcher = parent(self.pid)
        self.holder = parent(self.launcher)
        if not self.session:
            self.session = seen['session']
        # An updated launcher starts a session anew when nothing was said in it.
        if self.fresh:
            self.session = seen['session']
            self.fresh = False
        check('session', self.session, seen['session'])

    def verify(self):
        if not self.up:
            check('status', 'none', self.status())
            check('nothing-left', set(), self.agents())
            return
        check('agent-goes-on', True, live(self.pid))
        check('status', 'running', self.status())
        check('one-agent', {self.pid}, self.agents())
        seen = self.report()
        check('same-agent', self.pid, seen['pid'])
        check('open', self.open, bool(seen['primary']))
        check('answers', self.answers, seen['answers'])
        check('draft', self.draft, seen['input'])
        with (self.home/'sessions'/self.session/'launcher.lock').open('a') as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                raise Violation('writer-lock', 'held', 'free')

    def ended(self, rule):
        pids = (self.pid, self.launcher, self.holder)
        if not await_(lambda: not any(map(live, pids)), SLOW):
            raise Violation(rule, 'all ended', [live(p) for p in pids])
        self.up = self.open = False
        self.answers, self.draft, self.session = [], '', ''

    def together(self, count, *args):
        ps = [sp.Popen([self.rig, *args], env=self.env, cwd=self.lab, stdin=sp.DEVNULL, stdout=sp.PIPE, stderr=sp.STDOUT, text=True) for _ in range(count)]
        out = []
        for p in ps:
            try:
                out.append((p.wait(timeout=SLOW+20), p.stdout.read()[-160:]))
            except sp.TimeoutExpired:
                p.kill()
                raise Violation('caller-returns', args, 'waits') from None
        return out

    # Steps
    def advance(self, op, *args):
        op = op.removeprefix('win-')
        if op != 'launch' and not self.up:
            self.do_launch(1)
        if op in ('close', 'type') and not self.open:
            self.do_show('--window', 1)
        getattr(self, 'do_'+op)(*args)

    def do_launch(self, count):
        require(not self.up)
        old = {self.report().get('pid')}
        out = self.together(count, '--window')
        check('start-result', [0]*count, [code for code, _ in out])
        self.born(old)
        self.turns = 0
        self.until('opens', 'a window', lambda s: s.get('primary'))
        self.up = self.open = True

    def do_close(self, answer, times):
        require(self.open)
        self.send('close' if times == 1 else 'double-close')
        if self.choice in ('keep', 'quit'):
            answer = self.choice
        else:
            self.until('asks', 'the question', lambda s: s.get('asking') and s.get('front'))
            check('still-open', True, bool(self.report()['primary']))
            time.sleep(.55)
            self.send({'keep': 'enter', 'esc': 'esc', 'quit': 'quit'}[answer])
            if answer == 'esc':
                self.until('cancels', 'no question', lambda s: not s.get('asking'))
                return
            self.choice = answer
        if answer == 'quit':
            self.ended('quits')
        else:
            self.until('closes', 'no window', lambda s: s.get('primary') is None and s.get('removed'))
            self.open = False
        check('choice', self.choice, (self.home/'window-close').read_text())

    def do_show(self, how, count):
        out = self.together(count, *(['--window'] if how == '--window' else ['node', 'attach']))
        check('show-result', [0]*count, [code for code, _ in out])
        # The caller returns only once the window is there.
        self.until('shows', 'a window', lambda s: s.get('primary'), 2)
        self.open = True

    def do_turn(self):
        self.turns += 1
        self.answers.append(f'answer{self.turns:02}')
        self.send(f'question {self.turns}')
        self.until('answers', self.answers, lambda s: s.get('answers') == self.answers)

    def do_type(self):
        require(self.open)
        # The desktop gives a new window the keys a moment after it is there.
        def focused(node):
            return node.get('focused') and node.get('name') == 'rig' or any(map(focused, node.get('nodes', [])))
        if not await_(lambda: focused(json.loads(sp.check_output(['swaymsg', '-t', 'get_tree', '-r'], env=dict(os.environ)))), 5):
            raise Violation('focus', 'the window', 'not focused')
        word = 'ab'+str(len(self.draft) % 10)
        done = sp.run(['wtype', '-s', '400', word, '-s', '100'], env=dict(os.environ), timeout=10)
        require(done.returncode == 0)
        self.draft += word
        self.until('typed', self.draft, lambda s: s.get('input') == self.draft, 4)

    def do_prefer(self, choice):
        self.send('/window '+choice)
        path = self.home/'window-close'
        if not await_(lambda: path.exists() and path.read_text() == choice, 5):
            raise Violation('preference', choice, path.exists() and path.read_text())
        self.choice = '' if choice == 'ask' else choice

    def do_reload(self, how):
        if how == 'update':
            new = self.bin/'new'
            shutil.copy2(self.bins/'rig', new)
            new.rename(self.rig)
        old = self.pid
        self.fresh = how == 'update' and not self.answers
        self.send('/reload')
        self.born({old})
        check('previous-writer', False, live(old))
        if not await_(lambda: self.status() == 'running', SLOW):
            raise Violation('ready-again', 'running', self.status())
        self.turns = 0
        if self.open:
            self.until('open-again', 'a window', lambda s: s.get('primary'))
        else:
            time.sleep(.6)
        seen = self.report()
        if seen['input'] in ('', self.draft):
            self.draft = seen['input']
        if how == 'update':
            check('new-launcher', True, Path(f'/proc/{self.launcher}/exe').samefile(self.rig))

    def do_elsewhere(self):
        env = dict(self.env, DISPLAY=':77', WAYLAND_DISPLAY='', XDG_SESSION_ID='other')
        for args in (['--window'], ['node', 'attach']):
            out = self.call(*args, env=env)
            check('elsewhere', (True, True), (out.returncode != 0, 'Wayland' in out.stderr))
        check('elsewhere-status', 'running', self.call('node', 'status', env=env).stdout.strip())

    def do_start(self):
        check('no-second', True, self.call('node', 'start').returncode != 0)

    def do_named(self):
        check('not-this-window', True, self.call('--window', '-r', 'no such session').returncode != 0)

    def do_twin(self):
        other = Path(str(self.home)+' ')
        other.mkdir(exist_ok=True)
        env = dict(self.env, RIG_HOME=str(other))
        check('twin', ('none', True), (self.call('node', 'status', env=env).stdout.strip(),
                                       self.call('node', 'stop', '--yes', env=env).returncode != 0))

    def ask(self):
        master, slave = os.openpty()
        p = sp.Popen([self.rig, 'node', 'stop'], env=self.env, cwd=self.lab, stdin=slave, stdout=sp.PIPE, stderr=sp.STDOUT)
        os.close(slave)
        time.sleep(.4)
        return p, master

    def do_refuse(self, answer):
        p, master = self.ask()
        os.write(master, answer.encode()+b'\n')
        p.wait(timeout=SLOW)
        os.close(master)
        check('refused-stop', True, live(self.pid))

    def do_pause(self, who):
        pid = getattr(self, 'pid' if who == 'agent' else who)
        os.kill(pid, signal.SIGSTOP)
        try:
            check('paused-status', 'not answering' if who == 'holder' else 'running', self.status())
            shown = sp.Popen([self.rig, '--window'], env=self.env, cwd=self.lab, stdin=sp.DEVNULL, stdout=sp.PIPE, stderr=sp.STDOUT)
            time.sleep(.4)
            if who == 'agent':
                check('waits-for-window', None, shown.poll())
        finally:
            os.kill(pid, signal.SIGCONT)
        code = shown.wait(timeout=SLOW+10)
        if who != 'holder':
            check('show-result', 0, code)
            self.open = True
        elif code == 0:
            self.open = True
        self.until('shows' if self.open else 'stays', self.open, lambda s: bool(s.get('primary')) == self.open, 3)

    def do_stop(self, _):
        out = self.call('node', 'stop', '--yes')
        check('stop-result', (0, False), (out.returncode, live(self.pid)))
        self.ended('stops')

    def do_quit(self, _):
        self.send('/quit')
        self.ended('quits')

    def do_late(self, _):
        p, master = self.ask()
        self.do_stop(_)
        self.do_launch(1)
        os.write(master, b'y\n')
        code = p.wait(timeout=SLOW)
        os.close(master)
        check('late-answer', (True, True), (code != 0, live(self.pid)))

    def do_kill(self, who):
        os.kill(getattr(self, 'pid' if who == 'agent' else who), signal.SIGKILL)
        self.ended('unowned-'+who)

    def cleanup(self):
        token = b'RIG_LIFE='+os.fsencode(self.lab)
        for _ in range(2):
            for proc in Path('/proc').glob('[0-9]*'):
                try:
                    if token in (proc/'environ').read_bytes().split(b'\0'):
                        os.kill(int(proc.name), signal.SIGKILL)
                except OSError:
                    pass
            time.sleep(.05)
