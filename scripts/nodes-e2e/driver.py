"""Linux process and terminal side of the real-windows driver. CI only."""

import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess as sp
import sys
import time
from urllib.parse import urlsplit

LAB = Path(os.environ['LAB'])
ROOT = Path(os.environ['GITHUB_WORKSPACE'])
RIG = LAB / 'rig'
SOCKET = LAB / 'tmux'
STATUS = re.compile(r'Process (\d+) has the links, with the session ([\d-]+)\. Agents at work: (\d+)\.')


def pause(phase):
    delay = int(os.environ.get(phase + '_MS', 0))
    if delay:
        log(phase, 'ms', delay)
        time.sleep(delay / 1000)


def shape(relay):
    # Only the relay TCP sockets. Model, browser and control traffic stay local.
    port = str(urlsplit(relay).port)

    def tc(*args):
        sp.run(['sudo', '-n', 'tc', *args], check=True)

    tc('qdisc', 'add', 'dev', 'lo', 'root', 'handle', '1:', 'prio', 'bands', '3',
       'priomap', *(['0'] * 16))
    tc('qdisc', 'add', 'dev', 'lo', 'parent', '1:3', 'handle', '30:', 'netem',
       'delay', os.environ['DELAY_MS'] + 'ms', 'loss', os.environ['LOSS'] + '%')
    for field in ['sport', 'dport']:
        tc('filter', 'add', 'dev', 'lo', 'protocol', 'ip', 'parent', '1:', 'prio', '1',
           'u32', 'match', 'ip', 'protocol', '6', '0xff', 'match', 'ip', field,
           port, '0xffff', 'flowid', '1:3')


class Lacks(Exception):
    """The product has no such action. Timeouts are not this."""


def log(*args):
    print(*args, file=sys.stderr, flush=True)


def until(label, probe, timeout=45):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = probe()
        if result:
            return result
        time.sleep(.1)
    raise TimeoutError(label)


def tmux(*args, data=None):
    return sp.run(['tmux', '-S', SOCKET, '-f', '/dev/null', *args], input=data,
                  text=True, stdout=sp.PIPE, check=True, timeout=10).stdout


class Terminal:
    """Read the terminal's cell grid, never the application's output stream."""
    def __init__(self, machine, *args):
        self.machine = machine
        self.agent = None
        self.pane = tmux('new-window', '-dP', '-F', '#{pane_id}', '-c', machine.cwd,
                         'exec ' + shlex.join(machine.command(*args))).strip()

    def text(self):
        return tmux('capture-pane', '-pt', self.pane)

    def expect(self, pattern, timeout=45):
        try:
            return until(pattern, lambda: re.search(pattern, self.text()), timeout)
        except TimeoutError:
            # Never include the single-use invitation in a failure log.
            log(self.machine.name, re.sub(r'[A-Za-z0-9_-]{64,}', '[redacted]', self.text()).strip()[-1800:])
            raise

    def key(self, key):
        tmux('send-keys', '-t', self.pane, key)

    def type(self, text, key='Enter'):
        tmux('load-buffer', '-', data=text)
        tmux('paste-buffer', '-dpt', self.pane)
        self.key(key)

    def whole(self):
        # Never splice or deduplicate rows. Return a short conversation only
        # if paging up and back leaves every row unchanged.
        bottom = self.text()
        self.key('PageUp')
        time.sleep(.5)
        above = self.text()
        self.key('PageDown')
        time.sleep(.5)
        if bottom == above == self.text():
            return bottom

    def exited(self):
        return tmux('display-message', '-pt', self.pane, '#{pane_dead}').strip() == '1'

    def finish(self, success=True):
        until('terminal exit', self.exited, 30)
        code = tmux('display-message', '-pt', self.pane, '#{pane_dead_status}').strip()
        if success and code != '0':
            raise RuntimeError(f'{self.machine.name} terminal exited {code}')
        tmux('kill-pane', '-t', self.pane)

    def detach(self):
        tmux('send-keys', '-H', '-t', self.pane, '1c', '1c')
        self.finish()


def seed_home(home):
    # Reuse dependency objects, never the agent, its Cargo fingerprints, or
    # the launcher's staged copy. The generated project and target are private.
    seed = LAB / 'seed/rig'
    home.mkdir(parents=True)
    shutil.copy2(seed / 'settings.toml', home)
    shutil.copytree(seed / 'project', home / 'project', symlinks=True)

    def dependency(src, dst):
        if Path(src).suffix in ('.rlib', '.rmeta', '.so', '.a', '.o'):
            return os.link(src, dst)
        return shutil.copy2(src, dst)

    shutil.copytree(seed / 'target', home / 'target', symlinks=True,
                    ignore=shutil.ignore_patterns('rig-harness-agent*', 'rig_harness_agent*'),
                    copy_function=dependency)


def digest(path):
    with path.open('rb') as binary:
        return hashlib.file_digest(binary, 'sha256').hexdigest()


class Machine:
    def __init__(self, name, slot, relay, env):
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,31}', name):
            raise ValueError('invalid test hostname')
        self.name = name
        self.launcher = RIG
        self.home = LAB / slot / 'rig'
        seed_home(self.home)
        self.cwd = self.home.parent / 'work'
        self.cwd.mkdir()
        self.env = dict(PATH=os.environ['PATH'], HOME=str(self.home.parent),
                        RIG_HOME=str(self.home), RIG_SOURCE=str(ROOT), LANG='C.UTF-8',
                        CARGO_HOME=str((LAB / 'cargo').resolve()), CARGO_NET_OFFLINE='true',
                        CARGO_INCREMENTAL='0', RUSTFLAGS='-Copt-level=0 -Cdebuginfo=0',
                        RUSTUP_HOME=os.environ.get('RUSTUP_HOME', str(Path.home() / '.rustup')),
                        E2E_RELAY=relay, TERM='tmux-256color')
        self.env.update(env)
        self.session = None
        self.pid = None
        self.agent = None

    def command(self, *args):
        # The node takes its name from uname. Drop privileges before invoking Rig.
        return ['sudo', '-n', 'unshare', '--uts', '--fork', 'sh', '-ec',
                'hostname "$1"; shift; exec "$@"', 'uts', self.name, 'setpriv',
                '--reuid', str(os.getuid()), '--regid', str(os.getgid()), '--clear-groups',
                'env', '-i', *(f'{k}={v}' for k, v in self.env.items()), str(self.launcher), *args]

    def cli(self, *args, timeout=10, ok=True):
        run = sp.run([self.launcher, *args], cwd=self.cwd, env=self.env, stdin=sp.DEVNULL,
                     text=True, stdout=sp.PIPE, stderr=sp.STDOUT, timeout=timeout)
        if ok and run.returncode:
            raise RuntimeError(f'{self.name} {args}: {run.stdout}')
        return run

    def build_plugins(self):
        # These plugins were not in the dependency seed. Only the standalone
        # build can fetch crates. The held Rig still starts offline.
        self.env['CARGO_NET_OFFLINE'] = 'false'
        try:
            self.cli('build', timeout=240)
        finally:
            self.env['CARGO_NET_OFFLINE'] = 'true'

    def status(self):
        # Without a listener, status runs the disk-only agent and can race startup.
        path = str(self.home / 'node/control.sock')
        sockets = Path('/proc/net/unix').read_text().splitlines()
        if not any(line.endswith(' ' + path) and ' 00010000 ' in line for line in sockets):
            return ''
        return self.cli('node', 'status', ok=False).stdout

    def ready(self, previous=None, screen=None):
        def check():
            if screen is not None and screen.exited():
                raise RuntimeError('launcher exited before ready')
            status = STATUS.search(self.status())
            return status if status and int(status[1]) != previous else None
        found = until(f'{self.name} node status', check, 120)
        if self.session and self.session != found[2]:
            raise AssertionError(f'{self.name} resumed the wrong session')
        self.pid, self.session = int(found[1]), found[2]
        log(self.name, 'status', self.status().strip())
        actual = digest(Path(f'/proc/{self.pid}/exe'))
        built = digest(self.home / 'target/debug/rig-harness-agent')
        source = (self.home / 'project/src/main.rs').read_text()
        tools = [name for name in ('ShellTool', 'ReadTool') if f'::{name}>' in source]
        log(self.name, 'agent SHA256', actual, 'home build', built, 'generated tools', tools)
        assert actual == built, f'{self.name} did not start its own build'

    def start(self):
        began = time.monotonic()
        args = ['-r', self.session] if self.session else []
        screen = Terminal(self, 'node', 'start', *args)
        try:
            self.ready(screen=screen)
            log(self.name, 'start to status seconds', round(time.monotonic() - began, 3))
            screen.expect('keeps running with no window open|qwen3', 40)
            log(self.name, 'start to drawn seconds', round(time.monotonic() - began, 3))
            return screen
        except Exception:
            history = tmux('capture-pane', '-pt', screen.pane, '-S', '-100')
            log('start failed:', re.sub(r'[A-Za-z0-9_-]{64,}', '[redacted]', history).strip()[-2400:])
            build = self.home / 'build.log'
            if build.exists():
                log('last build:', build.read_text(errors='replace')[-1600:])
            raise

    def crash(self):
        pause('KILL')
        status = STATUS.search(self.status())
        assert status and int(status[1]) == self.pid and status[2] == self.session
        os.kill(self.pid, signal.SIGKILL)
        until('killed process exits', lambda: not Path(f'/proc/{self.pid}').exists())
        self.pid = None

    def stop(self):
        run = self.cli('node', 'stop', '--yes', timeout=35, ok=False)
        if run.returncode and STATUS.search(self.status()):
            raise RuntimeError(run.stdout)
        self.pid = None


def connected(a, b):
    for x, y in [(a, b), (b, a)]:
        until(f'{x.name} to {y.name}', lambda: f'{y.name}: connected,' in x.status())


def pair(a, b):
    invitation = Terminal(a, 'node', 'invite')
    invitation.expect('able to run any command as you')
    code = invitation.expect(r'(?m)^([A-Za-z0-9_-]{64})$')[1]
    joining = Terminal(b, 'node', 'pair')
    joining.expect('not shown as you type')
    joining.expect('able to run any command as you')
    tmux('send-keys', '-lt', joining.pane, '--', code)
    joining.key('Enter')
    check = joining.expect(rf'{re.escape(b.name)}: ([a-z]+ [a-z]+)\b')
    shown = invitation.expect(rf'{re.escape(b.name)} shows: ([a-z]+ [a-z]+)\b')
    assert shown[1] == check[1], 'different check words'
    invitation.expect('both words the same')
    log('matched both check words for', b.name)
    invitation.type('y')
    invitation.expect(rf'{re.escape(b.name)} is paired\.')
    joining.expect(rf'{re.escape(a.name)} is paired\.')
    invitation.finish()
    joining.finish()
    connected(a, b)


class Driver:
    def __init__(self):
        self.machines = {}
        self.screens = {}
        self.audio = contextlib.ExitStack()
        self.laptop = None
        self.voice = None
        self.next_snapshot = None
        self.closed = set()
        self.repaired = set()
        self.blocked = False
        self.server = sp.Popen([LAB / 'e2e_relay'], text=True, stdout=sp.PIPE)
        self.relay = self.server.stdout.readline().strip()
        address = urlsplit(self.relay)
        assert address.hostname == '127.0.0.1' and address.port
        self.rule = ['OUTPUT', '-o', 'lo', '-p', 'tcp', '--dport', str(address.port),
                     '-j', 'REJECT', '--reject-with', 'tcp-reset']
        tmux('new-session', '-d', '-s', 'lab', '-x', '200', '-y', '500', 'sleep 3600')
        tmux('set-option', '-g', 'status', 'off')
        tmux('set-option', '-gw', 'remain-on-exit', 'on')

    def machine(self, name, env=None):
        slot = ('alpha', 'bravo', 'charlie', 'delta', 'echo', 'foxtrot')[len(self.machines)]
        machine = Machine(name, slot, self.relay, env or {})
        self.machines[name] = machine
        return machine

    def cut(self, blocked):
        # This relay carries only the links between the two machines, not model HTTP.
        if self.blocked != blocked:
            sp.run(['sudo', '-n', 'iptables', '-I' if blocked else '-D', *self.rule], check=True)
            self.blocked = blocked

    def windows(self):
        return [dict(name=name, agent=view.agent, text=view.text().splitlines())
                for name, view in self.screens.items() if view.agent and self.visible(view)]

    @staticmethod
    def visible(view):
        return (not isinstance(view, Terminal) or view.machine.pid) and not view.exited()

    def at_work(self):
        total = 0
        for machine in self.machines.values():
            if machine.pid:
                status = STATUS.search(machine.status())
                if not status:
                    return None
                total += int(status[3])
        return total

    def close(self):
        self.cut(False)
        for screen in self.screens.values():
            if not isinstance(screen, Terminal):
                screen.detach()
        try:
            for machine in self.machines.values():
                try:
                    machine.stop()
                except Exception as error:
                    log('cleanup:', error)
                    if machine.pid:
                        machine.crash()
        finally:
            self.audio.close()
            self.server.terminate()
            self.server.wait(timeout=10)
            tmux('kill-server')
            trace = LAB / 'laptop.trace'
            if trace.exists():
                log('laptop trace (epoch seconds):\n' + trace.read_text())
            # Keep evidence and logs, but not a full Cargo target per test home.
            for machine in self.machines.values():
                shutil.rmtree(machine.home / 'target')

    def start(self, machine):
        screen = machine.start()
        if machine == self.laptop:
            # Voice adds agent 33. The story's local history is agent 1's,
            # independent of whom the page picks for spoken words.
            screen.type('/agent 1')
            screen.expect('Selected: agent 1 ', 10)
            self.voice = screen
        else:
            screen.detach()

    def act(self, action):
        what = action['do']
        log('driver action', action)
        self.next_snapshot = time.monotonic() + 10
        name = action.get('surface')
        machine = self.machines.get(action.get('node'))
        if what == 'start_node':
            # One fresh main agent is already part of every Rig startup.
            self.start(machine)
            for other in self.machines.values():
                if other != machine and other.pid:
                    pair(other, machine)
        elif what == 'companion':
            from firefox import Tab
            laptop = self.laptop
            target = self.machines[action['agent']['node']]
            tab = next((s for s in self.screens.values()
                        if isinstance(s, Tab) and s.machine == laptop), None)
            if tab is None:
                with contextlib.ExitStack() as stack:
                    tab = Tab(laptop)
                    stack.callback(tab.detach)
                    tab.talk(target)
            else:
                watched = tab.agent
                tab.talk(target)
                if watched:
                    tab.watch(watched)
        elif what == 'say':
            from voice import tap
            tap(self.voice)
        elif what == 'add_agent':
            owner = self.machines[action['agent']['node']]
            if owner.agent:
                raise Lacks('another main agent')
            owner.agent = action['agent']
        elif what == 'open_surface':
            if name in self.closed:
                pause('CLOSED')
                self.closed.remove(name)
            if len(self.machines) > 1 and name != 'terminal':
                from firefox import Tab
                screen = Tab(machine)
                if machine in self.repaired:
                    # A new tab can paint the previous pairing before loading
                    # the live list. Record both before choosing by visible name.
                    self.screens[name] = screen
                    first = screen.text()
                    log('re-pair first frame:', first)
                    if 'Please see to q' in first:
                        log('STALE prior pairing chat')
                    time.sleep(2)
                    log('re-pair before choice:', screen.text())
            else:
                screen = Terminal(machine, 'node', 'attach')
                screen.expect('qwen3')
            self.screens[name] = screen
        elif what == 'close_surface':
            self.screens.pop(name).detach()
            self.closed.add(name)
        elif what == 'watch':
            screen = self.screens[name]
            if isinstance(screen, Terminal):
                if screen.machine.agent != action['agent']:
                    raise Lacks('no remote window in rig node attach')
                screen.agent = action['agent']
            else:
                screen.watch(action['agent'])
        elif what in ('type', 'queue'):
            screen = self.screens[name]
            if os.environ.get('SHAPE') == 'type':
                shape(self.relay)
            screen.type(action['text'], 'Tab' if what == 'queue' else 'Enter')
            if what == 'queue':
                # A local echo alone does not show that the server got the message.
                other = next(view for view in self.screens.values()
                             if view != screen and view.agent == screen.agent)
                until('queued message in the other window', lambda: action['text'] in other.text())
                log('queue witness:', other.text())
        elif what == 'stop':
            self.screens[name].key('Escape')
        elif what in ('report', 'compact'):
            screen = next((s for s in self.screens.values()
                           if isinstance(s, Terminal) and s.agent == action['agent']), None)
            if screen is None:
                raise Lacks(f'{what} requires the agent terminal')
            screen.type('/compact' if what == 'compact' else action['text'])
        elif what in ('cut', 'heal'):
            if len(self.machines) != 2:
                raise Lacks('cut needs exactly two nodes')
            a, b = self.machines.values()
            pause(what.upper())
            if what == 'heal' and os.environ.get('SHAPE') == 'heal':
                shape(self.relay)
            self.cut(what == 'cut')
            if what == 'cut':
                # Only a watching tab has outstanding reads.
                until('link lost', lambda: f'{b.name}: disconnected,' in a.status()
                      or f'{a.name}: disconnected,' in b.status(), 120)
            else:
                began = time.monotonic()
                connected(a, b)
                log('METRIC reconnect', round(time.monotonic() - began, 3))
        elif what == 'unpair':
            pause('REMOVE')
            for other in self.machines.values():
                if other != machine:
                    other.cli('node', 'unpair', machine.name)
                    machine.cli('node', 'unpair', other.name)
            for key, screen in list(self.screens.items()):
                if screen.machine == machine:
                    self.screens.pop(key).detach()
        elif what == 'pair':
            self.repaired.add(machine)
            for other in self.machines.values():
                if other != machine:
                    pair(other, machine)
        elif what == 'crash':
            machine.crash()
            if machine == self.laptop:
                self.voice.finish(success=False)
                self.voice = None
            for screen in self.screens.values():
                if screen.machine == machine and isinstance(screen, Terminal):
                    screen.finish(success=False)
        elif what == 'restart':
            began = time.monotonic()
            self.start(machine)
            log('METRIC restart', round(time.monotonic() - began, 3))
            for key, screen in list(self.screens.items()):
                if screen.machine == machine and isinstance(screen, Terminal):
                    current = Terminal(machine, 'node', 'attach')
                    current.expect('qwen3')
                    current.agent = screen.agent
                    self.screens[key] = current
        else:
            raise Lacks(what)

    def request(self, request):
        op = request['op']
        if op == 'setup':
            for name, spec in request['nodes'].items():
                machine = self.machine(name, spec['env'])
                if LAB.name == 'removed' and name == 'laptop':
                    machine.env['E2E_TRACE'] = str(LAB / 'laptop.trace')
                (machine.cwd / 'AGENTS.md').write_text(spec['context'])
                settings = machine.home / 'settings.toml'
                config = settings.read_text().replace('ollama/qwen3', spec['model'])
                disabled = 'ReadTool' if 'NODES_PORT' in spec['env'] else 'ShellTool'
                config = config.replace('[plugins]', f'[plugins]\ndisable = ["rig_basics::coding_tools::{disabled}"]')
                settings.write_text(config)
                if spec.get('speech'):
                    from voice import sound
                    self.laptop = machine
                    sound(self.audio, machine, spec['speech'])
                    machine.build_plugins()
        elif op == 'voice':
            return self.voice.text().splitlines()
        elif op == 'act':
            self.act(request['action'])
        elif op == 'windows':
            views = self.windows()
            if self.next_snapshot and time.monotonic() >= self.next_snapshot:
                log('still waiting, agents at work:', self.at_work())
                if self.voice:
                    log('voice terminal:', self.voice.text().strip()[-2000:])
                for view in views:
                    log(view['name'], '\n'.join(view['text']).strip()[-2000:])
                self.next_snapshot = time.monotonic() + 30
            return views
        elif op == 'whole':
            agent = request['agent']
            for name, view in self.screens.items():
                if view.agent == agent and self.visible(view):
                    text = view.whole()
                    if text is not None:
                        return dict(name=name, agent=agent, text=text.splitlines())
                    return None
            # The tab may have switched away. Read the other agent at home.
            machine = self.machines[agent['node']]
            if machine.pid and machine.agent == agent:
                view = self.voice if machine == self.laptop else Terminal(machine, 'node', 'attach')
                try:
                    view.expect('qwen3')
                    text = view.whole()
                    if text is not None:
                        return dict(name='local', agent=agent, text=text.splitlines())
                finally:
                    if view != self.voice:
                        view.detach()
            return None
        elif op == 'at_work':
            return self.at_work()
        elif op == 'session':
            machine = self.machines[request['node']]
            if machine.session:
                return str(machine.home / 'sessions' / machine.session)
        else:
            raise ValueError(op)


if __name__ == '__main__':
    with contextlib.closing(Driver()) as driver:
        for line in sys.stdin:
            request = json.loads(line)
            if request['op'] == 'stop':
                break
            try:
                print(json.dumps({'ok': driver.request(request)}), flush=True)
            except Lacks as missing:
                print(json.dumps({'unsupported': str(missing)}), flush=True)
            except Exception as error:
                if request['op'] != 'act':
                    raise
                log('driver failed:', request['action']['do'], error)
                print(json.dumps({'failed': str(error)}), flush=True)
