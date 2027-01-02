"""Two isolated node homes, with a private copy of the generated project each."""
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import time
import terminal

LAB = Path(os.environ['LAB'])
assert os.environ['GITHUB_ACTIONS'] == 'true' and LAB.parent == Path('/tmp')


def wait(fn, seconds=60):
    end = time.monotonic()+seconds
    while time.monotonic()<end:
        result = fn()
        if result:
            return result
        time.sleep(.1)
    raise TimeoutError(fn)


class Machine:
    def __init__(self, name):
        self.name = name
        self.home = LAB/name/'rig'
        self.work = LAB/name/'work'
        self.work.mkdir(parents=True)
        seed = LAB/'seed/rig'
        self.home.mkdir()
        shutil.copy2(seed/'settings.toml', self.home)
        shutil.copytree(seed/'project', self.home/'project', symlinks=True)
        def dependency(src, dst):
            if Path(src).suffix in ('.rlib', '.rmeta', '.so', '.a', '.o'):
                return os.link(src, dst)
            return shutil.copy2(src, dst)
        shutil.copytree(seed/'target', self.home/'target', symlinks=True,
                        ignore=shutil.ignore_patterns('rig-harness-agent*', 'rig_harness_agent*'),
                        copy_function=dependency)
        self.env = dict(PATH=os.environ['PATH'], HOME=str(self.home.parent), RIG_HOME=str(self.home),
                        RIG_SOURCE=os.environ['GITHUB_WORKSPACE'], CARGO_HOME=str(LAB/'cargo'),
                        RUSTUP_HOME=os.environ.get('RUSTUP_HOME', str(Path.home()/'.rustup')),
                        CARGO_INCREMENTAL='0', CARGO_NET_OFFLINE='true', RUSTFLAGS='-Copt-level=0 -Cdebuginfo=0',
                        CROSS_WORK=str(self.work), CROSS_LOOKUP=str(LAB/'lookup'), CROSS_NAME=name,
                        CROSS_PORT=str(42101 if name=="alpha" else 42102),
                        CROSS_RIG=str(LAB/'rig'), GITHUB_ACTIONS='true', OLLAMA_API_BASE_URL='http://127.0.0.1:11434',
                        **{k: os.environ[k] for k in ('WAYLAND_DISPLAY', 'XDG_RUNTIME_DIR') if k in os.environ})

    def ask(self, obj):
        return terminal.ask(self.home, obj)

    def start(self):
        self.proc = sp.Popen([LAB/'rig','node','serve'], cwd=self.work, env=self.env, start_new_session=True, stdin=sp.DEVNULL)
        def alive():
            assert self.proc.poll() is None, self.proc.returncode
            try:
                return self.ask({'status':True})['pid'] == self.proc.pid
            except (FileNotFoundError, ConnectionRefusedError):
                return False
        wait(alive, 10)
        return self.proc


@contextmanager
def running(*machines):
    """Stop even a partially started pair, including any replacement daemon."""
    def stop(machine):
        if getattr(machine, 'proc', None) is not None:
            machine.proc.terminate()
            machine.proc.wait(5)

    with ExitStack() as stack:
        for machine in machines:
            stack.callback(stop, machine)
            machine.start()
        yield


def pair(a,b):
    time.sleep(.5)
    with terminal.connect(a.home) as x, terminal.connect(b.home) as y:
        left, right = x.makefile('rb'), y.makefile('rb')
        terminal.send(x, {'invite':True})
        code = json.loads(left.readline())
        assert isinstance(code,str) and len(code)==64
        terminal.send(y, {'pair':code})
        name = json.loads(right.readline())
        assert name.startswith(b.name+': ') and json.loads(left.readline())==name
        terminal.send(x,True)
        assert json.loads(left.readline()) is True and json.loads(right.readline()) is True
