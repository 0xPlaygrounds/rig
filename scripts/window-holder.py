"""Run a real launcher and its known-good probe build through reload and replacement."""
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import tempfile
import time

root = Path(tempfile.mkdtemp(dir='/tmp'))
home = root/'home'
(root/'bin').mkdir()
rig = root/'bin/rig'
source = Path('target/debug/rig').resolve()
shutil.copy(source, rig)
# Supply CI's two binaries at the Cargo boundary, not inside the launcher.
artifact = home/'target/debug/rig-harness-agent'
artifact.parent.mkdir(parents=True)
shutil.copy('target/debug/examples/life', artifact)
(root/'cargo').write_text("""#!/bin/sh
set -eu
case "$1" in
  tree) exit 0 ;;
  build) test -x "$RIG_LIFE/home/target/debug/rig-harness-agent" ;;
  install)
    cp "$RIG_LIFE/bin/rig" "$RIG_LIFE/bin/update"
    mv "$RIG_LIFE/bin/update" "$RIG_LIFE/bin/rig" ;;
  *) echo "unexpected cargo $*" >&2; exit 1 ;;
esac
""")
(root/'cargo').chmod(0o755)
os.environ.update(RIG_SOURCE=str(Path.cwd()), RIG_HOME=str(home), RIG_LIFE=str(root), HOME=str(root),
                  PATH=str(root)+':'+os.environ['PATH'])
os.chdir(root)


def run(*args, ok=True):
    p = sp.run([rig, *args], stdin=sp.DEVNULL, capture_output=True, text=True, timeout=45)
    print(args, p.returncode, p.stdout.strip(), p.stderr[-400:])
    assert (p.returncode == 0) == ok
    return p.stdout.strip()


def ready(_):
    # The example reports in Update. The harness marks ready later, in Last.
    status = run(*node, 'status')
    assert status in ('starting', 'running'), status
    return status == 'running'


def send(action):
    print('sending', action)
    (root/'tmp').write_text(action)
    (root/'tmp').rename(root/'request')


def until(label, probe):
    end = time.monotonic()+30
    state = None
    while time.monotonic() < end:
        if (root/'report').exists():
            state = json.loads((root/'report').read_text())
            if probe(state):
                print('PASS', label, state)
                return state
        time.sleep(.1)
    raise TimeoutError(label, state)


node = ['node', '--window']
try:
    starts = [sp.Popen([rig, '--window'], stdin=sp.DEVNULL) for _ in range(2)]
    assert [p.wait(timeout=45) for p in starts] == [0, 0]
    first = until('one primary', lambda s: s['primary'])
    assert len(list((home/'held').glob('window-*.ctl'))) == 1
    assert run(*node, 'status') == 'running'
    run('--window', '-r', 'not-a-session', ok=False)
    run('--window', '-p', 'not-a-show', ok=False)
    send('close')
    until('first choice', lambda s: s['asking'])
    send('keep')
    until('closed', lambda s: s['removed'] and not s['primary'])
    assert (home/'window-close').read_text() == 'keep'
    send('turn01')
    until('worked closed', lambda s: 'answer01' in s['answers'])
    pid = first['pid']
    for update in (False, True):
        if update:
            old = rig.stat().st_ino
            run('update')
            assert rig.stat().st_ino != old
            assert run(*node, 'status') == 'running'
        send('/reload')
        state = until('new agent', lambda s: s['pid'] != pid)
        assert not state['primary'] and state['session'] == first['session']
        assert 'answer01' in state['answers']
        until('ready after reload', ready)
        pid = state['pid']
    run('--window')
    until('show', lambda s: s['pid'] == pid and s['primary'])
    send('close')
    until('remembered', lambda s: s['removed'] and not s['primary'])
    run(*node, 'attach')
    until('attach', lambda s: s['pid'] == pid and s['primary'])
    send('/window quit')
    until('changed preference', lambda s: (home/'window-close').read_text() == 'quit')
    send('close')
    until('quit', lambda s: not list((home/'held').glob('window-*.ctl')))
    assert run(*node, 'status') == 'none'
    run('--window')
    until('another session', lambda s: s['pid'] != pid and s['primary'])
    send('/window ask')
    until('ask again', lambda s: (home/'window-close').read_text() == 'ask')
    send('close')
    until('question restored', lambda s: s['asking'])
    send('cancel')
    until('no answer quits', lambda s: not list((home/'held').glob('window-*.ctl')))
    run('--window')
    send('/window keep')
    until('keep again', lambda s: (home/'window-close').read_text() == 'keep')
    send('/quit')
    until('explicit quit', lambda s: not list((home/'held').glob('window-*.ctl')))
    run('--window')
    run(*node, 'stop', '--yes')
    assert run(*node, 'status') == 'none'
finally:
    for log in [*home.glob('sessions/*/agent.log'), *home.glob('build.log')]:
        print(log, log.read_text(errors='replace')[-1300:])
    if list((home/'held').glob('window-*.ctl')):
        run(*node, 'stop', '--yes')
