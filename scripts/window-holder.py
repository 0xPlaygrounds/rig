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
  build) test ! -f "$RIG_LIFE/fail-build" && test -x "$RIG_LIFE/home/target/debug/rig-harness-agent" ;;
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


node = ['node']
errors = []

def check(label, ok):
    print('PASS' if ok else 'FAIL', label)
    if not ok:
        errors.append(label)

try:
    starts = [sp.Popen([rig, '--window'], stdin=sp.DEVNULL) for _ in range(2)]
    assert [p.wait(timeout=45) for p in starts] == [0, 0]
    first = until('one primary', lambda s: s['primary'])
    assert len(list((home/'held').glob('*.ctl'))) == 1
    assert run(*node, 'status') == 'running'
    run('--window', '-r', 'not-a-session', ok=False)
    run('--window', '-p', 'not-a-show', ok=False)
    check('plain node status sees window', run('node', 'status') == 'running')
    if os.uname().sysname == 'Linux':
        other = dict(os.environ, DISPLAY=':77', WAYLAND_DISPLAY='', XDG_SESSION_ID='other')
        status = sp.check_output([rig, *node, 'status'], env=other, text=True)
        check('another login sees the same holder', status.strip() == 'running')
        refused = sp.run([rig, '--window'], env=other, capture_output=True, text=True, timeout=10)
        check('other login told where', refused.returncode != 0 and 'Wayland' in refused.stderr)
    send('picker')
    until('other picker sent', lambda s: not (root/'request').exists())
    send('double-close')
    until('first choice', lambda s: s['asking'])
    time.sleep(.5)
    check('close picker on top', json.loads((root/'report').read_text())['front'])
    check('safe close default', json.loads((root/'report').read_text())['question'] == [
        'Keep Rig running after you close this window? Your agents go on.',
        'Change later with /window', 0, ['Keep running', 'Quit Rig']])
    send('enter')
    until('closed', lambda s: s['removed'] and not s['primary'])
    assert (home/'window-close').read_text() == 'keep'
    time.sleep(.5)
    before = json.loads((root/'report').read_text())['draws']
    send('turn01')
    until('worked closed', lambda s: 'answer01' in s['answers'])
    time.sleep(.5)
    check('no hidden drawing', json.loads((root/'report').read_text())['draws'] == before)
    pid = first['pid']
    for update in (False, True, True):
        if update:
            old = rig.stat().st_ino
            run('update')
            assert rig.stat().st_ino != old
            assert run(*node, 'status') == 'running'
            if not (root/'supported').exists():
                artifact.rename(root/'supported')
                artifact.write_text('''#!/bin/sh
if test -n "$RIG_DESCRIBE"; then echo 'rig-describe 1' > "$RIG_DESCRIBE"; exit; fi
touch "$RIG_HOME/incompatible"
exit 2
''')
                artifact.chmod(0o755)
            else:
                (root/'supported').replace(artifact)
        send('/reload')
        state = until('new agent', lambda s: s['pid'] != pid)
        assert not state['primary'] and state['session'] == first['session']
        assert 'answer01' in state['answers']
        check('hidden reload tells plugins the window is closed', state['saw_closed'])
        until('ready after reload', ready)
        if (root/'supported').exists():
            check('kept window build across update', not (home/'incompatible').exists())
        pid = state['pid']
    if 'FOX' in os.environ:
        until('fox alive while hidden', lambda s: s['fox'] and not s['primary'])
    run('--window')
    until('show', lambda s: s['pid'] == pid and s['primary'] and s['draws'] > 0)
    send('close')
    until('remembered', lambda s: s['removed'] and not s['primary'])
    run(*node, 'attach')
    until('attach', lambda s: s['pid'] == pid and s['primary'])
    send('/window quit')
    until('changed preference', lambda s: (home/'window-close').read_text() == 'quit')
    send('close')
    until('quit', lambda s: not list((home/'held').glob('*.ctl')))
    assert run(*node, 'status') == 'none'
    run('--window')
    until('another session', lambda s: s['pid'] != pid and s['primary'])
    send('/window ask')
    until('ask again', lambda s: (home/'window-close').read_text() == 'ask')
    send('close')
    until('question restored', lambda s: s['asking'])
    send('esc')
    time.sleep(1)
    check('cancel stays open', run('node', 'status') == 'running' and
          not json.loads((root/'report').read_text())['asking'] and (home/'window-close').read_text() == 'ask')
    run('--window')
    send('close')
    until('question again', lambda s: s['front'])
    time.sleep(.6)
    send('close')
    time.sleep(1)
    check('second close stays open', run('node', 'status') == 'running' and
          json.loads((root/'report').read_text())['front'])
    if run('node', 'status') == 'running':
        send('quit')
        until('quit chosen', lambda s: not list((home/'held').glob('*.ctl')))
        assert (home/'window-close').read_text() == 'quit'
    run('--window')
    send('/window keep')
    until('keep again', lambda s: (home/'window-close').read_text() == 'keep')
    send('/quit')
    until('explicit quit', lambda s: not list((home/'held').glob('*.ctl')))
    run('--window')
    run('node', 'stop', '--yes')
    assert run(*node, 'status') == 'none'
    legacy = root/'legacy'
    (legacy/'bin').mkdir(parents=True)
    good = legacy/'bin/good'
    good.write_text(r"""#!/bin/sh
if test -n "$RIG_DESCRIBE"; then
    printf 'rig-describe 1\nflag\twindow\t-\tWindow\n' > "$RIG_DESCRIBE"
    exit
fi
touch "$RIG_HOME/attempted"
""")
    good.chmod(0o755)
    (root/'fail-build').touch()
    result = sp.run([rig, '--window'], env=dict(os.environ, RIG_HOME=str(legacy)),
                    capture_output=True, text=True, timeout=20)
    check('no unsupported fallback', result.returncode != 0 and not (legacy/'attempted').exists())
    check('window plugin guidance', 'rig plugin enable rig_tui::WindowPlugin' in result.stderr)
    assert not errors, errors
finally:
    for log in [*home.glob('sessions/*/agent.log'), *home.glob('build.log')]:
        lines = log.read_text(errors='replace').splitlines()
        print(log, '\n'.join(line for line in lines if 'CommandQueue has un-applied' not in line)[-3800:])
    if list((home/'held').glob('*.ctl')):
        run(*node, 'stop', '--yes')
