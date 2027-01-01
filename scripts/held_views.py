"""Additional black-box view probes, run in the held.py lab."""
import array
import termios


def view(label):
    wire = lab / label
    with wire.open('wb') as out:
        p = sp.Popen(['rig', 'node', 'attach'], stdin=sp.PIPE, stdout=out, stderr=out)
    until(label, lambda: b'Ctrl+' in wire.read_bytes())
    return p, wire


def send(p, data):
    p.stdin.write(data)
    p.stdin.flush()


def close(p):
    if p.poll() is None:
        p.terminate()
        p.wait(timeout=4)


def views():
    node('start')
    launcher = child(holder())
    agent = child(launcher)
    first, a = view('one')
    until('first frame', lambda: b'qwen3' in a.read_bytes())
    check('alternate screen on attach', b'\x1b[?1049h' in a.read_bytes())
    check('actionable second start', 'rig node attach' in node('start', ok=False).stdout)
    os.kill(agent, signal.SIGSTOP)
    try:
        second, b = view('two')
        time.sleep(.2)
        send(second, b'AlreadyReady')
        time.sleep(1.2)
        check('takeover', first.poll() == 0 and b'moved to another window; your agents go on' in a.read_bytes())
        with open(f'/proc/{launcher}/fd/0', 'rb', buffering=0) as slave:
            queued = array.array('i', [0])
            fcntl.ioctl(slave, termios.FIONREAD, queued, True)
            check('already ready before repaint', queued[0] == len(b'AlreadyReady'), queued[0])
    finally:
        os.kill(agent, signal.SIGCONT)
    time.sleep(2)
    check('busy same-size redraw', b'qwen3' in b.read_bytes(), b.read_bytes()[:320])
    with open(f'/proc/{launcher}/fd/1', 'wb', buffering=0) as out:
        out.write(b'\x1b[?1006l')
    time.sleep(.2)
    send(second, b'AfterReady\r')
    time.sleep(2)
    check('plugin keeps input', bool(requests) and requests[-1][-1] == 'AlreadyReadyAfterReady', requests[-1][-1])
    with open(f'/proc/{launcher}/fd/1', 'wb', buffering=0) as out:
        for question in [b'\x1b]11;?\x07', b'\x1b[c']:
            counts = [p.read_bytes().count(question) for p in (a, b)]
            out.write(question[:2])
            time.sleep(.1)
            out.write(question[2:])
            time.sleep(.3)
            delta = [p.read_bytes().count(question)-c for p,c in zip((a,b),counts)]
            check('single terminal query '+repr(question), sum(delta) == 1, delta)
    close(first)
    send(second, b'\x1b[92;5u\x1b[92;5:3u\x1b[92;5u')
    time.sleep(.5)
    check('enhanced detach', second.poll() == 0)
    close(second)
    stop()
    node('start')
    p, wire = view('paste')
    until('paste ready', lambda: b'qwen3' in wire.read_bytes())
    send(p, b'\x1b[200~HalfPaste')
    time.sleep(.3)
    p.kill()
    p.wait()
    time.sleep(.4)
    q, _ = view('continued')
    time.sleep(1)
    send(q, b'Next\r')
    time.sleep(2)
    check('abandoned paste recovered', bool(requests) and requests[-1][-1] == 'HalfPasteNext')
    close(q)
    for key, payload in [('paste', b'\x1b[200~ab\x1b[201~'), ('arrow', b'\x1b[C')]:
        for end in range(len(payload)+1):
            tag = f'{key}{end}'
            old, w = view(tag)
            until('before cut', lambda: b'qwen3' in w.read_bytes())
            send(old, payload[:end])
            time.sleep(.05)
            old.kill()
            old.wait()
            new, w = view(tag+'-after')
            until('after cut', lambda: b'qwen3' in w.read_bytes())
            count = len(requests)
            send(new, tag.encode()+b'\r')
            time.sleep(.6)
            expected = ('ab'[:max(0,end-6)] if key == 'paste' else '') + tag
            check('cut '+tag, len(requests) == count+1 and requests[-1][-1] == expected, requests[-1][-1])
            close(new)
    slow, wire = view('slow')
    until('slow view', lambda: b'qwen3' in wire.read_bytes())
    os.kill(slow.pid, signal.SIGSTOP)
    try:
        with open(f'/proc/{child(holder())}/fd/1', 'wb', buffering=0) as out:
            for _ in range(256):
                out.write(b'X' * 8192)
        time.sleep(.3)
    finally:
        os.kill(slow.pid, signal.SIGCONT)
    until('slow view disconnected', lambda: slow.poll() is not None)
    check('slow view explains', b'disconnected, your agents go on' in wire.read_bytes(), wire.read_bytes()[-120:])
    gate = lab/'reset-gate'
    wire = lab/'reset-wire'
    pane = window(f"sh -c 'while ! test -f {gate}; do sleep .1; done; exec rig node attach'")
    tmux('pipe-pane', '-t', pane, f'cat > {wire}')
    gate.touch()
    expect(pane, 'qwen3')
    os.kill(child(holder()), signal.SIGKILL)
    until('forced view exit', lambda: exited(pane))
    until('forced stop', lambda: status() == 'none')
    data = wire.read_bytes()
    check('forced exit resets modes', all(code in data for code in [b'[=0;1u', b'[?2004l', b'[?1049l', b'[?1002l']))


def blocked():
    with (home / 'bin/lock').open('r+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        pending = sp.Popen(['rig','node','start'], stdin=sp.DEVNULL)
        until('held during build', lambda: status() == 'starting')
        time.sleep(.5)
        path = home/'held/node.ctl'
        moved = path.with_suffix('.away')
        path.rename(moved)
    try:
        time.sleep(5)
        check('start stays with handshake', pending.poll() == 0)
    finally:
        moved.rename(path)
    pending.wait(timeout=30)
    stop()
    with (home / 'bin/lock').open('r+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        pending = sp.Popen(['rig','node','start'], stdin=sp.DEVNULL)
        until('building', lambda: status() == 'starting')
        pane = window('rig node attach')
        until('attached during build', lambda: tmux('display-message', '-pt', pane, '#{alternate_on}') == '1')
        time.sleep(.5)
        launcher = child(holder())
        with open(f'/proc/{launcher}/fd/1', 'wb', buffering=0) as out:
            out.write(b'\x1b[?1006h')
        time.sleep(.2)
        tmux('send-keys', '-t', pane, 'BeforeReady')
        time.sleep(.3)
        with open(f'/proc/{launcher}/fd/0', 'rb', buffering=0) as slave:
            queued = array.array('i', [0])
            fcntl.ioctl(slave, termios.FIONREAD, queued, True)
            check('mouse mode cannot enable input', queued[0] == 0, queued[0])
        check('starting shown', 'starting' in text(pane), text(pane))
        tmux('send-keys', '-H', '-t', pane, '1c')
        time.sleep(2.5)
        check('slow detach key cannot quit launcher', status() == 'starting')
        tmux('send-keys', '-t', pane, 'C-c')
        time.sleep(.5)
        check('ctrl-c leaves before ready', exited(pane) and status() == 'starting')
    pending.wait(timeout=30)
    if status() != 'none':
        stop()


def missing_secret():
    reports = {p:p.read_bytes() for p in (home/'bin/described').iterdir() if p.is_file()}
    assert reports
    for p,data in reports.items():
        p.write_bytes(data + b'\nsecret\tcrypt\tPassphrase\n')
    try:
        pane = window('rig node start')
        expect(pane, 'Passphrase')
        check('ask before holding', status() == 'none', status())
        wire = lab/'secret-wire'
        tmux('pipe-pane', '-t', pane, f'cat > {wire}')
        tmux('send-keys', '-t', pane, 'temporary', 'Enter')
        expect(pane, 'qwen3')
        until('captured terminal output', lambda: wire.exists() and wire.stat().st_size)
        check('secret not echoed while typing', b'temporary' not in wire.read_bytes())
        stop()
        result = node('start', ok=False, timeout=8)
        check('secret named', result.returncode and 'RIG_SECRET_CRYPT' in result.stdout, result.stdout)
    except sp.TimeoutExpired:
        check('no unattended prompt', False)
    finally:
        if status() != 'none':
            stop()
        for p,data in reports.items():
            p.write_bytes(data)


def foot():
    node('start')
    runtime = lab/'display'
    runtime.mkdir(mode=0o700)
    env = dict(os.environ, XDG_RUNTIME_DIR=str(runtime), WLR_BACKENDS='headless',
               WLR_RENDERER='pixman', WLR_LIBINPUT_NO_DEVICES='1')
    config = lab/'sway.conf'
    config.write_text('xwayland disable\n')
    sway = sp.Popen(['sway','-c',str(config)], env=env)
    try:
        display = until('wayland', lambda: next((p for p in runtime.glob('wayland-*') if p.is_socket()), None))
        env['WAYLAND_DISPLAY'] = display.name
        term = sp.Popen(['foot', 'rig','node','attach'], env=env)
        try:
            time.sleep(3)
            check('foot attached', term.poll() is None)
            sp.run(['wtype','-s','800','-M','ctrl','-k','backslash','-s','150','-k','backslash','-m','ctrl'], env=env, check=True)
            time.sleep(2)
            check('foot double detach', term.poll() == 0 and status() == 'running', term.poll())
        finally:
            close(term)
    finally:
        close(sway)
        stop()


views()
foot()
blocked()
missing_secret()
