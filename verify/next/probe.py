"""Independent post-score witnesses. Use the frozen suite's temporary holder fixture."""
import signal
import sys
import termios

from pathlib import Path

fixture = Path('scripts/held_isolation.py').read_text().split('\nfor case in ')[0]
exec(fixture.replace("'200000000', '50000000'", "'900000000', '400000000'"))
case = sys.argv[1]


def packet(data):
    return struct.pack('<BI', 0, len(data)) + data


def size(cols=100, rows=30):
    return struct.pack('<BHH', 1, cols, rows)


def connect(user=False):
    stream = socket.socket(socket.AF_UNIX)
    stream.settimeout(4)
    stream.connect(str(home / ('hold' if user else 'held') / 'term-node.sock'))
    stream.sendall(size())
    return stream


def listen(name):
    path = home / 'held' / name
    path.parent.mkdir(exist_ok=True, mode=0o700)
    peer = socket.socket(socket.AF_UNIX)
    peer.settimeout(5)
    peer.bind(str(path))
    peer.listen()
    return peer


def view():
    master, slave = pty.openpty()
    before = termios.tcgetattr(slave)
    with listen('term-node.sock') as server:
        p = sp.Popen([rig,'node','attach'], stdin=slave, stdout=sp.PIPE)
        with server.accept()[0] as client:
            client.settimeout(3)
            assert client.recv(5, socket.MSG_WAITALL)[0] == 1
            assert termios.tcgetattr(slave) != before
            if case == 'j10':
                p.terminate()
            elif case in ('kD5','j09','kD3'):
                if case == 'kD5':
                    os.write(master,b'x')
                    premature = bool(select.select([client],[],[],.25)[0])
                    client.sendall(packet(b'\x1b[?1006h'))
                    wire = client.recv(6,socket.MSG_WAITALL)
                    p.terminate()
                    p.wait(timeout=3)
                    demand(not premature and wire==packet(b'x'), ('premature',premature,wire))
                    return
                client.sendall(packet(b'\x1b[?1006h'))
                os.write(master, b'\x1cx\x1c\x1c' if case=='j09' else b'\x1b[92;5:1u\x1b[92;5:3u\x1b[92;5:1u')
                try:
                    p.wait(timeout=2)
                    detached = True
                except sp.TimeoutExpired:
                    p.terminate()
                    p.wait(timeout=2)
                    detached = False
                wire = client.makefile('rb').read()
                demand(detached and wire==(packet(b'x') if case=='j09' else b''), ('detach',detached,wire))
                return
            else:
                client.sendall(packet(b'TAIL')+struct.pack('<Bi',2,29))
            data = p.communicate(timeout=3)[0]
            check = {'j06':p.returncode==29, 'j07':b'TAIL' in data,
                     'j10':termios.tcgetattr(slave)==before, 'kD4':data.startswith(b'\x1b[?1049h\x1b[?2004h'),
                     'kD7':b'\x1b[?1049l' in data}
            demand(check[case], (p.returncode,data,termios.tcgetattr(slave)==before))


def writer():
    with terminal(home,script='stty raw -echo; touch ready; exec cat >ledger'):
        wait(Path('ready').exists)
        with connect() as first:
            if case=='j13':
                # A single large frame forces short writes into the slave input queue.
                data = b'!pay\n'+b'_'*131072+b'END'
            elif case=='j12':
                data = b'one\ntwo\nEND'
            else:
                data = b'\x1b[200~draft'
            if case=='kD2':
                first.sendall(packet(data[:3]))
                wait(lambda: Path('ledger').read_bytes()==data[:3])
                first.sendall(packet(data[3:]))
            else:
                first.sendall(packet(data))
            if case in ('j12','j13'):
                wait(lambda: b'END' in (raw:=Path('ledger').read_bytes()) or raw.count(b'pay\n')>1)
                got=Path('ledger').read_bytes()
                demand(got==data, ('ledger length, pay count, head',len(got),got.count(b'pay\n'),got[:32]))
                return
            wait(lambda: Path('ledger').read_bytes()==data)
        time.sleep(.2)
        with connect() as second:
            second.sendall(packet(b'next'))
            wait(lambda: b'next' in Path('ledger').read_bytes())
            got=Path('ledger').read_bytes()
            demand(got==data+b'\x1b[201~next', ('takeover',got))


def resize():
    with terminal(home,True,'stty raw -echo; touch ready; read line; stty size >size; exec cat'):
        wait(Path('ready').exists)
        with connect(True) as first:
            time.sleep(.1)
            with connect(True):
                time.sleep(.1)
                first.sendall(size(92,41))
                time.sleep(.6)
                first.sendall(packet(b'go\n'))
                wait(lambda: Path('size').exists() and Path('size').stat().st_size)
                actual=Path('size').read_text().strip()
                demand(actual=='41 92',('last resize',actual))


def query():
    with terminal(home,script=r'''stty raw -echo; touch ready; read line; printf 'a\033[0cb'; exec cat'''):
        wait(Path('ready').exists)
        with connect() as old, connect() as new:
            time.sleep(.15)
            new.sendall(packet(b'go\n'))
            def received(sock):
                data=b''
                while b'b' not in data:
                    tag,n=struct.unpack('<BI',sock.recv(5,socket.MSG_WAITALL))
                    assert not tag
                    data+=sock.recv(n,socket.MSG_WAITALL)
                return data
            pair=(received(old), received(new))
            demand(pair==(b'ab',b'a\x1b[0cb'), pair)


def stop():
    if case=='kE3':
        with listen('node.ctl') as peer:
            proc=sp.Popen([rig,'node','stop','--yes'],stdout=sp.PIPE)
            with peer.accept()[0] as client:
                assert client.recv(1)==b'w'
                client.sendall(struct.pack('<IB',os.getpid(),0))
                assert client.recv(1)==b'!'
                client.sendall(b'?')
                out=proc.communicate(timeout=3)[0]
                demand(proc.returncode!=0 and b'stopped' not in out,('malformed ACK',out))
        return
    master,slave=pty.openpty()
    with terminal(home,script="trap '' HUP; touch ready; exec cat") as child:
        wait(Path('ready').exists)
        if case in ('j14','j15','kE4'):
            one=sp.Popen([rig,'node','stop','--yes'],stdout=sp.PIPE)
            time.sleep(.2)
            status=node('status').stdout.strip()
            two=node('stop','--yes') if case=='j15' else None
            out=one.communicate(timeout=3)[0]
            if case=='j14':
                demand(status==b'stopping', ('status',status))
            elif case=='j15':
                demand(one.returncode==two.returncode==0, ('two stops',out,two))
            else:
                demand(one.returncode==0 and child.wait(timeout=2)!=0, ('grace',out,one.returncode))
            return
        if case=='kE2':
            result=sp.run([rig,'node','stop'],input=b'y\n',stdout=slave,stderr=sp.PIPE,timeout=4)
        elif case=='kE5':
            result=node('stop','--help',input=b'')
        else:
            os.write(master,b'yesterday\n' if case=='kE1' else b'n\n')
            result=node('stop',*(['--yes'] if case=='kE6' else []),stdin=slave)
        time.sleep(.1)
        demand((child.poll() is None)==(case!='kE6'),('stop',result,child.poll()))


def identity():
    if case=='kA4':
        (home/'held').mkdir(mode=0o700)
        (home/'held/node.lock').touch()
        result=node('status')
        demand(result.stdout==b'none\n',result)
        return
    with terminal(home) as old:
        if case=='kA3':
            other=Path(str(home)+' ')
            other.mkdir()
            os.environ['RIG_HOME']=str(other)
            result=node('attach',input=b'\x1c\x1c')
            demand(result.returncode!=0 and old.poll() is None, result)
            return
        if case=='kC4':
            pid=Path(f'/proc/{old.pid}/task/{old.pid}/children').read_text().split()[0]
            run=home/'run'/pid
            run.mkdir(parents=True)
            (run/'ready').touch()
            with (run/'lock').open('w') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                result=node('status')
        else:
            result=node('status')
        demand(result.stdout==b'starting\n', result)


def launch():
    master,slave=pty.openpty()
    (home/'bin').mkdir()
    with (home/'bin/lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        start=sp.Popen([rig,'node','start'],stdin=slave,stdout=slave if case=='kC3' else sp.PIPE)
        try:
            if case=='kC1':
                wait((home/'held/node.ctl').exists)
                with socket.socket(socket.AF_UNIX) as ctl:
                    ctl.connect(str(home/'held/node.ctl'))
                    ctl.sendall(b'w')
                    pid,ending=struct.unpack('<IB',ctl.recv(5,socket.MSG_WAITALL))
                words=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
                demand(b'--held-unattended' in words, ('redirected output',words))
                return
            wait((home/'paused').exists)
            stopped=node('stop','--yes')
            assert stopped.returncode==0
            with listen('term-node.sock') as replacement:
                (home/'release').touch()
                redirected=bool(select.select([replacement],[],[],1.5)[0])
                wire=b''
                if redirected:
                    with replacement.accept()[0] as sock:
                        wire=sock.recv(5,socket.MSG_WAITALL)
                        sock.sendall(packet(b'OTHER HOME')+struct.pack('<Bi',2,0))
                start.wait(timeout=4)
                demand(not redirected, ('replacement got view resize',wire))
        finally:
            if start.poll() is None:
                node('stop','--yes')
                start.terminate()
                start.wait(timeout=4)


with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
    lab=Path(tmp)
    home=lab/'rig'
    home.mkdir()
    os.environ.update(HOME=tmp,RIG_HOME=str(home))
    os.chdir(tmp)
    if case in ('j14','j15','j16') or case.startswith('kE'):
        stop()
    elif case in ('j11','j12','j13','kD2'):
        writer()
    elif case in ('kC1','kC3'):
        launch()
    elif case=='j08':
        resize()
    elif case in ('kD1','kD6'):
        query()
    elif case.startswith('kA') or case=='kC4':
        identity()
    else:
        view()
