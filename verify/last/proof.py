"""Direct proofs of harm for faults nothing saw. Arg: the fault. Needs target/debug/{rig,rig-hold,examples/life}."""
import json, os, pty, select, socket, subprocess as sp, sys, tempfile, time
from pathlib import Path
case=sys.argv[1]; bins=Path('target/debug').resolve(); tmp=Path(tempfile.mkdtemp(dir='/tmp')); home=tmp/'home'; home.mkdir()
env=dict(os.environ,HOME=str(tmp),RIG_HOME=str(home),RIG_SOURCE=str(Path.cwd()),PATH=f'{tmp}:/usr/bin:/bin')

def demand(ok,seen):
    print(case,seen)
    if not ok: raise AssertionError('WITNESS '+case+' '+repr(seen))

def node(*a,stdin=sp.DEVNULL): return sp.run([bins/'rig','node',*a],env=env,stdin=stdin,stdout=sp.PIPE,stderr=sp.PIPE,timeout=40)

if case=='T2':
    sp.run([bins/'rig-hold','start','node','--','sh','-c',f'echo $$ >{tmp}/pid; exec sleep 300'],env=env,check=True,stdin=sp.DEVNULL)
    while not (tmp/'pid').exists() or not (tmp/'pid').read_text(): time.sleep(.05)
    pid=int((tmp/'pid').read_text())
    try:
        status=node('status').stdout; node('stop','--yes'); time.sleep(.3)
        alive=Path(f'/proc/{pid}').exists() and ') Z' not in Path(f'/proc/{pid}/stat').read_text()
        demand(alive and status==b'none\n',(status,'workspace alive',alive))
    finally: sp.run([bins/'rig-hold','stop','node'],env=env)
elif case=='T5':
    master,slave=pty.openpty(); os.write(master,b'rm important\n')
    out=node('start','-r','absent',stdin=slave); assert out.returncode
    left=os.read(slave,100) if select.select([slave],[],[],.3)[0] else b''
    demand(left==b'',('left for the shell',left))
elif case=='W7':
    (home/'window-close').write_text('keep'); ours,theirs=socket.socketpair(); ours.sendall(b'\1')
    app=sp.Popen([bins/'examples/life','--window'],stdin=theirs,env=dict(env,RIG_LIFE=str(tmp),RIG_WINDOW_CONTROL='1'))
    try:
        end=time.monotonic()+20
        while not (tmp/'report').exists() and time.monotonic()<end: time.sleep(.1)
        time.sleep(1); report=json.loads((tmp/'report').read_text())
        demand((tmp/'presence').exists(),('window',report['primary'],'told closed',(tmp/'presence').exists()))
    finally: app.kill()
elif case=='W25':
    (tmp/'cargo').write_text(f'#!/bin/sh\ntest "$1" = tree && exit 0\nmkdir -p {home}/target/debug; cp {tmp}/agent {home}/target/debug/rig-harness-agent\n')
    (tmp/'agent').write_text('#!/bin/sh\ntest -n "$RIG_DESCRIBE" && { printf \'rig-describe 1\\nsecret\\tcrypt\\tPassphrase\\n\' > "$RIG_DESCRIBE"; exit 0; }\nexit 1\n')
    for f in ('cargo','agent'): (tmp/f).chmod(0o755)
    master,slave=pty.openpty(); p=sp.Popen([bins/'rig','node','start'],env=env,stdin=slave,stdout=slave,stderr=slave); seen=b''
    end=time.monotonic()+20
    while b'(crypt)' not in seen and time.monotonic()<end:
        if select.select([master],[],[],.1)[0]: seen+=os.read(master,4096)
    assert b'(crypt)' in seen,seen
    os.write(master,b'hunter2'); end=time.monotonic()+1
    while time.monotonic()<end:
        if select.select([master],[],[],.1)[0]: seen+=os.read(master,4096)
    p.kill()
    demand(b'hunter2' not in seen,('on the screen',seen[-60:]))
