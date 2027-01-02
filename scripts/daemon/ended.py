"""An absent session is not proof of its end. Exercise the companion socket and paired listing."""
import fcntl
import json
import time
from lab import Machine, pair, wait
from model import serve
from terminal import connect, send


def sessions(m):
    return m.ask({'call':dict(node='local',session='',agent='',op='Sessions')})['Sessions']


def start(m,key,resume=None):
    op={'Start':dict(id=key,folder=str(m.work),resume=resume)}
    assert m.ask({'call':dict(node='local',session='',agent='',op=op)})=='Starting'
    return wait(lambda:next((row for row in sessions(m) if row['start']==key),None),90)


def stop(m,row):
    op={'Stop':dict(id='stop-'+row['start'],incarnation=row['incarnation'])}
    assert m.ask({'call':dict(node='local',session=row['id'],agent='',op=op)})=='Stopping'
    wait(lambda:not any(r['id']==row['id'] for r in sessions(m)))


def news():
    with connect(a.home) as sock:
        send(sock,{'companion':True})
        return json.loads(sock.makefile('rb').readline())


def check():
    pair(a,b)
    peer=a.ask({'status':True})['peers'][0][0]
    here=start(a,'here')
    there=start(b,'there')
    old=dict(node=peer,session=there['id'],agent=there['agents'][0]['agent'])
    revision=a.ask({'pick':True})['revision']
    assert a.ask({'set_pick':dict(revision=revision,target=old,name='Cedar on bravo')})=={'revision':revision+1}
    b.proc.kill(); b.proc.wait(10)
    time.sleep(4)
    assert not news().get('ended')
    b.start()
    wait(lambda:sessions(b))
    def listing():
        return a.ask({'call':dict(node=peer,session=there['id'],agent='',op='ListAbout')})
    remote,=wait(lambda:listing().get('Sessions'),55)
    assert remote['commands']==there['commands'] and remote['commands'] & 1
    print('PASS paired listing carries the registered command mask after reconnect')
    print('PASS partner node reconnected with its existing session')
    stop(b,there)
    with (b.home/'sessions'/there['id']/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        time.sleep(4)
        held=listing()
        assert held=={'Rejected':'Busy'},held
        assert not news().get('ended')
    assert listing()=={'Sessions':[]},listing()
    ended=wait(lambda:line if (line:=news()).get('ended') else None,12)
    assert ended['ended']=={'name':'Cedar on bravo'}
    assert ended['next']['target']['session']==here['id']
    assert ended['pick']['target']==old and ended['pick']['revision']==revision+1
    print('PASS silence and held lock are not an end; confirmed end offers a local agent without changing the pick')
    resumed=start(b,'again',there['id'])
    assert resumed['id']==there['id']
    wait(lambda:not news().get('ended'))
    assert news()['pick']['target']==old
    stop(a,here)
    stop(b,resumed)
    wait(lambda:news().get('ended'),12)
    assert not news().get('next')
    print('PASS the same partner can come back, and an empty local roster offers nobody')


serve()
a,b=Machine('alpha'),Machine('bravo')
a.start(); b.start()
try:
    check()
finally:
    for m in (a,b):
        if m.proc.poll() is None:
            m.proc.terminate(); m.proc.wait(5)
