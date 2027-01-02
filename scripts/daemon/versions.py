"""Two different launcher builds, actual confirmation prompts, one status check on each side."""
import os
import re
import subprocess as sp
import time
from types import SimpleNamespace
from lab import LAB, wait
from view import Terminal


def machine(name, binary, port):
    home=LAB/name
    home.mkdir(mode=0o700)
    env=dict(os.environ, HOME=str(home), RIG_HOME=str(home/'rig'), CROSS_NAME=name,
             CROSS_RIG=str(LAB/binary), CROSS_PORT=str(port), CROSS_LOOKUP=str(LAB/'lookup'))
    return SimpleNamespace(env=env,home=home)


def command(machine,*args):
    return sp.check_output([machine.env['CROSS_RIG'],*args],env=machine.env,text=True,timeout=15)


def confirm():
    invitation=Terminal(a,a.home,'node','invite')
    other=Terminal(b,b.home,'node','pair')
    try:
        invitation.until(b'with rig node pair:')
        other.until(b'not shown as you type')
        code=re.search(rb'pair:\r?\n([^\r\n]{64})',invitation.data)
        if not code:
            invitation.until(b'\r\n')
            code=re.search(rb'pair:\r?\n([^\r\n]{64})',invitation.data)
        assert code
        assert b'run any command' not in invitation.data+other.data
        time.sleep(.5)
        other.send(code.group(1)+b'\r')
        invitation.until(b'Same name and words?')
        label=re.search(rb'bravo: [a-z]+ [a-z]+',invitation.data)
        assert label
        other.until(label.group())
        invitation.send(b'y\r')
        for client in (invitation,other):
            assert os.waitpid(client.pid,0)[1]==0
            os.close(client.fd)
    except RuntimeError:
        raise RuntimeError('pairing failed; PTY buffers omitted') from None


(LAB/'lookup').mkdir()
a=machine('alpha','checkout',42401)
b=machine('bravo','release',42402)
assert command(a,"--version")!=command(b,"--version"),"expected distinct builds"
confirm()
for local,remote in [(a,b),(b,a)]:
    version=command(remote,'--version').strip().removeprefix('rig ')
    notice=f"{remote.env['CROSS_NAME']} runs Rig {version}, this node runs "
    def ready():
        status=command(local,'node','status')
        if status!=ready.last:
            print('expected',notice,'saw',status.strip())
            ready.last=status
        return notice in status
    ready.last=None
    wait(ready,30)
    status=command(local,'node','status')
    assert notice in status and ': connected,' in status
    print('PASS',status.strip())
for machine in (a,b):
    command(machine,'node','shutdown')
