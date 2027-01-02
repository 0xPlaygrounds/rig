"""Close the terminal's entire systemd user service, not only the controlling PTY."""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time
from types import SimpleNamespace
from lab import LAB, Machine, wait
from view import Terminal


def group(pid):
    return Path(f'/proc/{pid}/cgroup').read_text().strip()


if len(sys.argv)>1:
    path=Path(sys.argv[1])
    env=json.loads(path.read_text())
    terminal=Terminal(SimpleNamespace(env=env),env['CROSS_WORK'])
    terminal.until(b'qwen3')
    path.with_suffix('.ready').write_text(group(terminal.pid))
    time.sleep(240)
    sys.exit(1)


def check(name, binary, fixed):
    machine=Machine(name)
    machine.env['CROSS_RIG']=str(LAB/binary)
    unit=f'rig-terminal-{name}.service'
    path=LAB/f'{name}.json'
    path.write_text(json.dumps(machine.env))
    sp.run(['systemd-run','--user','--collect','--unit',unit,'-p','KillMode=control-group',
            '-p','TimeoutStopSec=5','--setenv=GITHUB_ACTIONS=true',f'--setenv=LAB={LAB}',
            sys.executable,str(Path(__file__).resolve()),str(path)],check=True)
    def sessions():
        return machine.ask({'call':dict(node='local',session='',agent='',op='Sessions')})['Sessions']
    try:
        ready=path.with_suffix('.ready')
        wait(lambda:ready.exists() and ready.read_text(),150)
        caller=ready.read_text()
        assert unit in caller,caller
        daemon=machine.ask({'status':True})['pid']
        owner,=wait(sessions)
        pids=[daemon,owner['pid']]
        groups=[group(pid) for pid in pids]
        print(name,caller,groups,flush=True)
    finally:
        sp.run(['systemctl','--user','stop',unit],check=True)
    if not fixed:
        assert groups==[caller,caller]
        assert all(not Path(f'/proc/{pid}').exists() for pid in pids)
        print('BEFORE terminal service stop killed both daemon and owner')
        return
    assert len({caller,*groups})==3 and all(g.endswith('.scope') for g in groups)
    assert machine.ask({'status':True})['pid']==daemon
    assert [s['pid'] for s in sessions()]==[owner['pid']]
    view=Terminal(machine,machine.work,'node','attach',owner['id'])
    view.until(b'qwen3')
    view.send(b'/quit\r')
    wait(lambda:not sessions())
    assert view.close()
    machine.ask({'shutdown':True})
    print('PASS daemon and owner in separate scopes survived terminal service stop and reattached')


check('alpha','before',False)
check('bravo','rig',True)
