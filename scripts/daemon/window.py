"""Observe the compositor and the node independently across a real close."""
import json
import os
from pathlib import Path
import subprocess as sp
from lab import LAB, wait
from terminal import ask

home = Path(os.environ['RIG_HOME'])


def rig(*args):
    sp.run([LAB/'rig', *args], check=True, stdin=sp.DEVNULL, cwd=LAB)


def sessions():
    return ask(home, {'call':dict(node='local',session='',agent='',op='Sessions')})['Sessions']


def visible(pid):
    def contains(node):
        return node.get('pid') == pid or any(contains(child) for child in node['nodes']+node['floating_nodes'])
    return contains(json.loads(sp.check_output(['swaymsg','-t','get_tree','-r'])))


rig('--window')
row, = wait(sessions)
wait(lambda: visible(row['pid']))
for _ in range(2):
    sp.run(['swaymsg', f"[pid={row['pid']}] kill"], check=True)
    wait(lambda: not visible(row['pid']))
    assert sessions() == [row]
    rig('node','attach',row['id'])
    wait(lambda: visible(row['pid']))
    assert sessions() == [row]
    print('PASS closed and returned to the same native window owner',row['pid'])
rig('node','stop',row['id'],'--yes')
wait(lambda: not visible(row['pid']) and not sessions())
rig('node','shutdown')
