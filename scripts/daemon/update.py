"""Replace the installed launcher while one session works and another reloads."""
from http.server import ThreadingHTTPServer
import os
from pathlib import Path
import subprocess as sp
import threading
from types import SimpleNamespace
from lab import LAB, wait
from model import Model
from terminal import ask
from view import Terminal

home = Path(os.environ['RIG_HOME'])
source = Path(os.environ['RIG_SOURCE'])
rig = LAB/'bin/rig'
work = LAB/'work'
env = dict(os.environ, CROSS_RIG=str(rig), TERM='xterm-256color',
           OLLAMA_API_BASE_URL='http://127.0.0.1:11434')
machine = SimpleNamespace(env=env)
model = ThreadingHTTPServer(('127.0.0.1',11434),Model)
threading.Thread(target=model.serve_forever,daemon=True).start()


def command(*args):
    return sp.check_output([rig,*args], env=env, cwd=work, text=True)


def call(op, row=None):
    return ask(home, {'call':dict(node='local',session=row['id'] if row else '',
               agent=row['agents'][0]['agent'] if row else '',op=op)})


def sessions():
    return {s['id']:s for s in call('Sessions')['Sessions']}


def submit(row, label):
    op={'Submit':dict(id=label,text=label,queue=False,**{'from':'person'})}
    assert 'Accepted' in call(op,row)


def answers(row):
    rows=call({'Read':{'after':None}},row).get('Snapshot',{}).get('rows',[])
    return [r['text'] for r in rows if r['kind']=='agent']


def launcher(pid):
    return int(Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[1])


assert 'd948c41a8' in command('--version')
first=Terminal(machine,work)
first.until(b'qwen3')
busy,=wait(sessions).values()
second=Terminal(machine,work)
second.until(b'qwen3')
wait(lambda:len(sessions())==2)
other,=[r for r in sessions().values() if r['id']!=busy['id']]
submit(other,'BeforeUpgrade')
wait(lambda:answers(other)==['Answered BeforeUpgrade'])
submit(busy,'PleaseRunUpgrade')
wait(lambda:(work/'began').exists())
daemon=ask(home,{'status':True})['pid']
old=rig.stat().st_ino
leader=launcher(other['pid'])
assert Path(f'/proc/{leader}/exe').stat().st_ino==old
# Only the disposable CI checkout used by the installed launcher moves.
sp.run(['git','-C',source,'fetch','--depth=1',os.getcwd(),'HEAD'],check=True)
sp.run(['git','-C',source,'switch','--detach','FETCH_HEAD'],check=True)
command('update')
assert rig.stat().st_ino!=old and os.environ['GITHUB_SHA'][:9] in command('--version')
assert {r['pid'] for r in sessions().values()}=={busy['pid'],other['pid']}
print('PASS real rig update replaced installed launcher, both owners still running')
second.send(b'/reload\r')
wait(lambda:sessions().get(other['id'],{}).get('pid',other['pid'])!=other['pid'],180)
new=sessions()[other['id']]
assert new['incarnation']==other['incarnation']
assert launcher(new['pid'])==leader and Path(f'/proc/{leader}/exe').stat().st_ino==rig.stat().st_ino
assert sessions()[busy['id']]['pid']==busy['pid']
assert ask(home,{'status':True})['pid']==daemon
assert answers(new)==['Answered BeforeUpgrade']
second.data=b''
second.send(b'AfterUpgrade\r')
wait(lambda:answers(new)==['Answered BeforeUpgrade','Answered AfterUpgrade'])
print('PASS /reload moved one owner to new executable, same session, attached input and history')
(work/'release').touch()
wait(lambda:answers(busy)==['Answered PleaseRunUpgrade'])
assert (work/'began').read_text().splitlines()==[str(work)]
assert (work/'effects').read_text().splitlines()==['done']
print('PASS sibling tool completed exactly once across upgrade and reload')
for row in (busy,new):
    command('node','stop',row['id'],'--yes')
wait(lambda:not sessions())
assert first.close() and second.close()
command('node','shutdown')
