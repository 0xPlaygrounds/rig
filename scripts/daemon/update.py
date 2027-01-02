"""Replace the installed launcher while one session works and another reloads."""
from http.server import ThreadingHTTPServer
import os
import shutil
from pathlib import Path
import subprocess as sp
import threading
from types import SimpleNamespace
from lab import LAB, wait
from model import Model, models, offers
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
# Generate the fixture with the old executable, then open only a copy.
legacy=Terminal(machine,work)
legacy.until(b'qwen3')
old_row,=wait(sessions).values()
legacy_id=old_row['id']
def former(row):
    return dict(row,agents=[next(a for a in row['agents'] if a['agent']=='orchestrator')])
submit(former(old_row),'SyntheticHistory')
wait(lambda:answers(former(old_row))==['Answered SyntheticHistory'])
sets=set('list_agents new_agent close_agent rename_agent send_prompt stop_turn read_conversation agent_status answer_question run_command list_commands look type_text press_keys switch_agent'.split())
assert sets <= offers['SyntheticHistory'] and models[-1]=='qwen3-coder',models
command('node','stop',legacy_id,'--yes')
wait(lambda:not sessions())
assert legacy.close()
fixture=home/'sessions'/legacy_id
fixture.rename(LAB/'original')
shutil.copytree(LAB/'original',fixture)
first=Terminal(machine,work)
first.until(b'qwen3')
busy,=wait(sessions).values()
second=Terminal(machine,work)
second.until(b'qwen3')
wait(lambda:len(sessions())==2)
other,=[former(r) for r in sessions().values() if r['id']!=busy['id']]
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
new=former(sessions()[other['id']])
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
copy=Terminal(machine,work,'-r',legacy_id)
copy.until(b'qwen3')
restored=former(wait(lambda:sessions().get(legacy_id)))
assert answers(restored)==['Answered SyntheticHistory']
submit(restored,'AfterMigration')
wait(lambda:answers(restored)==['Answered SyntheticHistory','Answered AfterMigration'])
assert sets <= offers['AfterMigration'] and models[-1]=='qwen3-coder',models
print('PASS copy of old session kept orchestrator history and all three tool sets')
copy.send(b'/controls screen off\r')
copy.until(b'this screen: off')
copy.send(b'/reload\r')
wait(lambda:sessions().get(legacy_id,{}).get('pid',restored['pid'])!=restored['pid'],180)
again=former(sessions()[legacy_id])
submit(again,'AfterRevocation')
wait(lambda:answers(again)==['Answered SyntheticHistory','Answered AfterMigration','Answered AfterRevocation'])
assert sets & offers['AfterRevocation']==sets-{'look','type_text','press_keys','switch_agent'}
print('PASS explicit screen revocation survived reload of converted session')
command('node','stop',legacy_id,'--yes')
wait(lambda:not sessions())
assert copy.close()
fresh=Terminal(machine,work)
fresh.until(b'qwen3')
ordinary,=wait(sessions).values()
agent,=ordinary['agents']
assert agent['agent']!='orchestrator'
submit(ordinary,'FirstOrdinary')
wait(lambda:answers(ordinary)==['Answered FirstOrdinary'])
assert models[-1]=='qwen3' and not sets.intersection(offers['FirstOrdinary']),models
assert '[orchestrator]' in (home/'settings.toml').read_text()
print('PASS legacy model saved with its agent, not applied to a new session; settings intact')
command('node','stop',ordinary['id'],'--yes')
wait(lambda:not sessions())
assert fresh.close()
command('node','shutdown')
