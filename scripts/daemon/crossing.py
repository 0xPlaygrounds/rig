"""Start four real Rigs and keep four shell commands alive across router death."""
import json
from pathlib import Path
import subprocess as sp
import sys
from playwright.sync_api import expect, sync_playwright
from lab import Machine, pair, wait
from model import models, requests, serve
from view import Terminal
from stale import stale


def cli(op, node, session='', agent=''):
    call = dict(node=node, session=session, agent=agent, op=op)
    return json.loads(sp.check_output([sys.executable, Path(__file__).with_name('terminal.py')],
        env=a.env, input=json.dumps({'call':call}), text=True, timeout=18))


def open_page():
    path = a.ask({'open':'current'})
    page.goto(Path(path).as_uri(),wait_until='commit')
    ui=page.frame_locator('iframe.shown')
    ui.locator('#machine option').first.wait_for(state='attached')
    return ui


def roster(node):
    answer=cli('Sessions',node)
    return answer.get('Sessions',[]) if isinstance(answer,dict) else []


def name(session):
    """Its name, which is its id if nobody named it, so that it can be found on the page."""
    saved=next(it for m in (a,b) if (it:=m.home/'sessions'/session['id']).exists())/'name'
    if not saved.exists():
        saved.write_text(session['id'])
    return saved.read_text()


def select(session):
    ui=page.frame_locator('iframe.shown')
    ui.locator('#agents button').filter(has_text=name(session)).first.click()
    return ui


def scripts():
    def run(node, *args):
        command = [a.env['CROSS_RIG'], 'node', 'json', *node, *args]
        return json.loads(sp.check_output(command, env=a.env, timeout=60))

    def start(node):
        flags = ['--model','ollama/qwen3-coder'] if node else []
        token = run(node, 'start', 'automation', *flags)['start']
        return wait(lambda: next((s['id'] for s in run(node, 'list') if s['start']==token), None))

    def answer(node, receipt):
        row = run(node, 'wait', receipt['session'], receipt['id'], receipt['agent'])
        assert row['kind']=='agent' and not row.get('cut')
        return row['text']

    here, there = [], ['--node', 'bravo']
    left, right = start(here), start(there)
    literal = '/quit\nλ & $(false)'
    first = run(there, 'send', right, literal)
    text = answer(there, first)
    assert models[-1]=='qwen3-coder',models
    assert text.endswith(literal) and 'rig node json from alpha' in text
    peer=a.ask({'status':True})['peers'][0][0]
    rows=cli({'Read':{'after':None}},peer,right,first['agent'])['Snapshot']['rows']
    report,=[row for row in rows if row.get('sent')==first['id']]
    assert report['kind']=='report' and report['by']=='plugin rig node json from alpha'
    print('PASS paired JSON message names the sending machine, not the receiver')
    print('PASS script sent multiline slash text as program input, not a command')
    relay = run(here, 'send', left, text)
    slow = run(there, 'send', right, 'PleaseRunAutomated')
    work = b.work/'automation'
    wait(lambda:(work/'began').exists())
    assert answer(here, relay).endswith(text)
    print('PASS remote answer fed to local session during independent remote shell')
    (work/'release').touch()
    assert answer(there, slow).endswith('PleaseRunAutomated')
    assert answer(there, first)==text
    assert (work/'effects').read_text().splitlines()==['done']
    print('PASS late receipt lookup after a later tool turn, no replay')
    for node, session in [(here,left),(there,right)]:
        assert run(node, 'stop', session, '--yes')=={'stopping':session}
        wait(lambda:not run(node, 'list'))


def crossing():
    ui=open_page()
    pair(a,b)
    peer=a.ask({'status':True})['peers'][0][0]
    nodes=[('local',a), (peer,b)]
    for node,m in nodes:
        wait(lambda: cli('Sessions',node)=={'Sessions':[]})
        print('PASS paired with no sessions', m.name)
    for node,m in nodes:
        for folder in ('page','terminal','automation'):
            (m.work/folder).mkdir()
        page.keyboard.press('Control+b')
        page.keyboard.press('n')
        ui.locator('#machine').select_option(node)
        ui.locator('#folder').fill('page')
        print('page start',m.name)
        ui.locator('#launch button').click()
        expect(ui.locator('#launch')).to_be_hidden(timeout=450000)
        assert cli({'Start':dict(id='terminal',folder='terminal',resume=None)},node)=='Starting'
    owners=[]
    for node,m in nodes:
        wait(lambda:len(roster(node))==2,450)
        for s in roster(node):
            if s['start']!='terminal': s['start']='page'
            label='PleaseRun-'+m.name+'-'+s['start']
            target=(node,s['id'],s['agents'][0]['agent'])
            owners.append((s,target,label,m.work/s['start']))
            print('owner',label,s['pid'],s['id'])
    assert len({s['pid'] for s,*_ in owners})==4
    for s,target,*_ in owners:
        machine='alpha' if target[0]=='local' else 'bravo'
        expect(select(s).locator('#agents button[aria-current=true] .name')).to_contain_text(machine+' / ')
    print('PASS both sessions on each machine selectable on the same browser page')
    for s,target,label,work in owners:
        if s['start']=='page':
            box=select(s).locator('textarea:visible')
            box.fill(label)
            box.press('Enter')
            continue
        if target[0]==peer:
            (b.home/'sessions'/s['id']/'name').write_text('project bravo')
            outdated={'Attached':dict(incarnation='not-current',op={'Submit':dict(id='stale',text='wrong',queue=False,**{'from':'person'})})}
            assert cli(outdated,*target)=={'Rejected':'Stale'}
            remote_view=Terminal(a,a.work,'node','attach','--node','bravo','project bravo',target[2])
            remote_view.displayed('Connected')
            remote_view.send(label.encode()+b'\r')
            remote_view.displayed('Saved')
            continue
        else:
            answer=cli({'Submit':dict(id='turn',text=label,queue=False,**{'from':'person'})},*target)
        print(label,answer)
        assert 'Accepted' in answer
    wait(lambda:all((w/'began').exists() for *_,w in owners))
    print('PASS four shell calls in progress')
    assert remote_view.close()
    b.proc.kill()
    assert b.proc.wait(5)==-9
    b.start()
    for *_,work in owners:
        (work/'release').touch()
    def recovered():
        local=b.ask({'call':dict(node='local',session='',agent='',op='Sessions')})
        remote=cli('Sessions',peer)
        state=(len(local['Sessions']),remote)
        if state!=recovered.last:
            print('after restart: local count, remote response',*state)
            recovered.last=state
        return len(local['Sessions'])==2 and local==remote
    recovered.last=None
    wait(recovered,75)
    for s,target,label,work in owners:
        assert s['pid'] in [r['pid'] for r in roster(target[0]) if r['id']==s['id']]
        def result():
            if s['start']=='terminal':
                select(s).locator('#log').get_by_text('Answered '+label, exact=False).first.wait_for()
            answer=cli({'Read':{'after':None}},*target)
            rows=answer.get('Snapshot',{}).get('rows',[])
            return rows if any('Answered '+label in r['text'] for r in rows) else None
        rows=wait(result)
        print('rows',label,[(r['kind'],r['text'][:90]) for r in rows])
        assert [r['text'] for r in rows if r['kind']=='user']==[label]
        assert [r['text'] for r in rows if r['kind']=='agent']==['Answered '+label]
        calls=[r for r in rows if 'call' in r]
        assert len(calls)==1 and calls[0]['call']['status']=='done', calls
        assert 'finished' in calls[0]['text'], calls
        assert (work/'began').read_text().splitlines()==[str(work)]
        assert (work/'effects').read_text().splitlines()==['done']
        print('PASS same owner, one shell effect and one answer',label)
        if target[0]=='local' and s['start']=='page':
            view=Terminal(a,a.work,'node','attach',s['id'])
            view.until(b'Answered')
            assert view.close()
            print('PASS terminal attached to browser start')
    b.proc.kill()
    assert b.proc.wait(5)==-9
    b.env['CROSS_PORT']='42103'
    b.start()
    recovered.last=None
    wait(recovered,75)
    for s,target,label,_ in owners:
        if target[0]!=peer:
            continue
        assert s['pid'] in [r['pid'] for r in roster(peer) if r['id']==s['id']]
        rows=cli({'Read':{'after':None}},*target)['Snapshot']['rows']
        assert [r['text'] for r in rows if r['kind']=='agent']==['Answered '+label]
    print('PASS changed UDP port, same pairing and remote owners')
    remote_view=Terminal(a,a.work,'node','attach','--node','bravo','project bravo')
    remote_view.displayed('Answered PleaseRun-bravo-terminal')
    assert remote_view.close()
    print('PASS paired terminal sent by name, detached during shell, returned after restart and UDP change')
    initial=a.ask({'pick':True})
    assert initial['revision']==1 and initial['target']['node']=='local'
    assert initial['automatic']
    remote=next(target for _,target,*_ in owners if target[0]==peer)
    chosen=dict(zip(('node','session','agent'),remote))
    change={'set_pick':dict(revision=initial['revision'],target=chosen)}
    assert a.ask(change)=={'revision':2}
    assert a.ask(change)=={'error':'changed'}
    before=[m.ask({'status':True}) for m in (a,b)]
    for m in (a,b):
        m.proc.kill()
    for m in (a,b):
        assert m.proc.wait(5)==-9
    # Leave stale discovery records in place until each replacement publishes.
    a.env['CROSS_PORT']='42104'
    b.env['CROSS_PORT']='42105'
    a.start(); b.start()
    for m,old in zip((a,b),before):
        now=m.ask({'status':True})
        assert now['id']==old['id'] and now['peers']==old['peers']
    recovered.last=None
    wait(recovered,75)
    wait(lambda:len(roster('local'))==2)
    open_page()
    for s,target,label,work in owners:
        assert s['pid'] in [r['pid'] for r in roster(target[0]) if r['id']==s['id']]
        select(s).locator('#log').get_by_text('Answered '+label,exact=False).first.wait_for()
        rows=cli({'Read':{'after':None}},*target)['Snapshot']['rows']
        assert [r['text'] for r in rows if r['kind']=='agent']==['Answered '+label]
        assert (work/'effects').read_text().splitlines()==['done']
    assert a.ask({'pick':True})==dict(revision=2,target=chosen)
    print('PASS both UDP ports changed, same pairings, owners and answers')
    for s,target,*_ in owners:
        assert cli({'Stop':dict(id='stop',incarnation=s['incarnation'])},*target[:2])=='Stopping'
    for node,_ in nodes:
        wait(lambda:cli('Sessions',node)=={'Sessions':[]})
    assert a.ask({'pick':True})==dict(revision=2,target=chosen)
    print('PASS stopped all four, no fallback from a missing pick')
    scripts()
    from wake import wake
    wake(a,b,lambda:cli('Sessions',peer)=={'Sessions':[]})
    sp.run([a.env['CROSS_RIG'],'node','shutdown'],env=a.env,check=True)
    assert a.proc.wait(15)==0
    # Compare a model-selected launch against a bare one in a second real terminal.
    terminals=[]
    for name in ('plain1','plain2'):
        work=a.work/name
        work.mkdir()
        flags=['--model','ollama/qwen3-coder','--terminal'] if not terminals else []
        terminals.append(Terminal(a,work,*flags))
    def autostarted():
        try:
            return a.ask({'status':True})['pid'] != a.proc.pid
        except (FileNotFoundError, ConnectionRefusedError):
            return False
    wait(autostarted,90)
    open_page()
    wait(lambda:len(roster('local'))==2,90)
    plain=roster('local')
    assert len({s['id'] for s in plain})==2
    for s in plain:
        select(s)
    print('PASS model-selected and bare rig invocations visible on the page', [s['id'] for s in plain])
    first,second=terminals
    first.until(b'qwen3')
    first.send(b'PleaseRunHangup\r')
    work=a.work/'plain1'
    wait(lambda:(work/'began').exists())
    assert models[-1]=='qwen3-coder',models
    assert first.close()
    (work/'release').touch()
    wait(lambda:(work/'effects').exists())
    def result_after_close():
        for row in plain:
            answer=cli({'Read':{'after':None}},'local',row['id'],row['agents'][0]['agent'])
            rows=answer.get('Snapshot',{}).get('rows',[])
            if any(r['text']=='Answered PleaseRunHangup' for r in rows):
                return row
    row=wait(result_after_close)
    assert row['pid']==next(r['pid'] for r in roster('local') if r['id']==row['id'])
    view=Terminal(a,a.work,'node','attach',row['id'])
    view.until(b'Answered')
    view.send(b'Draft')
    view.until(b'Draft')
    other_view=Terminal(a,a.work,'node','attach',row['id'])
    other_view.until(b'Draft')
    view.until(b'Press Enter to take it back')
    view.send(b'\r')
    view.until(b'Draft')
    other_view.until(b'Press Enter to take it back')
    other_view.send(b'\x04')
    assert other_view.close()
    print('PASS displaced terminal stayed open and reclaimed the same draft')
    view.send(b'\x1b[20')
    assert view.close()
    view=Terminal(a,a.work,'node','attach',row['id'])
    view.until(b'Draft')
    view.send(b'Kept\r')
    wait(lambda:any(turns[-1]=='DraftKept' for turns in requests))
    assert (work/'effects').read_text().splitlines()==['done']
    assert (work/'began').read_text().splitlines()==[str(work)]
    print('PASS terminal hangup mid-tool, same owner, exactly once, draft retained across half key')
    view.quit()
    wait(lambda:len(roster('local'))==1)
    assert view.close()
    assert second.close()
    other,=roster('local')
    assert other['id']!=row['id']
    sp.run([a.env['CROSS_RIG'],'node','stop',other['id'],'--yes'],env=a.env,check=True)

    sp.run([a.env['CROSS_RIG'],'node','shutdown'],env=a.env,check=True)
    stale(b.home)


serve()
a,b=Machine('alpha'),Machine('bravo')
a.start(); b.start()
try:
    with sync_playwright() as pw:
        channel='chrome' if Path('/opt/google/chrome/chrome').exists() else None
        browser=pw.chromium.launch(channel=channel, headless=True)
        page=browser.new_page()
        page.on('pageerror',lambda why: print('browser error',why))
        crossing()
        browser.close()
finally:
    for m in (a,b):
        m.proc.terminate()
        m.proc.wait(5)
