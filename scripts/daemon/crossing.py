"""Start four real Rigs and keep four shell commands alive across router death."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess as sp
import sys
import threading
from playwright.sync_api import expect, sync_playwright
from lab import Machine, pair, wait
from view import Terminal

requests=[]
class Model(BaseHTTPRequestHandler):
    def do_GET(self):
        self.respond({'models': [{'name': 'qwen3', 'model': 'qwen3'}]})

    def respond(self, body, stream=False):
        data = json.dumps(body)
        if stream:
            data = f'data: {data}\n\ndata: [DONE]\n\n'
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream' if stream else 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data.encode())

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if self.path.startswith('/api/show'):
            return self.respond({'capabilities': ['completion', 'tools'],
                                 'model_info': {'general.context_length': 131072}})
        messages = req['messages']
        def text_of(content):
            if isinstance(content, str):
                return content
            return ' '.join(item.get('text', '') for item in content)
        turns = [text_of(m['content']) for m in messages if m['role'] == 'user']
        print('model turns:', turns)
        requests.append(turns)
        finish = 'stop'
        message = {'role': 'assistant', 'content': 'Answered ' + turns[-1]}
        if 'PleaseRun' in turns[-1] and messages[-1]['role'] == 'user':
            command = 'pwd >> began; while ! test -f release; do sleep .1; done; echo done >> effects; echo finished'
            function = {'name': 'shell', 'arguments': json.dumps({'command': command})}
            call = {'index': 0, 'id': 'one', 'type': 'function', 'function': function}
            message = {'role': 'assistant', 'content': None, 'tool_calls': [call]}
            finish = 'tool_calls'
        stream = req.get('stream', False)
        key = 'delta' if stream else 'message'
        choice = {'index': 0, key: message, 'finish_reason': finish}
        usage = {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15}
        self.respond({'id': 'c', 'object': 'chat.completion.chunk' if stream else 'chat.completion',
                      'created': 0, 'model': 'qwen3', 'choices': [choice], 'usage': usage}, stream)



def cli(op, node, session='', agent=''):
    call = dict(node=node, session=session, agent=agent, op=op)
    return json.loads(sp.check_output([sys.executable, Path(__file__).with_name('terminal.py')],
        env=a.env, input=json.dumps({'call':call}), text=True, timeout=18))


def open_page():
    path = a.ask({'open':'current'})
    page.goto(Path(path).as_uri(),wait_until='commit')
    page.wait_for_selector('#machine option',state='attached')


def roster(node):
    answer=cli('Sessions',node)
    return answer.get('Sessions',[]) if isinstance(answer,dict) else []


def select(session):
    ui=page.frame_locator('iframe.shown')
    ui.locator('#agents button').filter(has_text=session['id']).first.click()
    return ui


def crossing():
    open_page()
    pair(a,b)
    peer=a.ask({'status':True})['peers'][0][0]
    nodes=[('local',a), (peer,b)]
    for node,m in nodes:
        wait(lambda: cli('Sessions',node)=={'Sessions':[]})
        print('PASS paired with no sessions', m.name)
    for node,m in nodes:
        page.click('#start summary')
        page.select_option('#machine',node)
        page.fill('#folder','page')
        print('page start',m.name)
        page.click('#launch button')
        expect(page.locator('#result')).to_have_text('Starting',timeout=15000)
        page.click('#start summary')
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
    for s,*_ in owners:
        select(s)
    print('PASS both sessions on each machine selectable on the same browser page')
    for s,target,label,work in owners:
        if s['start']=='page':
            box=select(s).locator('textarea:visible')
            box.fill(label)
            box.press('Enter')
            continue
        if target[0]==peer:
            (b.home/'sessions'/s['id']/'name').write_text('project bravo')
            stale={'Attached':dict(incarnation='not-current',op={'Submit':dict(id='stale',text='wrong',queue=False,**{'from':'person'})})}
            assert cli(stale,*target)=={'Rejected':'Stale'}
            remote_view=Terminal(a,a.work,'node','attach','--node','bravo','project bravo',target[2])
            remote_view.until(b'Connected')
            remote_view.send(label.encode()+b'\r')
            remote_view.until(b'Saved')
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
    remote_view.until(b'Answered PleaseRun-bravo-terminal')
    assert remote_view.close()
    print('PASS paired terminal sent by name, detached during shell, returned after restart and UDP change')
    initial=a.ask({'pick':True})
    assert initial['revision']==1 and initial['target']['node']=='local'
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
    from wake import wake
    wake(a,b,lambda:cli('Sessions',peer)=={'Sessions':[]})
    sp.run([a.env['CROSS_RIG'],'node','shutdown'],env=a.env,check=True)
    assert a.proc.wait(15)==0
    # Give each plain invocation a real terminal, no front flags or node command.
    terminals=[]
    for name in ('plain1','plain2'):
        work=a.work/name
        work.mkdir()
        terminals.append(Terminal(a,work))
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
    print('PASS two plain rig invocations visible on the page', [s['id'] for s in plain])
    first,second=terminals
    first.until(b'qwen3')
    first.send(b'PleaseRunHangup\r')
    work=a.work/'plain1'
    wait(lambda:(work/'began').exists())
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
    view.send(b'\x1b[20')
    assert view.close()
    view=Terminal(a,a.work,'node','attach',row['id'])
    view.until(b'Draft')
    view.send(b'Kept\r')
    wait(lambda:any(turns[-1]=='DraftKept' for turns in requests))
    assert (work/'effects').read_text().splitlines()==['done']
    assert (work/'began').read_text().splitlines()==[str(work)]
    print('PASS terminal hangup mid-tool, same owner, exactly once, draft retained across half key')
    view.send(b'/quit\r')
    wait(lambda:len(roster('local'))==1)
    assert view.close()
    assert second.close()
    other,=roster('local')
    assert other['id']!=row['id']
    sp.run([a.env['CROSS_RIG'],'node','stop',other['id'],'--yes'],env=a.env,check=True)

    sp.run([a.env['CROSS_RIG'],'node','shutdown'],env=a.env,check=True)


model=ThreadingHTTPServer(('127.0.0.1',11434),Model)
threading.Thread(target=model.serve_forever,daemon=True).start()
a,b=Machine('alpha'),Machine('bravo')
a.start(); b.start()
try:
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome', headless=True)
        page=browser.new_page()
        page.on('pageerror',lambda why: print('browser error',why))
        crossing()
        browser.close()
finally:
    for m in (a,b):
        m.proc.terminate()
        m.proc.wait(5)
