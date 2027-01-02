"""Settings over the same paired link and the same JSON command as a custom client."""
import json
import subprocess as sp
from lab import Machine, pair, wait
from model import serve


def run(*args, body=None):
    command=[a.env['CROSS_RIG'],'node','json','--node','bravo',*args]
    out=sp.check_output(command,env=a.env,input=json.dumps(body),text=True,timeout=20)
    assert 'SECRET_CANARY' not in out
    return json.loads(out)


def fields(form):
    return {tuple(f['path']):f for s in form['sections'] for f in s['fields']}


def scenario():
    pair(a,b)
    peer=a.ask({'status':True})['peers'][0][0]
    request=dict(node=peer,session='',agent='',op='Sessions')
    wait(lambda:a.ask({'call':request})=={'Sessions':[]})
    (b.work/'demo').mkdir()
    path=b.home/'settings.toml'
    before=path.read_text()+"\n# keep\n[unknown]\nkey='SECRET_CANARY'\n[retry]\nmax_retries=7 # seven\n"
    path.write_text(before)
    token=run('start','demo')['start']
    session=wait(lambda:next((s for s in run('list') if s['start']==token),None),450)
    def call(op,**extra):
        return run('call',session['id'],body=dict(op=op,**extra))
    form=call('settings')['ok']
    assert form["changes"] is True
    data=fields(form)
    assert data['retry','max_retries']['default']==4
    assert data['retry','max_retries']['value']==7
    assert data['tools','patience_secs']['default']==15
    assert data['multiplexer','prefix']['default']=='ctrl+b'
    assert call('settings',revision=form['revision'])=={'ok':{'revision':form['revision']}}
    assert call('settings',not_a_field='SECRET_CANARY')['error']['why']=='invalid'
    path.write_text(before.replace('max_retries=7','max_retries=6'))
    changed=call('settings',revision=form['revision'])['ok']
    assert fields(changed)['retry','max_retries']['value']==6
    assert form['revision']!=changed['revision']
    print('PASS paired settings:',len(form['sections']),'tables,',len(data),'fields; revision and redaction')
    key=['retry','max_retries']
    update=lambda revision,value:call('set',path=key,revision=revision,value=value)
    assert update(form['revision'],5)['error']['why']=='conflict'
    assert update(changed['revision'],-1)['error']['why']=='invalid'
    assert call('set',path=['page','tool_approvals'],value=True,revision=changed['revision'])['error']['why']=='invalid'
    assert path.read_text()==before.replace('max_retries=7','max_retries=6')
    edited=update(changed['revision'],3)['ok']
    assert path.read_text()==before.replace('max_retries=7','max_retries=3')
    assert edited['undo'] and edited['history'][-1]['path']==key
    restored=call('undo',revision=edited['revision'])['ok']
    assert fields(restored)[tuple(key)]['value']==6
    assert path.read_text()==before.replace('max_retries=7','max_retries=6')
    reset=call('reset',revision=restored['revision'],path=key)['ok']
    assert 'value' not in fields(reset)[tuple(key)] and fields(reset)[tuple(key)]['default']==4
    path.write_text(before)
    assert call('undo',revision=reset['revision'])['error']['why']=='conflict'
    assert path.read_text()==before
    print('PASS validated edit, comments, stale edit, undo, reset and external conflict')
    run('stop',session['id'],'--yes')
    wait(lambda:not run('list'))


serve()
a,b=Machine('alpha'),Machine('bravo')
a.start(); b.start()
try:
    scenario()
finally:
    for m in (a,b):
        m.proc.terminate()
        m.proc.wait(5)
