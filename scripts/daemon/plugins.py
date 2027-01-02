"""Turn a plugin on at a paired owner, rebuild, and keep the running agent if a build fails."""
import json
import subprocess as sp
from lab import LAB, Machine, pair, wait
from model import serve


def scenario():
    pair(a, b)
    peer = a.ask({'status': True})['peers'][0][0]
    request = dict(node=peer, session='', agent='', op='Sessions')
    wait(lambda: a.ask({'call': request}) == {'Sessions': []})
    for machine in (a, b):
        def run(*args, body=None):
            target = [] if machine is a else ['--node', 'bravo']
            reply = sp.check_output([a.env['CROSS_RIG'], 'node', 'json', *target, *args],
                                    env=a.env, input=json.dumps(body), text=True, timeout=25)
            assert 'SECRET_CANARY' not in reply
            return json.loads(reply)

        token = run('start', str(machine.work))['start']
        row = wait(lambda: next((r for r in run('list') if r['start'] == token), None), 90)
        def call(op, **args):
            return run('call', row['id'], body=dict(op=op, **args))
        plugin = 'rig_basics::fast::FastPlugin'
        def fast(data):
            return next(it for it in data['plugins'] if it['id'] == plugin)
        initial = call('plugins')['ok']
        assert not fast(initial)['on'] and not fast(initial)['wanted']
        edit = dict(id=plugin, on=True)
        path = machine.home/'settings.toml'
        before = path.read_text()
        invalid = [edit, dict(id='missing::Plugin', on=True)]
        assert 'error' in call('turn', revision=initial['revision'], changes=invalid)
        assert path.read_text() == before
        changed = call('turn', revision=initial['revision'], changes=[edit])['ok']
        assert fast(changed)['wanted'] and not fast(changed)['on']
        assert call('build', revision=initial['revision'])['error']['why'] == 'conflict'
        assert call('build', revision=changed['revision'])['ok']['build']
        live = wait(lambda: next((r for r in run('list') if r['id'] == row['id'] and r['pid'] != row['pid']), None), 180)
        assert fast(call('plugins')['ok'])['on']
        assert any(it['name'] == '/fast' for it in call('commands')['ok']['commands'])
        print('PASS', machine.name, 'batch validation, stale build rejection, reload with fast')
        off = call('turn', revision=call('plugins')['ok']['revision'], changes=[dict(id=plugin, on=False)])['ok']
        assert not fast(off)['wanted'] and fast(off)['on']
        path.write_text(path.read_text() + f'\n[[plugins.extra]]\ncrate="bad"\nplugin="bad::Bad"\npath="{LAB}/SECRET_CANARY"\n')
        bad = call('plugins')['ok']
        assert 'SECRET_CANARY' not in json.dumps(bad)
        assert call('build', revision=bad['revision'])['ok']['build']
        wait(lambda: (call('plugins')['ok']['build'] or {}).get('failed'), 60)
        assert 'extra plugin' in call('plugins')['ok']['build']['now']
        assert run('list')[0]['pid'] == live['pid']
        assert any(it['name'] == '/fast' for it in call('commands')['ok']['commands'])
        print('PASS', machine.name, 'failure leaves the running agent and its plugin intact')
        path.write_text(before)
        run('stop', row['id'], '--yes')
        wait(lambda: not run('list'))


serve()
a, b = Machine('alpha'), Machine('bravo')
a.start(); b.start()
try:
    scenario()
finally:
    for owner in (a,b):
        owner.proc.terminate()
        owner.proc.wait(5)
