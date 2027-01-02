"""Window calls against a local owner and one reached through the paired link."""
import json
import subprocess as sp
from lab import Machine, pair, wait
from model import serve


def scenario():
    pair(a, b)
    peer = a.ask({'status': True})['peers'][0][0]
    request = dict(node=peer, session='', agent='', op='Sessions')
    wait(lambda: a.ask({'call': request}) == {'Sessions': []})
    failed = []
    for machine in (a, b):
        (machine.work/'demo').mkdir()
        args = [] if machine is a else ['--node', 'bravo']

        def run(*words, body=None):
            command = [a.env['CROSS_RIG'], 'node', 'json', *args, *words]
            return json.loads(sp.check_output(command, env=a.env, text=True,
                                              input=json.dumps(body), timeout=20))

        token = run('start', 'demo')['start']
        row = wait(lambda: next((s for s in run('list') if s['start'] == token), None), 450)

        def call(op, **fields):
            return run('call', row['id'], body=dict(op=op, **fields))

        try:
            listing = call('commands')
            assert any(c['name'] == '/help' and c['help'] for c in listing.get('ok', {}).get('commands', [])), listing
            answer = call('run', line='/help')
            assert any('/help' in note for note in answer['ok']['notices']), answer
            assert call('run', line='ordinary words')['error']['why'] == 'invalid'
            assert call('run', line='/missing-command')['error']['why'] == 'invalid'
            print('PASS', machine.name, 'session commands and notices', flush=True)
            (machine.work/'demo/two words.md').write_text('')
            (machine.work/'demo/src').mkdir()
            (machine.work/'demo/src/ink.rs').write_text('')
            found = wait(lambda: (said := call('complete', text='see @ink')['ok'])['items'] and said)
            assert [it['text'] for it in found['items']] == ['@src/ink.rs'] and found['start'] == 4, found
            quoted = call('complete', text='@two')['ok']['items']
            assert [it['text'] for it in quoted] == ['@"two words.md"'], quoted
            tree = call('tree')['ok']['agents']
            assert len(tree) == 1 and tree[0]['of'] is None and tree[0]['background'] is False, tree
            writing = call('writing')['ok']
            assert writing['before'] == [] and isinstance(writing['keys'], dict), writing
            print('PASS', machine.name, 'files, helpers and what the line goes by', flush=True)
        except (AssertionError, sp.CalledProcessError) as error:
            failed.append((machine.name, str(error)))
        finally:
            run('stop', row['id'], '--yes')
            wait(lambda: not run('list'))
    assert not failed, failed


serve()
a, b = Machine('alpha'), Machine('bravo')
a.start()
b.start()
try:
    scenario()
finally:
    for m in (a, b):
        m.proc.terminate()
        m.proc.wait(5)
