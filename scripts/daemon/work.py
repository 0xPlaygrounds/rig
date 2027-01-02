"""Window calls against a local owner and one reached through the paired link."""
import json
import subprocess as sp
from lab import Machine, pair, wait
import model

COMMAND = model.COMMAND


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

        work = machine.work/'demo'
        try:
            model.COMMAND = "seq 40000; echo running-now; " + COMMAND + "; exit 7"
            receipt = run('send', row['id'], 'PleaseRun')
            wait(lambda: (work/'began').exists())
            def read():
                reply = call('work')
                assert 'ok' in reply, reply
                assert len(json.dumps(reply)) < 30000
                return reply['ok']
            live = wait(lambda: next((c for c in read()['calls'] if 'running-now' in c['output']), None), 8)
            assert live['elapsed'] >= 0 and live['progress'] and 'cut' in live['output'], live
            (work/'release').touch()
            run('wait', row['id'], receipt['id'], receipt['agent'])
            done = read()
            assert not done['calls'] and any(c['exit']=={'exited':7} for c in done['finished']), done
            print('PASS', machine.name, 'bounded live output and exit', flush=True)
        except (AssertionError, sp.CalledProcessError, TimeoutError) as error:
            failed.append((machine.name, str(error)))
        finally:
            (work/'release').touch()
            run('stop', row['id'], '--yes')
            wait(lambda: not run('list'))
    assert not failed, failed


model.serve()
a, b = Machine('alpha'), Machine('bravo')
a.start()
b.start()
try:
    scenario()
finally:
    for m in (a, b):
        m.proc.terminate()
        m.proc.wait(5)
