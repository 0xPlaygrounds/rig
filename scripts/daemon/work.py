"""Window calls against a local owner and one reached through the paired link."""
import json
import subprocess as sp
from lab import Machine, pair, wait
import model
import time

COMMAND = model.COMMAND


class Model(model.Model):
    def respond(self, body, stream=False):
        for choice in body.get('choices', []):
            message = choice['delta' if stream else 'message']
            if 'tool_calls' in message and 'background-now' in model.COMMAND:
                watch = {'label': 'deployment', 'check': 'echo building',
                         'until': ['done'], 'while': ['building']}
                message['tool_calls'].append(dict(index=1, id='two', type='function',
                    function=dict(name='watch', arguments=json.dumps({'add': [watch]}))))
        super().respond(body, stream)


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
            (work/'release').unlink()
            model.COMMAND = 'echo background-now; ' + COMMAND
            receipt = run('send', row['id'], 'PleaseRunAgain')
            run('wait', row['id'], receipt['id'], receipt['agent'])
            def background():
                reply = read()
                assert 'background' in reply, reply
                return reply['background']['rows']
            tasks = background()
            assert len(tasks) == 2, tasks
            watch, = [t for t in tasks if t['label'] == 'deployment']
            assert watch['line'] == 'building' and watch['age'] >= 0, tasks
            task, = [t for t in tasks if t != watch]
            assert task['line'] == 'background-now' and task['elapsed'] >= 1, task
            time.sleep(1.1)
            assert next(t for t in background() if t['label'] == task['label'])['age'] > task['age']
            (work/'release').touch()
            wait(lambda: len(background()) == 1)
            print('PASS', machine.name, 'detached command clock, output and age', flush=True)
        except (AssertionError, sp.CalledProcessError, TimeoutError) as error:
            failed.append((machine.name, str(error)))
        finally:
            (work/'release').touch()
            run('stop', row['id'], '--yes')
            wait(lambda: not run('list'))
    assert not failed, failed


model.Model = Model
model.serve()
a, b = Machine('alpha'), Machine('bravo')
for machine in (a, b):
    with (machine.home/'settings.toml').open('a') as settings:
        settings.write('\n[tools]\npatience_secs = 4\n')
a.start()
b.start()
try:
    scenario()
finally:
    for m in (a, b):
        m.proc.terminate()
        m.proc.wait(5)
