"""Black-box launcher checks in an isolated GitHub runner home."""

import fcntl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import os
from pathlib import Path
import signal
import subprocess as sp
import time

home = Path(os.environ['RIG_HOME'])
lab = home.parent
os.chdir(lab / 'work')
(home / 'settings.toml').write_text('[model]\ndefault = "ollama/qwen3"\n')
failures = []


def check(name, ok, detail=''):
    print('PASS' if ok else 'FAIL', name, detail)
    if not ok:
        failures.append(name)


def until(label, probe, timeout=30):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = probe()
        if value:
            return value
        time.sleep(.1)
    raise TimeoutError(label)


def run(*args, ok=True, timeout=45):
    result = sp.run(args, stdin=sp.DEVNULL, stdout=sp.PIPE, stderr=sp.STDOUT,
                    text=True, timeout=timeout)
    if ok and result.returncode:
        raise RuntimeError((args, result.stdout[-1600:]))
    return result


def node(*args, **kwargs):
    return run('rig', 'node', *args, **kwargs)


def status():
    return node('status', ok=False).stdout.strip()


def tmux(*args):
    return run('tmux', '-S', str(lab / 'tmux'), '-f', '/dev/null', *args).stdout.strip()


def window(command):
    return tmux('new-window', '-dP', '-F', '#{pane_id}', '-c', os.getcwd(), 'exec ' + command)


def text(pane):
    return tmux('capture-pane', '-pt', pane)


def expect(pane, word):
    try:
        until(word, lambda: word in text(pane))
    except TimeoutError:
        print(text(pane)[-1400:])
        raise


def exited(pane):
    return tmux('display-message', '-pt', pane, '#{pane_dead}') == '1'


def holder():
    for proc in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            if proc.read_bytes().split(b'\0')[1:2] == [b'--notify-ready-v2']:
                return int(proc.parent.name)
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            pass


def stop():
    node('stop', '--yes')
    until('absent', lambda: status() == 'none')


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
        finish = 'stop'
        message = {'role': 'assistant', 'content': 'Answered ' + turns[-1]}
        if 'PleaseRun' in turns[-1] and messages[-1]['role'] == 'user':
            command = 'pwd > began; while ! test -f release; do sleep .1; done; echo done >> effects'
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


def enter(pane, words):
    tmux('send-keys', '-t', pane, words, 'Enter')


def detach(pane):
    tmux('send-keys', '-H', '-t', pane, '1c', '1c')
    until('detached', lambda: exited(pane))


def child(pid):
    for path in Path(f'/proc/{pid}/task').glob('*/children'):
        try:
            for number in path.read_text().split():
                return int(number)
        except FileNotFoundError:
            pass


def reload(pane, answer):
    launcher = child(holder())
    old = child(launcher)
    enter(pane, '/reload')
    until('new agent', lambda: not Path(f'/proc/{old}').exists() and child(launcher), 300)
    until('ready on reload', lambda: status() == 'running', 120)
    expect(pane, answer)
    assert Path(f'/proc/{launcher}/exe').samefile(lab / 'bin/rig')
    print('PASS reload restored answer, launcher', launcher, 'agent', old, '->', child(launcher))


model = ThreadingHTTPServer(('127.0.0.1', 0), Model)
os.environ['OLLAMA_API_BASE_URL'] = f'http://127.0.0.1:{model.server_port}'
threading.Thread(target=model.serve_forever, daemon=True).start()
tmux('new-session', '-d', '-s', 'held', '-x', '150', '-y', '50', 'sleep 1800')
tmux('set-option', '-gw', 'remain-on-exit', 'on')
run('rig-hold', 'start', 'node', '--', '/bin/cat')
check('private holder namespace', status() == 'none', status())
run('rig-hold', 'stop', 'node')
run('rig', 'build', timeout=650)
with (home / 'bin/lock').open('r+') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    starts = [sp.Popen(['rig', 'node', 'start'], stdin=sp.DEVNULL) for _ in range(2)]
    pid = until('holder', holder)
    until('loser', lambda: any(p.poll() is not None for p in starts))
    check('starting', status() == 'starting', status())
    check('not ready yet', sum(p.poll() is None for p in starts) == 1)
    os.kill(pid, signal.SIGSTOP)
    try:
        time.sleep(.2)
        check('unresponsive', status() == 'not answering', status())
    finally:
        os.kill(pid, signal.SIGCONT)
check('one winner', sum(p.wait(timeout=90) == 0 for p in starts) == 1)
until('running', lambda: status() == 'running')
first = window('rig node attach')
expect(first, 'qwen3')
late = window('rig node stop')
expect(late, '[y/N]')
stop()
node('start')
tmux('send-keys', '-t', late, 'y', 'Enter')
until('stop returned', lambda: exited(late))
check('late yes cannot stop replacement', status() == 'running', text(late))
if status() == 'none':
    node('start')
check('nonterminal stop refused', node('stop', ok=False, timeout=35).returncode != 0)
assert status() == 'running'
first = window('rig node attach')
expect(first, 'qwen3')
second = window('rig node attach')
expect(second, 'qwen3')
tmux('resize-window', '-t', second, '-x', '120', '-y', '38')
with open(f'/proc/{child(holder())}/fd/0', 'rb', buffering=0) as terminal:
    until('PTY resized', lambda: os.get_terminal_size(terminal.fileno()) == (120, 38))
enter(second, 'PleaseRun')
try:
    until('shell tool', Path('began').exists)
except TimeoutError:
    print(text(second))
    raise
assert Path('began').read_text().strip() == os.getcwd()
expect(first, 'PleaseRun')
detach(first)
detach(second)
Path('release').touch()
until('effect with both windows closed', Path('effects').exists)
third = window('rig node attach')
expect(third, 'Answered PleaseRun')
print('PASS two windows, resize, working directory, shell ran without either window')
saved = list((home / 'sessions').glob('*/saved'))
assert len(saved) == 1, saved
session = saved[0].parent.name
contender = run('rig', '-r', session, '-p', 'Forbidden', ok=False)
assert contender.returncode and 'open in another rig' in contender.stdout, contender.stdout
print('PASS normal Rig refused held session', session)
os.kill(child(child(holder())), signal.SIGKILL)
until('no holder after crash', lambda: status() == 'none')
fourth = window('rig node start -r ' + session)
expect(fourth, 'Answered PleaseRun')
enter(fourth, 'Resumed')
expect(fourth, 'Answered Resumed')
assert Path('effects').read_text() == 'done\n'
print('PASS SIGKILL and explicit resume')
reload(fourth, 'Answered Resumed')
old = (lab / 'bin/rig').stat().st_ino
run('rig', 'update', timeout=650)
assert old != (lab / 'bin/rig').stat().st_ino
reload(fourth, 'Answered Resumed')
enter(fourth, 'AfterUpdate')
expect(fourth, 'Answered AfterUpdate')
print('PASS external update and reload')
stop()
normal = window('rig --terminal -r ' + session)
expect(normal, 'Answered AfterUpdate')
check('held Rig refused normal session', node('start', '-r', session, ok=False).returncode != 0)
tmux('send-keys', '-t', normal, 'C-d')
until('normal exit', lambda: exited(normal))
(home / 'settings.toml').write_text('bad = [')
check('failed start reported', node('start', ok=False).returncode != 0)
print('Failures:', failures)
assert not failures
