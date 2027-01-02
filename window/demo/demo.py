#!/usr/bin/env python3
"""The real node and its page, with sessions that are made up. Opens the page in a window.

  demo.py WINDOW [ARG...]     WINDOW is a program that gets the address of the page last
  demo.py --hold              only says the address, and ends with Enter

Nothing here has a model or runs a command. Its home is the folder `home` beside it."""
import json
import os
from pathlib import Path
import re
import socket
import subprocess as sp
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
HOME = HERE/'home'
ENV = {**os.environ, 'RIG_HOME': str(HOME)}
WORDS = ('The owner of a conversation answers what was asked and keeps the place of every word so that nothing is '
         'lost when a window closes or a link breaks in the middle of a sentence').split()
CODE = "```js\nform.addEventListener('submit', async event => {\n  event.preventDefault()\n  const problem = await check(form.email.value)\n  if (problem) return show(problem)\n  form.submit()\n})\n```"


def connect():
    it = socket.socket(socket.AF_UNIX)
    it.connect(str(HOME/'node/control.sock'))
    return it


def ask(value):
    with connect() as it:
        it.sendall(json.dumps(value).encode() + b'\n')
        return json.loads(it.makefile('rb').readline())


class Agent:
    def __init__(self, id, title, rows, state):
        self.id, self.title, self.rows, self.state = id, title, rows, state
        self.at, self.changes, self.turn, self.count = 1, [], None, 0
        self.lock = threading.Lock()

    def changed(self, index):
        self.at += 1
        self.changes.append((self.at, index))

    def read(self, after):
        through = {'run': self.id, 'at': self.at}
        if after and after['run'] == self.id:
            since = [index for at, index in self.changes if at > after['at']]
            at = min(since, default=len(self.rows))
            return {'Delta': {'through': through, 'turn': self.turn, 'at': at, 'rows': self.rows[at:]}}
        first = max(0, len(self.rows) - 80)
        return {'Snapshot': {'through': through, 'turn': self.turn, 'first': first, 'rows': self.rows[first:]}}

    def says(self, kind, text, **more):
        self.count += 1
        self.rows.append({'id': f'n{self.count}', 'kind': kind, 'text': text, **more})
        self.changed(len(self.rows) - 1)

    def answers(self, asked):
        """Streams an answer: a step, and then words at the pace of a fast model."""
        words = 900 if 'long' in asked else 90
        with self.lock:
            self.state, self.turn = 'working', (self.turn or 0) + 1
            call = {'tool': 'shell', 'arguments': '{"command":"./tests.sh"}', 'status': 'running'}
            self.says('tool', '', call=call)
            step = len(self.rows) - 1
        time.sleep(1.2)
        with self.lock:
            self.rows[step] = {**self.rows[step], 'text': 'login: 11 passed\n[exit code 0]', 'call': {**call, 'status': 'done'}}
            self.changed(step)
            self.says('agent', '')
            live = len(self.rows) - 1
        text, mine = '', self.turn
        for i in range(words):
            text += WORDS[i % len(WORDS)] + ('.\n\n' if i % 60 == 59 else ' ')
            with self.lock:
                if self.turn != mine:
                    break
                self.rows[live] = {**self.rows[live], 'text': text}
                self.changed(live)
            time.sleep(1/60)
        with self.lock:
            self.rows[live] = {**self.rows[live], 'text': text + '\n\n' + CODE}
            self.changed(live)
            self.state, self.turn = 'done', None


class Session(threading.Thread):
    def __init__(self, id, name, folder, first, agents):
        super().__init__(daemon=True)
        self.id, self.folder, self.agents, self.model = id, folder, agents, 'demo'
        kept = HOME/'sessions'/id
        (kept/'files').mkdir(parents=True, exist_ok=True)
        (kept/'files/meta.json').write_text(json.dumps({'title': first, 'model': 'demo/model', 'updated': 1}))
        if name:
            (kept/'name').write_text(name)

    def list(self):
        return [{'agent': it.id, 'title': it.title, 'state': it.state, **({'tool': 'shell'} if it.state == 'working' else {})} for it in self.agents]

    def reply(self, request):
        op = request['op']
        if op == 'List':
            return {'Agents': {'session': self.id, 'agents': self.list()}}
        kind, args = next(iter(op.items()))
        if kind == 'NewAgent':
            new = Agent(f'fresh-{args["id"]}', 'new agent', [], 'idle')
            self.agents.append(new)
            return {'Agent': {'agent': new.id, 'title': new.title, 'state': 'idle'}}
        agent = next((it for it in self.agents if it.id == request['target']['agent']), None)
        if kind == 'Stop':
            return 'Stopping'
        if agent is None:
            return {'Rejected': 'Missing'}
        with agent.lock:
            if kind == 'Read':
                return agent.read(args['after'])
            if kind == 'Older':
                first = max(0, args['before'] - 80)
                return {'Older': {'first': first, 'rows': agent.rows[first:args['before']]}}
            if kind == 'Submit':
                if not any(row.get('sent') == args['id'] for row in agent.rows):
                    agent.says('user', args['text'], sent=args['id'])
                    threading.Thread(target=agent.answers, args=(args['text'],), daemon=True).start()
                return {'Accepted': {'through': {'run': agent.id, 'at': agent.at}}}
            if kind == 'Cancel':
                agent.turn, agent.state = None, 'stopped'
                return {'Accepted': {'through': {'run': agent.id, 'at': agent.at}}}
        return {'Rejected': 'Invalid'}

    def run(self):
        with connect() as it:
            wire = it.makefile('rb')
            row = {'id': self.id, 'start': self.id, 'incarnation': f'demo-{self.id}', 'pid': os.getpid(), 'agents': self.list(), 'folder': self.folder}
            it.sendall(json.dumps({'owner': row, 'protocol': 1}).encode() + b'\n')
            for line in wire:
                _, request = json.loads(line)
                reply = self.reply(request)
                it.sendall(json.dumps(reply).encode() + b'\n')
                if reply == 'Stopping':
                    return


def row(id, kind, text, **more):
    return {'id': id, 'kind': kind, 'text': text, **more}


def tool(id, command, output, status='done'):
    return row(id, 'tool', output, call={'tool': 'shell', 'arguments': json.dumps({'command': command}), 'status': status})


def long(steps):
    rows = []
    for i in range(steps):
        if i % 25 == 0:
            rows.append(row(f'u{i}', 'user', f'Question {i//25 + 1}: go on with the next part'))
        rows.append(tool(f't{i}', f'sed -n {i},{i+20}p src/part{i}.js', 'const cursor = session.read(after)\n' * 6))
        rows.append(row(f'a{i}', 'agent', f'Part {i} is done.\n\n- it reads the **place** of each row\n- and keeps it in `cursor`\n\n{CODE}\n\n' + ' '.join(WORDS)))
    return rows


def sessions():
    website = [row('1', 'user', 'Fix the login page'), tool('2', './tests.sh', 'login: 10 passed, 1 failed\n[exit code 1]', 'failed'),
               tool('3', "sed -i 's/submit()/check()/' login.js", '[exit code 0]'), tool('4', './tests.sh', 'login: 11 passed\n[exit code 0]'),
               row('5', 'agent', f'The button did nothing because the form was sent before the check had run:\n\n{CODE}\n\n- A wrong address now says so.\n- Enter works as well as the button.')]
    books = [row('1', 'user', 'Which books are out of stock?'),
             row('2', 'agent', 'Three of the 48 titles:\n\n1. *The Lighthouse Cookbook*\n2. *Birds of the North Coast*\n3. *A Short History of Bridges*\n\nShall I order them?')]
    basket = [row('1', 'user', 'Run all the tests, then tidy up the basket'), tool('2', './check.sh', '', 'running')]
    asks = [row('1', 'user', 'Delete the old photos'), tool('2', 'rm old/*.jpg', '', 'waiting')]
    return [
        Session('1798800001-1', None, '/work/website', 'Fix the login page', [Agent('a1', 'agent', website, 'done')]),
        Session('1798800002-1', 'stock list', '/work/bookshop', 'Which books are out of stock?', [Agent('a2', 'agent', books, 'done')]),
        Session('1798800003-1', 'basket', '/work/bookshop', 'Run all the tests', [Agent('a3', 'agent', basket, 'working')]),
        Session('1798800004-1', 'photos', '/work/photos', 'Delete the old photos', [Agent('a4', 'agent', asks, 'asking')]),
        Session('1798800005-1', 'long conversation', '/work/engine', 'Go on', [Agent('a5', 'agent', long(500), 'done')]),
        Session('1798800006-1', None, '/work/garden', '', [Agent('a6', 'agent', [], 'idle')]),
    ]


def main():
    HOME.mkdir(exist_ok=True)
    (HOME/'settings.toml').write_text('[model]\ndefault = "demo/model"\n')
    log = open(HERE/'node.log', 'w')
    node = sp.Popen([HERE/'rig', 'node', 'serve'], cwd=HERE, env=ENV, stdin=sp.DEVNULL, stdout=log, stderr=log)
    try:
        for _ in range(100):
            try:
                ask({'status': True})
                break
            except OSError:
                if node.poll() is not None:
                    sys.exit(f'The node ended: {(HERE/"node.log").read_text()[-600:]}')
                time.sleep(.1)
        for one in sessions():
            one.start()
            time.sleep(.05)
        page = Path(ask({'open': 'current'})).read_text()
        address = re.search(r'url=([^"]+)"', page)[1]
        if sys.argv[1:] == ['--hold']:
            print(address, flush=True)
            sys.stdin.readline()
            return 0
        # One that is Rig's own asks the node itself.
        own = 'rig-window' in sys.argv[1] or 'measure' in sys.argv[1]
        return sp.call(sys.argv[1:] if own else [*sys.argv[1:], address], env=ENV)
    finally:
        try:
            ask({'shutdown': True})
            node.wait(10)
        except (OSError, sp.TimeoutExpired):
            node.kill()


sys.exit(main())
