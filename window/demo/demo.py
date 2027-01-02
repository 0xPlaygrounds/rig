#!/usr/bin/env python3
"""The real node and its page, with sessions that are made up. Opens the page in a window.

  demo.py WINDOW [ARG...]     WINDOW is a program that gets the address of the page last
  demo.py --hold              only says the address, and ends with Enter

Nothing here has a model or runs a command. Its home is the folder `home` beside it."""
import contextlib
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
    def __init__(self, id, title, rows, state, model='anthropic/claude-opus-5-6', effort='high', context=12, doing='writing', since=0):
        self.id, self.title, self.rows, self.state = id, title, rows, state
        self.model, self.effort, self.context, self.doing, self.since = model, effort, context, doing, int(time.time()*1000) - since*1000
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
            self.doing, self.since = 'running tools', int(time.time()*1000)
            call = {'tool': 'shell', 'arguments': '{"command":"./tests.sh"}', 'status': 'running'}
            self.says('tool', '', call=call)
            step = len(self.rows) - 1
        time.sleep(1.2)
        with self.lock:
            self.rows[step] = {**self.rows[step], 'text': 'login: 11 passed\n[exit code 0]', 'call': {**call, 'status': 'done'}}
            self.changed(step)
            self.says('agent', '')
            self.doing, self.since = 'writing', int(time.time()*1000)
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
        self.id, self.folder, self.agents, self.model, self.answered = id, folder, agents, 'demo', None
        kept = HOME/'sessions'/id
        (kept/'files').mkdir(parents=True, exist_ok=True)
        (kept/'files/meta.json').write_text(json.dumps({'title': first, 'model': 'demo/model', 'updated': 1}))
        if name:
            (kept/'name').write_text(name)

    def list(self, about=False):
        return [{'agent': it.id, 'title': it.title, 'state': it.state, **({'tool': 'shell'} if it.state == 'working' else {}),
                 **({'about': {'model': it.model, 'effort': it.effort, 'doing': it.doing, 'since': it.since, 'context': it.context}} if about else {})} for it in self.agents]

    def reply(self, request):
        op = request['op']
        if op in ('List', 'ListAbout'):
            return {'Agents': {'session': self.id, 'agents': self.list(op == 'ListAbout')}}
        kind, args = next(iter(op.items()))
        if kind == 'Command':
            # Of all commands it knows those of questions alone.
            asks = request['target']['agent'] == 'a5' and not self.answered
            if 'answer' in json.dumps(args['command']).lower().split('question')[0]:
                self.answered = args['command']
                return {'Command': {'ok': {}}}
            return {'Command': {'ok': {'question': {'id': 'q1', 'title': 'Which photos?', 'text': 'Name the year of those that can go.', 'choices': [], 'multiple': False,
                                             'free': True, 'multiline': False, 'initial': None, 'allowed': True} if asks else None}}}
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
            it.sendall(json.dumps({'owner': row, 'about': True, 'commands': 8, 'protocol': 1}).encode() + b'\n')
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
    engine = [row('1', 'user', 'Why does the reader lose its place after a reload?'),
              row('2', 'agent', 'I will look at how the place is kept first.'),
              tool('3', "rg -n 'place' src/reader.js", "src/reader.js:41:  place = row.id + ' ' + offset\nsrc/reader.js:88:  if (!node) place = ''\n[exit code 0]"),
              row('4', 'tool', "  const node = rowIn(view, place)\n  if (!node) place = ''\n  go(place)", call={'tool': 'read', 'arguments': '{"path":"src/reader.js","offset":80,"limit":20}', 'status': 'done'}),
              row('5', 'agent', f"Found it. After a reload only the newest rows are here, so the row that holds the place is missing and the place is dropped:\n\n```js\nif (!node) place = ''\n```\n\nIt should ask for **older rows** first. I change that and run the tests:"),
              row('6', 'tool', 'src/reader.js: 1 change', call={'tool': 'edit', 'arguments': json.dumps({'path': 'src/reader.js', 'edits': [{'old_text': "if (!node) place = ''", 'new_text': 'if (!node && first > 0) return more()'}]}), 'status': 'done'}),
              tool('7', 'cargo nextest run -p reader --no-fail-fast', '    Starting 212 tests across 3 binaries\n        PASS [   0.011s] reader place::it_is_kept_in_a_long_chat\n        PASS [   0.013s] reader place::it_is_kept_after_a_reload', 'running')]
    eight = [
        ('1798800001-1', None, '/work/website', 'Fix the login page', Agent('a1', 'agent', website, 'done', context=18)),
        ('1798800002-1', 'reader', '/work/engine', 'Why does the reader lose its place', Agent('a2', 'agent', engine, 'working', context=34, doing='running tools', since=47)),
        ('1798800003-1', 'stock list', '/work/bookshop', 'Which books are out of stock?', Agent('a3', 'agent', books, 'done', model='openai/gpt-5.4', effort='medium')),
        ('1798800004-1', 'basket', '/work/bookshop', 'Run all the tests', Agent('a4', 'agent', basket, 'working', doing='running tools', since=312)),
        ('1798800005-1', 'photos', '/work/photos', 'Delete the old photos', Agent('a5', 'agent', asks, 'asking')),
        ('1798800006-1', 'long conversation', '/work/engine', 'Go on', Agent('a6', 'agent', long(500), 'done', context=71)),
        ('1798800007-1', None, '/work/garden', 'Plan the vegetable beds for spring', Agent('a7', 'agent', books, 'failed')),
        ('1798800008-1', None, '/work/garden', '', Agent('a8', 'agent', [], 'idle', context=0)),
    ]
    return [Session(id, name, folder, first, [agent]) for id, name, folder, first, agent in eight]


@contextlib.contextmanager
def up():
    """The node with its sessions, and the address of its page."""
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
        yield re.search(r'url=([^"]+)"', page)[1]
    finally:
        try:
            ask({'shutdown': True})
            node.wait(10)
        except (OSError, sp.TimeoutExpired):
            node.kill()


def main():
    with up() as address:
        if sys.argv[1:] == ['--hold']:
            print(address, flush=True)
            sys.stdin.readline()
            return 0
        own = 'rig-window' in sys.argv[1] or 'measure' in sys.argv[1]
        return sp.call(sys.argv[1:] if own else [*sys.argv[1:], address], env=ENV)


if __name__ == '__main__':
    sys.exit(main())
