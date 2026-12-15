"""Drive a trusted prebuilt durable approval example against a loopback Responses peer."""
import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import select
import socket
import subprocess
import tempfile
import time


USER = 'Check the balance of account A-1, then transfer $500 to account B-2.'
SYSTEM = ("You are a banking assistant. Use the tools to carry out the user's request. "
          'Call one tool at a time.')
KEY = 'offline-probe-only'
CHOICE = '     [a]pprove / [d]eny / [e]dit args / a[b]ort? '
EDIT = '     replacement JSON args (single line): '
DENY = '     reason (shown to the model): '
BAL = 'get_balance'
PAY = 'transfer_funds'
TOOLS = {
    BAL: ('Get the balance of an account.', {'account': ('string', 'Account id')}),
    PAY: ('Transfer funds to an account.', {'to': ('string', 'Destination account id'),
                                            'amount': ('integer', 'Amount in whole dollars')}),
}
LIMIT = 256 * 1024


def check(ok, message):
    if not ok:
        raise ValueError(message)


def compact(value):
    return json.dumps(value, separators=(',', ':'), ensure_ascii=False, sort_keys=True)


@dataclass(frozen=True)
class Call:
    name: str
    args: object  # dict, raw argument text, or None for an absent member
    inputs: tuple = ()
    feedback: str = ''
    effect: str = ''
    kind: str = 'Execute'

    def original(self):
        return self.args if isinstance(self.args, dict) else {}

    def item(self, cid):
        obj = dict(type='function_call', id='fc_' + cid, call_id=cid, name=self.name,
                   status='incomplete' if self.kind == 'Answered' else 'completed')
        if self.args is not None:
            obj['arguments'] = self.args if isinstance(self.args, str) else compact(self.args)
        return obj


A = {'account': 'A-1'}
B = {'amount': 500, 'to': 'B-2'}
READ = Call(BAL, A, ('  ApPrOvE  ',), 'account A-1 balance: $1000', '   💰 [get_balance] -> A-1\n')
SEND = Call(PAY, B, ('A',), 'transferred $500 to B-2', '   🏦 [transfer_funds] -> $500 to B-2\n')
BAD_EDIT = '     ! no valid JSON; denying instead\n'
NO_JSON = 'denied: the reviewer supplied no valid JSON to edit with'
UNCLEAR = 'denied: no clear approval given'
DEFAULT = 'denied by the human reviewer'
REASON = 'No: AcCt-XYZ, "Case" \\ Ω'
CUT = Call(PAY, B, feedback=r'output limit|cut off|truncat', kind='Answered')
BAD = Call(BAL, '[42]', feedback=r'not a JSON object|invalid arguments|malformed', kind='Malformed')

# One list per model turn. End with a message unless the run stops earlier.
CASES = {
    'ordinary': [[READ], [SEND]],
    'edit-case': [[Call(PAY, B, ('EdIt', '{"amount":17,"to":"Bx-Q9"}'),
                        'transferred $17 to Bx-Q9', '   🏦 [transfer_funds] -> $17 to Bx-Q9\n')]],
    'deny-case': [[Call(PAY, B, ('DeNy', '  ' + REASON + '  '), REASON)]],
    'siblings': [[Call(BAL, A, ('d', 'not now'), 'not now'), READ, SEND]],
    'escaped-review': [[Call(BAL, {'account': 'A"\\B\nC'}, ('d', ''), DEFAULT)]],
    'unclear': [[Call(PAY, B, ('  ',), UNCLEAR), Call(BAL, A, ('yes',), UNCLEAR)]],
    'bad-edit': [[Call(PAY, B, ('e', '{oops'), NO_JSON, BAD_EDIT)]],
    'edit-eof': [[Call(PAY, B, ('e', None), NO_JSON, BAD_EDIT)]],
    'deny-eof': [[Call(PAY, B, ('D', None), DEFAULT)]],
    'choice-eof': [[Call(PAY, B, (None,))]],
    'abort': [[Call(PAY, B, ('AbOrT',))]],
    'abort-mid-batch': [[READ, Call(PAY, B, ('b',)), SEND]],
    'unknown-tool': [[READ, Call('ghost_tool', {})]],
    'malformed': [[BAD]],
    'malformed-sibling': [[BAD, READ]],
    'missing-and-empty': [[Call(BAL, None, ('e', '{"account":"abc"}'),
                                'account abc balance: $1000', '   💰 [get_balance] -> abc\n'),
                           Call(BAL, '', ('d', 'empty'), 'empty'),
                           Call(BAL, {}, ('a',), r'missing field|invalid arguments|arguments were invalid')]],
    'cut-with-sibling': [[READ, CUT]],
    'cut-only': [[CUT]],
    'turn-limit': [[READ]] * 10,
}


def response(turn, batch):
    cut = any(c.kind == 'Answered' for _, c in batch)
    output = [c.item(cid) for cid, c in batch] or [dict(
        type='message', role='assistant', id='msg_final', status='completed',
        content=[dict(type='output_text', text='Done-Z9', annotations=[])])]
    return dict(id=f'resp_{turn}', object='response', created_at=1, model='gpt-4o',
                status='incomplete' if cut else 'completed', tools=[], output=output,
                incomplete_details={'reason': 'max_output_tokens'} if cut else None)


def text(value):
    if isinstance(value, list):
        return ''.join(part['text'] for part in value)
    check(isinstance(value, str), f'expected text: {value!r}')
    return value


def verify_request(body, history):
    check(body['model'] == 'gpt-4o' and not body.get('stream'), 'wrong model or streaming')
    check(not set(body).difference({'model', 'input', 'instructions', 'tools', 'stream'}),
          f'unexpected model settings: {list(body)}')
    tools = body['tools']
    check(sorted(t['name'] for t in tools) == sorted(TOOLS), 'wrong tools')
    for tool in tools:
        desc, fields = TOOLS[tool['name']]
        schema = tool['parameters']
        check(tool['type'] == 'function' and tool['description'] == desc and tool['strict'] is False
              and schema['type'] == 'object' and sorted(schema['required']) == sorted(fields)
              and schema['properties'] == {k: dict(type=t, description=d) for k, (t, d) in fields.items()},
              f'changed definition: {tool}')
    items = list(body['input'])
    system = body.get('instructions')
    if not system and items[0].get('role') in ('system', 'developer'):
        system = text(items.pop(0)['content'])
    check(system == SYSTEM, f'wrong system: {system!r}')
    prompt = items.pop(0)
    check(prompt['role'] == 'user' and text(prompt['content']) == USER, 'wrong user prompt')
    for batch in history:
        for cid, call in batch:
            item = items.pop(0)
            check((item['type'], item['call_id'], item['name']) == ('function_call', cid, call.name),
                  f'wrong assistant call: {item}')
            args = item.get('arguments')
            if isinstance(args, str) and args.strip():
                args = json.loads(args)
            check(args == call.original() or (call.kind == 'Malformed' and args == [42])
                  or (call.args in (None, '') and args in (None, '')),
                  f'{cid}: changed reviewed arguments: {args!r}')
        for cid, call in batch:
            item = items.pop(0)
            check((item['type'], item['call_id']) == ('function_call_output', cid),
                  f'wrong result: {item}')
            got = text(item['output'])
            if call.kind != 'Execute' or call.args == {}:
                ok = re.search(call.feedback, got, re.I)
            else:
                ok = got in (call.feedback, compact(call.feedback), json.dumps(call.feedback))
            check(ok, f'{cid}: expected {call.feedback!r}, got {got!r}')
    check(not items, f'extra input: {items}')


def checkpoint(path, turn, batch):
    with path.open('rb') as file:
        raw = file.read(LIMIT + 1)
    check(len(raw) <= LIMIT, 'oversized handoff')
    run = json.loads(raw)
    check(run['format'] and run['max_turns'] == 10 and run['current_turn'] == turn
          and run['new_messages'], 'not the current suspended run')
    slots = run['state']['ExecutingTools'][0]['slots']
    check(len(slots) == len(batch), 'wrong pending batch size')
    for slot, (cid, call) in zip(slots, batch):
        ticket = slot[call.kind]
        if call.kind == 'Answered':
            check(cid in compact(ticket), f'missing cut-off id {cid}')
        else:
            fn = ticket['function']
            check(ticket['id'] == {'provider': cid} and fn['name'] == call.name
                  and fn['arguments'] == call.original(),
                  f'wrong pending ticket for {cid}')
            if call.kind == 'Malformed':
                check(fn['invalid_arguments'] == call.args, 'lost malformed argument text')


class Trial:
    def __init__(self, process, listener, root):
        self.p = process
        self.server = listener
        self.file = root / 'rig_durable_approval.json'
        self.end = time.monotonic() + 8
        self.output = b''
        self.expected = ''

    def left(self):
        seconds = self.end - time.monotonic()
        check(seconds > 0, 'case deadline')
        return seconds

    def wait_for(self, event):
        expected = self.expected.encode()
        while True:
            if event != 'error':
                check(expected.startswith(self.output), f'expected transcript ending {expected[-170:]!r}')
            if event == 'prompt' and self.output == expected:
                check(not select.select([self.server], [], [], 0)[0], 'model called during review')
                return
            ready = select.select([self.p.stdout, self.server], [], [], self.left())[0]
            if self.p.stdout in ready:
                chunk = os.read(self.p.stdout.fileno(), 8192)
                if not chunk:
                    check(event == 'error' or (event == 'end' and self.output == expected),
                          f'unexpected exit awaiting {event}')
                    check(not select.select([self.server], [], [], 0)[0], 'extra model request')
                    return
                self.output += chunk
                check(len(self.output) <= LIMIT, 'oversized transcript')
            elif self.server in ready:
                check(event == 'model' and self.output == expected, 'unexpected model call or output order')
                return

    def exchange(self, history, answer):
        self.wait_for('model')
        check(not self.file.exists(), 'handoff survived into model inference')
        conn, _ = self.server.accept()
        with conn:
            data = b''
            while b'\r\n\r\n' not in data:
                conn.settimeout(self.left())
                chunk = conn.recv(4096)
                check(chunk and len(data) < 16384, 'missing or oversized HTTP headers')
                data += chunk
            head, body = data.split(b'\r\n\r\n', 1)
            route, *lines = head.decode('ascii').split('\r\n')
            check(route == 'POST /v1/responses HTTP/1.1', f'unexpected route: {route}')
            headers = {k.lower(): v.strip() for k, v in (line.split(':', 1) for line in lines)}
            check(headers['host'] == f'127.0.0.1:{self.server.getsockname()[1]}' and
                  headers['authorization'] == 'Bearer ' + KEY and
                  headers['content-type'].split(';')[0] == 'application/json', 'wrong HTTP headers')
            size = int(headers['content-length'])
            check(len(body) <= size <= LIMIT, 'bad HTTP body size')
            while len(body) < size:
                conn.settimeout(self.left())
                chunk = conn.recv(size - len(body))
                check(chunk, 'short HTTP body')
                body += chunk
            verify_request(json.loads(body), history)
            payload = compact(answer).encode()
            conn.settimeout(self.left())
            conn.sendall(b'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n'
                         + f'Content-Length: {len(payload)}\r\n\r\n'.encode() + payload)

    def finish(self, error=None):
        self.wait_for('error' if error else 'end')
        status = self.p.wait(timeout=self.left())
        check(not self.file.exists(), 'handoff not removed')
        if error:
            out = self.output.decode()
            check(status == 1 and out.startswith(self.expected) and error in out and
                  not any(s in out[len(self.expected):] for s in ('approval required:', ' -> ', '✓ ', 'run suspended')),
                  f'expected failure: {error}')
        else:
            check(status == 0, f'nonzero exit: {status}')

    def drive(self, turns):
        self.expected = f'User: {USER}\n'
        history = []
        for turn, calls in enumerate(turns + [[]], 1):
            batch = [(f'call_{turn}_{i}', c) for i, c in enumerate(calls)]
            self.expected += f'\n→ model call #{turn}\n'
            self.exchange(history, response(turn, batch))
            if not calls:
                self.expected += '\n✓ Done-Z9\n'
                return self.finish()
            if any(c.name not in TOOLS for c in calls):
                return self.finish('model called unknown tool `ghost_tool`')
            if any(c.kind != 'Answered' for c in calls):
                self.expected += f'\n💾 run suspended to {self.file}\n'
            for call in calls:
                if not call.inputs:
                    continue
                self.expected += f'\n⏸  approval required: {call.name}({compact(call.original())})\n' + CHOICE
                for i, line in enumerate(call.inputs):
                    if i:
                        self.expected += EDIT if call.inputs[0].lower().startswith('e') else DENY
                    self.wait_for('prompt')
                    checkpoint(self.file, turn, batch)
                    if line is None:
                        self.p.stdin.close()
                    else:
                        self.p.stdin.write((line + '\n').encode())
                        self.p.stdin.flush()
                if not call.feedback:
                    self.expected += '\nrun aborted by the reviewer\n'
                    return self.finish()
                self.expected += call.effect
            history.append(batch)
            if turn == 10:
                return self.finish('reached the max turns limit of 10')


def run(binary, scratch, turns):
    with tempfile.TemporaryDirectory(dir=scratch) as directory, socket.socket() as server:
        server.bind(('127.0.0.1', 0))
        server.listen(2)
        server.setblocking(False)
        env = {'PATH': os.environ['PATH'], 'TMPDIR': directory, 'OPENAI_API_KEY': KEY,
               'OPENAI_BASE_URL': f'http://127.0.0.1:{server.getsockname()[1]}/v1'}
        with subprocess.Popen([binary], cwd=directory, env=env, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as p:
            trial = Trial(p, server, Path(directory))
            try:
                trial.drive(turns)
            except Exception as exc:
                raise RuntimeError(f'{exc}; output tail: {trial.output[-300:].decode(errors="replace")!r}') from exc
            finally:
                if p.poll() is None:
                    p.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('--scratch', type=Path, default=Path.cwd(), help='disk-backed directory')
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    failures = 0
    for name, turns in CASES.items():
        try:
            run(binary, args.scratch.resolve(strict=True), turns)
        except Exception as exc:
            print(f'FAIL {name}: {str(exc)[:1200]}', flush=True)
            failures += 1
        else:
            print(f'PASS {name}', flush=True)
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
