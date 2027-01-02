"""The companion as a program of its own, on a headless desktop, against two real daemons."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json, os, re, signal, subprocess as sp, threading, time
from lab import LAB, Machine, pair, wait

release, hold_computer, requests = threading.Event(), threading.Event(), []


class Model(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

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
            return self.respond({'capabilities': ['completion', 'tools', 'vision'],
                                 'model_info': {'general.context_length': 131072}})
        def text(content):
            return content if isinstance(content, str) else ' '.join(i.get('text', '') for i in content or [])
        messages = req['messages']
        turns = [text(m['content']) for m in messages if m['role'] == 'user']
        requests.append(turns)
        last = next((t for t in reversed(turns) if t.strip()), '')
        finish, message = 'stop', {'role': 'assistant', 'content': 'Answered ' + last}
        if 'build on the server' in last:
            message['content'] = 'Yes. All **214 tests** passed, and it took 3 min 12 s. Shall I publish it?'
        if 'Slow' in last:
            release.wait(120)
        if 'UseComputer' in last:
            if not any(m['role'] == 'tool' for m in messages[-3:]):
                call = {'index': 0, 'id': 'one', 'type': 'function',
                        'function': {'name': 'computer', 'arguments': json.dumps({'action': 'look'})}}
                finish, message = 'tool_calls', {'role': 'assistant', 'content': None, 'tool_calls': [call]}
            else:
                print('the computer said', [text(m['content'])[:200] for m in messages if m['role'] == 'tool'])
                hold_computer.wait(120)
        stream = req.get('stream', False)
        choice = {'index': 0, 'delta' if stream else 'message': message, 'finish_reason': finish}
        self.respond({'id': 'c', 'object': 'chat.completion.chunk' if stream else 'chat.completion', 'created': 0,
                      'model': 'qwen3', 'choices': [choice],
                      'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15}}, stream)


def check(name, ok, *more):
    print('PASS' if ok else 'FAIL', name, *(() if ok else more), flush=True)
    if not ok:
        failed.append(name)


failed = []


class Fox:
    """The program, what it says it shows, and a person at it."""

    def __init__(self, machine):
        self.machine, self.log = machine, LAB / 'seen'
        self.start()

    def start(self):
        env = {**self.machine.env, 'COMPANION_LOG': str(self.log), 'RUST_BACKTRACE': '1',
               'SWAYSOCK': os.environ['SWAYSOCK']}
        self.from_here = len(self.seen())
        out = open(LAB / 'companion.log', 'a')
        self.proc = sp.Popen([LAB / 'rig-companion'], env=env, stdin=sp.DEVNULL, stdout=out, stderr=out)

    def kill(self):
        self.proc.kill()
        self.proc.wait()

    def seen(self):
        if not self.log.exists():
            return []
        lines = self.log.read_text().split('\n')[:-1]
        return [json.loads(line) for line in lines]

    def now(self):
        seen = [s for s in self.seen() if 'mood' in s]
        return seen[-1] if seen else {}

    def until(self, what, holds, seconds=40, since=0):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            assert self.proc.poll() is None, 'the companion ended'
            hit = next((s for s in self.seen()[since:] if 'mood' in s and holds(s)), None)
            if hit:
                return hit
            time.sleep(.05)
        print('never:', what, self.seen()[-6:])
        return None

    def does(self, what):
        if not hasattr(Fox, 'hand'):
            Fox.hand = sp.Popen([LAB / 'rig-companion', 'hand'], env=self.machine.env, text=True, stdin=sp.PIPE, stdout=sp.PIPE)
            time.sleep(.5)
        Fox.hand.stdin.write(what + '\n'); Fox.hand.stdin.flush()
        assert Fox.hand.stdout.readline() == 'done\n'

    def write(self, text, send=True, rest=.3):
        time.sleep(rest)
        at = len(self.seen())
        for _ in range(4):
            self.does('click 1244 684')
            if self.until('the line', lambda s: s['line'], 5, at):
                break
        else:
            raise AssertionError('the line never opens')
        opened = int(time.time() * 1000)
        time.sleep(.7)
        self.does('text ' + text)
        typed = int(time.time() * 1000)
        time.sleep(.2)
        self.does('key Return' if send else 'key Escape')
        closed = bool(self.until('closed', lambda s: not s['line'], 10, at + 1))
        did = [x for x in self.seen()[at:] if 'Wrote' in x.get('did', '')]
        right = closed and len(did) == 1 and did[0]['did'] == ('Wrote(Some(\"%s\"))' % text if send else 'Wrote(None)').replace('\\', '')
        check(f'the line says {text[:20]}', right, did, 'opened', opened, 'typed', typed)
        return at


def sessions(machine, node='local'):
    said = machine.ask({'call': dict(node=node, session='', agent='', op='Sessions')})
    return said.get('Sessions', []) if isinstance(said, dict) else []


def read(target):
    said = a.ask({'call': {**target, 'op': {'Read': {'after': None}}}})
    return said.get('Snapshot', {}).get('rows', []) if isinstance(said, dict) else []


def times(target, text):
    return sum(r['kind'] in ('user', 'waiting', 'kept') and r['text'] == text for r in read(target))


def pick(target):
    revision = a.ask({'pick': True})['revision']
    return a.ask({'set_pick': {'revision': revision, 'target': target}})


def everywhere(text):
    return [times(t, text) for t in targets]


def shot(name):
    time.sleep(.6)
    sp.run(['grim', str(LAB / f'{name}-whole.png')], check=True)
    sp.run(['grim', '-s', '2', '-g', '620,440 660x280', str(LAB / f'{name}-close.png')], check=True)


def shots():
    """What she looks like, as the desktop shows it."""
    global fox
    fox = Fox(a)
    fox.until('her first look', lambda s: s['pick'], 60)
    time.sleep(2)
    shot('1-at-rest')
    far = targets[2]
    pick(far)
    fox.until('the pick', lambda s: s['pick'] == far)
    time.sleep(.5)
    at = len(fox.seen())
    fox.does('click 1244 684')
    assert fox.until('the line', lambda s: s['line'], 8, at)
    time.sleep(.7)
    fox.does('text Is the build on the server done?')
    shot('2-typed-line')
    fox.does('key Return')
    assert fox.until('the answer', lambda s: '214' in (s['said'] or ''), 40, at)
    shot('3-answer')
    a.ask({'unpair': 'bravo'})
    at = fox.write('Then publish it, please.')
    assert fox.until('not sent', lambda s: 'not sent' in (s['said'] or ''), 30, at)
    shot('4-not-reachable')
    print([s for s in fox.seen() if s.get('said')][-1])


def scenario():
    global targets, fox
    pair(a, b)
    peer = a.ask({'status': True})['peers'][0][0]
    for node in ('local', peer):
        wait(lambda: a.ask({'call': dict(node=node, session='', agent='', op='Sessions')}) == {'Sessions': []})
        for name in ('one', 'two'):
            op = {'Start': dict(id=name, folder=name, resume=None)}
            assert a.ask({'call': dict(node=node, session='', agent='', op=op)}) == 'Starting'
    targets, starts = [], []
    for node in ('local', peer):
        wait(lambda: len(sessions(a, node)) == 2, 600)
        for s in sorted(sessions(a, node), key=lambda s: s['start']):
            targets.append(dict(node=node, session=s['id'], agent=s['agents'][0]['agent']))
            starts.append(s)
    print('targets', targets)
    if os.environ.get('SHOTS'):
        return shots()
    # 1. Nobody picked: the first agent of the first session that came. No page, no window.
    first = a.ask({'pick': True})
    check('a first pick without a companion', first['target'] in targets[:2], first)
    fox = Fox(a)
    hit = fox.until('her first look', lambda s: s['pick'] == first['target'], 60)
    check('she is for it', bool(hit), (LAB / 'companion.log').read_text()[-3000:])
    time.sleep(1)
    print('windows of the desktop:', sp.check_output(['swaymsg', '-t', 'get_tree', '-r'], text=True).count('"app_id"'))
    sp.run(['grim', str(LAB / 'first.png')])

    # A line at once after another, before the desktop took the keys back.
    pick(targets[0]); time.sleep(1)
    for n in range(6):
        fox.write(f'First-{n}'); fox.write(f'Second-{n}', rest=0)
    time.sleep(3)

    # 8. Start fresh, here and on the other machine, while the old one works.
    for i in (1, 2):
        old = targets[i]
        pick(old); fox.until('pick', lambda s: s['pick'] == old, 20, len(fox.seen()) - 1); time.sleep(.3)
        fox.write(f'Slow-old-{i}')
        wait(lambda: times(old, f'Slow-old-{i}') == 1)
        at = fox.write('/fresh')
        hit = fox.until('the new agent', lambda s: s['pick'] and s['pick']['agent'].startswith('fresh-'), 30, at)
        check(f'a fresh agent {i}', bool(hit))
        if not hit:
            print('did', [x for x in fox.seen()[at:] if 'did' in x])
            print('rows', [(r['kind'], r['text'][:80]) for r in read(old)])
            print('asked here', a.ask({'call': {**old, 'op': {'NewAgent': {'id': f'direct-{i}'}}}}))
            release.set(); time.sleep(1); release.clear()
            continue
        new = hit['pick']
        check(f'in the same session {i}', (new['node'], new['session']) == (old['node'], old['session']))
        at = fox.write(f'New-{i}')
        check(f'the new one answers {i}', bool(fox.until('answer', lambda s: f'Answered New-{i}' in (s['said'] or ''), 40, at)))
        check(f'without a past {i}', [r['text'] for r in read(new) if r['kind'] == 'user'] == [f'New-{i}'], read(new))
        check(f'no old words in its request {i}', not any(f'New-{i}' in t[-1] and len(t) > 2 for t in requests if t))
        release.set()
        wait(lambda: any(f'Answered Slow-old-{i}' in r['text'] for r in read(old)))
        check(f'the old one went on {i}', True)
        release.clear()

    # 2. Each of the four sessions.
    for i, target in enumerate(targets):
        check(f'picked {i}', 'revision' in pick(target))
        fox.until('the pick', lambda s: s['pick'] == target) or check('mirrored', False)
        time.sleep(.3)
        at = fox.write(f'Words-{i}')
        hit = fox.until('the answer', lambda s: f'Answered Words-{i}' in (s['said'] or ''), 40, at)
        check(f'the answer of {i} is shown', bool(hit))
        check(f'once, and only there {i}', everywhere(f'Words-{i}') == [int(j == i) for j in range(4)],
              everywhere(f'Words-{i}'))

    # 3. She turns while an answer is on its way.
    pick(targets[0]); fox.until('pick', lambda s: s['pick'] == targets[0]); time.sleep(.3)
    at = fox.write('Slow-late')
    wait(lambda: times(targets[0], 'Slow-late') == 1)
    pick(targets[1]); fox.until('pick', lambda s: s['pick'] == targets[1], 20, at)
    release.set()
    wait(lambda: any('Answered Slow-late' in r['text'] for r in read(targets[0])))
    time.sleep(2)
    check('a late answer is not shown', not any('Answered Slow-late' in (s.get('said') or '') for s in fox.seen()[at:]))
    release.clear()

    # 4. The daemon goes, and is back.
    a.proc.kill(); a.proc.wait()
    at = len(fox.seen())
    check('she says that the node is gone', bool(fox.until('gone', lambda s: 'does not run' in (s['said'] or ''), 10)))
    at = fox.write('While-gone')
    check('not sent, and told', bool(fox.until('told', lambda s: 'not sent' in (s['said'] or '') and 'While-gone' in s['said'], 15, at)))
    a.start()
    wait(lambda: len(sessions(a)) == 2, 30)
    back = a.ask({'pick': True})
    check('the pick outlives the daemon', back['target'] == targets[1], back)
    wait(lambda: read(targets[2]), 60)
    time.sleep(1)
    check('nothing is sent later', everywhere('While-gone') == [0, 0, 0, 0], everywhere('While-gone'))
    at = fox.write('After-daemon')
    check('it goes on', bool(fox.until('answer', lambda s: 'Answered After-daemon' in (s['said'] or ''), 40, at)))

    # 5. The daemon goes between a line and its receipt: the session has it, and cannot say so.
    pid = next(s['pid'] for s in sessions(a) if s['id'] == targets[1]['session'])
    os.kill(pid, signal.SIGSTOP)
    at = fox.write('No-receipt')
    time.sleep(.5)
    a.proc.kill(); a.proc.wait()
    os.kill(pid, signal.SIGCONT)
    a.start()
    wait(lambda: len(sessions(a)) == 2, 30)
    hit = fox.until('what became of it', lambda s: 'Answered No-receipt' in (s['said'] or '') or 'not known' in (s['said'] or ''), 70, at)
    count = everywhere('No-receipt')
    print('without a receipt:', count, hit)
    check('without a receipt: at most once, and told', bool(hit) and sum(count) <= 1 and (sum(count) == 1 or 'not known' in hit['said']))

    # 6. The session goes, and is back.
    s = next(s for s in sessions(a) if s['id'] == targets[1]['session'])
    stop = {'Stop': dict(id='q', incarnation=s['incarnation'])}
    assert a.ask({'call': {**targets[1], 'agent': '', 'op': stop}}) == 'Stopping'
    wait(lambda: len(sessions(a)) == 1, 30)
    at = fox.write('No-session')
    check('no session: not sent, and told', bool(fox.until('told', lambda s: 'not sent' in (s['said'] or '') and 'No-session' in s['said'], 15, at)))
    op = {'Start': dict(id='again', folder=s['start'], resume=s['id'])}
    assert a.ask({'call': dict(node='local', session='', agent='', op=op)}) == 'Starting'
    wait(lambda: len(sessions(a)) == 2, 200)
    time.sleep(1)
    check('the pick outlives the session', a.ask({'pick': True})['target'] == targets[1])
    at = fox.write('After-session')
    check('it goes on after the session', bool(fox.until('answer', lambda s: 'Answered After-session' in (s['said'] or ''), 40, at)))
    check('what was not sent never came', everywhere('No-session') == [0, 0, 0, 0])

    # 7. She goes herself, and is back.
    fox.kill(); fox.start()
    hit = fox.until('back', lambda s: s['pick'] == targets[1], 30, fox.from_here)
    check('her pick after her own restart', bool(hit))

    # 9. What she costs at rest, after all this.
    time.sleep(8)
    def ticks():
        fields = open(f'/proc/{fox.proc.pid}/stat').read().rsplit(')', 1)[1].split()
        return int(fields[11]) + int(fields[12])
    before, began = ticks(), time.monotonic()
    time.sleep(60)
    cpu = (ticks() - before) / os.sysconf('SC_CLK_TCK') / (time.monotonic() - began) * 100
    memory = {k: int(v) // 1024 for k, v in re.findall(r'^(Rss|Pss|Private_Dirty|Private_Clean):\s+(\d+)', open(f'/proc/{fox.proc.pid}/smaps_rollup').read(), re.M)}
    print(f'AT REST: {cpu:.2f}% of a core over 60 s, MB {memory}, software drawing')

    # 10. An agent takes the computer. One fox, whoever shows it.
    here = targets[0]
    def own():
        """Whether the session shows a fox of its own, as its log has it."""
        told = []
        for log in a.home.rglob('*.log'):
            told += [line for line in log.read_text(errors='replace').split('\n') if 'the fox of this session is' in line]
        return sum(1 if 'is there' in line else -1 for line in told)
    sent = {'Submit': dict(id='computer', text='UseComputer', queue=False, **{'from': 'person'})}
    at = len(fox.seen())
    print('sent', a.ask({'call': {**here, 'op': sent}}))
    hit = fox.until('her mood', lambda s: s['mood'] in ('Looking', 'Acting', 'Thinking'), 40, at)
    check('she shows that an agent has the computer', bool(hit), [r['text'][:300] for r in read(here)][-3:])
    check('no second fox', own() == 0, own())
    died = time.time()
    fox.kill()
    try:
        wait(lambda: own() == 1, 10)
        print(f'without her, its own fox within {(time.time() - died) * 1000:.0f} ms')
        check('without her its own fox is there', True)
    except TimeoutError:
        check('without her its own fox is there', False)
    sp.run(['grim', str(LAB / 'own.png')])
    fox.start()
    hit = fox.until('back in the middle', lambda s: s['mood'] != 'Resting', 30, fox.from_here)
    appears = [s for s in fox.seen()[fox.from_here:] if 'appears' in s]
    check('she is back, and its own is gone', bool(hit) and bool(appears) and own() == 0, own(), appears)
    hold_computer.set()
    check('she rests once it is given back', bool(fox.until('rest', lambda s: s['mood'] == 'Resting', 30, len(fox.seen()) - 1)))

    # 11. The other machine is taken out.
    gone = targets[3]
    pick(gone); fox.until('pick', lambda s: s['pick'] == gone, 20, len(fox.seen()) - 1); time.sleep(.3)
    a.ask({'unpair': 'bravo'})
    at = fox.write('To-nobody')
    check('a machine that is gone: told', bool(fox.until('told', lambda s: 'To-nobody' in (s['said'] or ''), 20, at)))
    check('and the pick stays', a.ask({'pick': True})['target'] == gone)
    check('and nobody else got it', everywhere('To-nobody')[:2] == [0, 0])


model = ThreadingHTTPServer(('127.0.0.1', 11434), Model)
threading.Thread(target=model.serve_forever, daemon=True).start()
a, b = Machine('alpha'), Machine('bravo')
a.start(); b.start()
fox = None
try:
    scenario()
finally:
    release.set(); hold_computer.set()
    if fox:
        fox.proc.terminate()
    for m in (a, b):
        m.proc.terminate()
        m.proc.wait(5)
print('FAILED', failed)
print('COMPANION', (LAB / 'companion.log').read_text()[-3000:])
raise SystemExit(bool(failed))
