"""The companion and a partner whose session has ended, with stand-ins for the node and for what hears
and speaks. DRIVER=partner companion.sh, with LAB/rig-companion built with `trial`."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json, math, os, re, socket, struct, subprocess as sp, threading, time, wave
from pathlib import Path

LAB = Path(os.environ['LAB'])
home, voice = LAB / 'ended-rig', LAB / 'ended-voice'
(home / 'node').mkdir(parents=True); voice.mkdir()
checked, failed = [], []


def check(name, ok, *more):
    checked.append(name)
    print('PASS' if ok else 'FAIL', name, *(() if ok else more), flush=True)
    if not ok:
        failed.append(name)


def wait(fn, seconds=15):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if fn():
            return True
        time.sleep(.05)
    return False


OLD, NEXT = (dict(node='local', session=s, agent=s + '-1') for s in ('old', 'next'))
GENES = '50' * 20


class Node:
    """All that the companion asks of a node."""
    revision, pick, ended = 1, OLD, True
    picks, sent, lines = [], [], []
    changed = threading.Condition()

    def line():
        told = dict(pick=dict(revision=Node.revision, target=Node.pick), computer=None)
        if Node.ended:
            told |= dict(ended=dict(name='the builder'), next=dict(target=NEXT, name='the helper'))
        return told

    def turn(pick, ended):
        with Node.changed:
            Node.revision += 1; Node.pick, Node.ended = pick, ended
            Node.changed.notify_all()

    def serve(wire):
        file = wire.makefile('rw')
        asked = json.loads(file.readline())
        answer = lambda what: (file.write(json.dumps(what) + '\n'), file.flush())
        if 'companion' in asked:
            while True:
                with Node.changed:
                    answer(Node.line()); Node.changed.wait()
        elif 'set_pick' in asked:
            Node.picks.append(asked['set_pick'])
            if asked['set_pick']['revision'] != Node.revision:
                return answer({'error': 'changed'})
            answer({'revision': Node.revision + 1}); Node.turn(asked['set_pick']['target'], False)
        elif 'call' in asked:
            op, target = asked['call']['op'], asked['call']['session']
            if op == 'Sessions':
                row = dict(id='next', start='s', incarnation='i', pid=1, name='work', fox=dict(name='Kako', genes=GENES),
                           agents=[dict(agent='next-1', title='the helper', state='idle')])
                return answer({'Sessions': [row]})
            if 'Submit' in op:
                Node.sent.append((target, op['Submit']['text']))
                if target == 'next' or not Node.ended:
                    return answer({'Accepted': {'through': {'run': 'r', 'at': 1}}})
            answer({'Rejected': 'Missing'})
        else:
            answer({})


class Speech(BaseHTTPRequestHandler):
    protocol_version, hears, said = 'HTTP/1.1', '', []

    def log_message(self, *_):
        pass

    def do_POST(self):
        body = self.rfile.read(int(self.headers['Content-Length']))
        if self.path.endswith('/speech'):
            Speech.said.append(json.loads(body)['input']); made = tone(.4)
        else:
            made = json.dumps({'text': Speech.hears}).encode()
        self.send_response(200); self.send_header('Content-Length', str(len(made))); self.end_headers()
        self.wfile.write(made)


def tone(seconds, rate=24000):
    return b''.join(struct.pack('<h', int(9000 * math.sin(n * .2))) for n in range(int(seconds * rate)))


door = socket.socket(socket.AF_UNIX); door.bind(str(home / 'node/control.sock')); door.listen(32)
threading.Thread(target=lambda: [threading.Thread(target=Node.serve, args=(door.accept()[0],), daemon=True).start()
                                 for _ in iter(int, 1)], daemon=True).start()
speech = ThreadingHTTPServer(('127.0.0.1', 18090), Speech)
threading.Thread(target=speech.serve_forever, daemon=True).start()
with wave.open(str(voice / 'clip.wav'), 'wb') as out:
    out.setparams((1, 2, 24000, 0, 'NONE', '')); out.writeframes(tone(1) + bytes(24000))
url = 'base_url = "http://127.0.0.1:18090/v1"\nmodel = "m"\n'
(home / 'settings.toml').write_text(f'[voice]\nprovider = "pipeline"\n[voice.stt]\n{url}[voice.tts]\n{url}voice = "v"\n')
env = {**os.environ, 'RIG_HOME': str(home), 'COMPANION_LOG': str(LAB / 'ended-seen'), 'VOICE_TRIAL': str(voice), 'RUST_BACKTRACE': '1'}
out = open(LAB / 'companion.log', 'w')
fox = sp.Popen([LAB / 'rig-companion'], env=env, stdin=sp.DEVNULL, stdout=out, stderr=out)
hand = sp.Popen([LAB / 'rig-companion', 'hand'], env=env, text=True, stdin=sp.PIPE, stdout=sp.PIPE)


def lines(path):
    return [json.loads(l) for l in path.read_text().split('\n')[:-1]] if path.exists() else []


seen = lambda: [s for s in lines(LAB / 'ended-seen') if 'mood' in s]
log = lambda: lines(voice / 'log')
says = lambda what: wait(lambda: seen() and what in (seen()[-1]['said'] or ''))


def picture(name):
    sp.run(['grim', '-s', '2', '-g', '700,420 580x300', f'target/{name}.png'], check=True)


def tap():
    hand.stdin.write('click 1244 611\n'); hand.stdin.flush(); hand.stdout.readline()


def talk(what, hears):
    """Held if `what` is down, and else with the microphone left open."""
    Speech.hears, at = hears, len(log())
    sp.run([LAB / 'rig-companion', 'talk', *([what] if what else [])], env=env, check=True)
    wait(lambda: any(e['what'] == 'microphone' and e['more'] == 'open' for e in log()[at:]))
    (voice / 'play.new').write_text(str(voice / 'clip.wav')); (voice / 'play.new').rename(voice / 'play')
    wait(lambda: any(e['what'] == 'last sound' for e in log()[at:])); time.sleep(.3)
    if what:
        sp.run([LAB / 'rig-companion', 'talk', 'up'], env=env, check=True)
    wait(lambda: any(e['what'] == 'told' and 'Said' in e['more'] for e in log()[at:])); time.sleep(1)


try:
    check('she says who has ended, and offers the next', says('the builder has ended. Tap me to talk to the helper in work here.'), seen()[-2:])
    time.sleep(3); picture('ended'); tap()
    check('a tap picks it', wait(lambda: Node.picks == [dict(revision=1, target=NEXT)]), Node.picks)
    check('and then she is for it', wait(lambda: seen()[-1]['pick'] == NEXT and 'ended' not in (seen()[-1]['said'] or '')), seen()[-1])
    check('nothing was sent', Node.sent == [], Node.sent)

    Node.turn(OLD, True); says('has ended'); Node.sent.clear()
    time.sleep(21)
    check('after a while she says it no more', not (seen()[-1]['said'] or ''), seen()[-1])
    check('and rests', seen()[-1]['mood'] == 'Resting', seen()[-1])
    picture('ended-waits')
    Node.picks.clear(); tap()
    check('the first tap only shows it again', says('has ended') and Node.picks == [], Node.picks)
    time.sleep(1); tap()
    check('the second one picks', wait(lambda: len(Node.picks) == 1), Node.picks)

    Node.turn(OLD, False); wait(lambda: seen()[-1]['pick'] == OLD); Node.sent.clear()
    talk('down', 'Is anybody there?')
    check('she waits for its answer', wait(lambda: Node.sent and seen()[-1]['mood'] == 'Thinking'), Node.sent, seen()[-1])
    Node.turn(OLD, True)
    check('it ends, and she waits no more', wait(lambda: seen()[-1]['mood'] == 'Resting', 5), seen()[-1])
    check('and says that it had that', says('ended before it answered'), seen()[-1])
    check('which is sent to nobody else', len(Node.sent) == 1, Node.sent)

    Node.turn(OLD, False); Node.sent.clear(); time.sleep(.5)
    Node.turn(OLD, True); says('has ended'); Node.picks.clear()
    talk('down', 'Is it done?')
    check('his words wait, to be seen', says('Is it done?') and 'Tap me to send it' in seen()[-1]['said'], seen()[-1])
    check('and she asks aloud', wait(lambda: any('Shall I send it to the helper in work here?' in s for s in Speech.said)), Speech.said)
    check('nobody got them', Node.sent == [] and Node.picks == [], Node.sent, Node.picks)
    time.sleep(1.5)
    talk('', 'Yes.')
    check('a yes from an open microphone is none', Node.picks == [] and Node.sent == [], Node.picks, Node.sent)
    check('there she asks for the name', wait(lambda: any('say Kako' in s for s in Speech.said)), Speech.said)
    time.sleep(2)
    sp.run([LAB / 'rig-companion', 'talk'], env=env, check=True); time.sleep(.5)
    talk('down', 'Yes.')
    check('with the key held it is one', wait(lambda: len(Node.picks) == 1), Node.picks)
    check('and then they go out, once', wait(lambda: Node.sent == [('next', 'Is it done?')]) and not time.sleep(2) and len(Node.sent) == 1, Node.sent)

    Node.turn(OLD, True); says('has ended'); Node.picks.clear(); Node.sent.clear()
    talk('', 'And the tests?')
    time.sleep(2)
    Speech.hears, at = 'Cako.', len(log())
    (voice / 'play.new').write_text(str(voice / 'clip.wav')); (voice / 'play.new').rename(voice / 'play')
    check('the name chooses with an open microphone', wait(lambda: len(Node.picks) == 1), Node.picks, log()[at:])
    check('and the words go there', wait(lambda: Node.sent == [('next', 'And the tests?')]), Node.sent)

    Node.turn(OLD, True); says('has ended')
    talk('down', 'For nobody.'); fox.terminate(); fox.wait(10)
    aside = home / 'node/not-sent.txt'
    check('what waits as she quits is put aside', aside.exists() and aside.read_text() == 'For nobody.\n', aside.exists() and aside.read_text())
finally:
    fox.kill(); hand.terminate()
print('FAILED', failed, 'of', len(checked))
raise SystemExit(bool(failed))
