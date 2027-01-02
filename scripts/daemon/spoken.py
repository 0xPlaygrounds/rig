"""A call with the companion: recordings in the microphone's place, a real speech server on this
runner, and no key at the end of a sentence."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json, os, re, statistics, subprocess as sp, threading, time, urllib.request, uuid, wave
from lab import LAB, Machine, wait
import model as scripted

SPEECH = 'http://127.0.0.1:18080/v1'
NEAR = 'http://127.0.0.1:18081/v1'
STT, TTS = 'Systran/faster-distil-whisper-small.en', 'speaches-ai/Kokoro-82M-v1.0-ONNX'
ANSWER = 'The build on the server is done, and all of its tests passed this time. Shall I publish it?'


class Near(BaseHTTPRequestHandler):
    """Before the speech server. With `paced` it answers as soon as the one on the user's laptop
    does, as 33 timed it, one thing after the other, with what the real one had said."""
    protocol_version = 'HTTP/1.1'
    paced, hears, made, one = False, '', {}, (threading.Lock(), threading.Lock())

    def log_message(self, *_):
        pass

    def do_POST(self):
        body = self.rfile.read(int(self.headers['Content-Length']))
        speaks = self.path.endswith('/speech')
        asked = json.loads(body) if speaks else {}
        text, kept = asked.get('input', ''), (asked.get('input'), asked.get('speed', 1) > 1)
        if Near.paced:
            with Near.one[speaks]:
                time.sleep(.16 + .0101 * len(text) if speaks else .98)
            made = Near.made[kept] if speaks else json.dumps({'text': Near.hears}).encode()
        else:
            ask = urllib.request.Request(SPEECH + self.path.removeprefix('/v1'), body,
                                         {'Content-Type': self.headers['Content-Type']})
            made = urllib.request.urlopen(ask, timeout=120).read()
            if speaks:
                Near.made[kept] = made
        try:
            self.send_response(200)
            self.send_header('Content-Type', 'audio/pcm' if speaks else 'application/json')
            self.send_header('Content-Length', str(len(made)))
            self.end_headers()
            self.wfile.write(made)
        except (BrokenPipeError, ConnectionResetError):
            pass


voice = LAB / 'voice'
voice.mkdir()
checked, failed = [], []
# The measurements take longer than all checks together, so they are a run of their own.
SPEEDS = 'SPEEDS' in os.environ


class Model(scripted.Model):
    asked = []

    def do_POST(self):
        Model.asked.append(time.time() * 1000)
        super().do_POST()

    def respond(self, body, stream=False):
        for choice in body.get('choices', []) if isinstance(body, dict) else []:
            said = choice.get('delta', choice.get('message', {}))
            if (said.get('content') or '').startswith('Answered '):
                said['content'] = ANSWER
        super().respond(body, stream)


def check(name, ok, *more):
    checked.append(name)
    print('PASS' if ok else 'FAIL', name, *(() if ok else more), flush=True)
    if not ok:
        failed.append(name)


def speak(text, who, path):
    body = json.dumps({'model': TTS, 'voice': who, 'input': text, 'response_format': 'pcm'}).encode()
    ask = urllib.request.Request(SPEECH + '/audio/speech', body, {'Content-Type': 'application/json'})
    with wave.open(str(path), 'wb') as out:
        out.setparams((1, 2, 24000, 0, 'NONE', ''))
        out.writeframes(urllib.request.urlopen(ask, timeout=120).read() + bytes(24000))
    return path


def transcribe(path):
    mark = uuid.uuid4().hex
    body = (f'--{mark}\r\nContent-Disposition: form-data; name="model"\r\n\r\n{STT}\r\n--{mark}\r\n'
            f'Content-Disposition: form-data; name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n').encode()
    body += path.read_bytes() + f'\r\n--{mark}--\r\n'.encode()
    ask = urllib.request.Request(SPEECH + '/audio/transcriptions', body,
                                 {'Content-Type': 'multipart/form-data; boundary=' + mark})
    return json.load(urllib.request.urlopen(ask, timeout=120))['text']


def lines(path):
    return [json.loads(l) for l in path.read_text().split('\n')[:-1]] if path.exists() else []


def log():
    return lines(voice / 'log')


def until(what, since, holds=lambda e: True, seconds=30):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        hit = next((e for e in log()[since:] if e['what'] == what and holds(e)), None)
        if hit:
            return hit
        time.sleep(.02)
    print('never:', what, log()[-8:])
    return None


def seen():
    return [s for s in lines(LAB / 'seen') if 'mood' in s]


def rows(target):
    said = a.ask({'call': {**target, 'op': {'Read': {'after': None}}}})
    return said.get('Snapshot', {}).get('rows', []) if isinstance(said, dict) else []


def persons(target):
    return [r['text'] for r in rows(target) if r['kind'] in ('user', 'waiting', 'kept')]


def pick(target):
    return a.ask({'set_pick': {'revision': a.ask({'pick': True})['revision'], 'target': target}})


def does(what):
    hand.stdin.write(what + '\n'); hand.stdin.flush()
    assert hand.stdout.readline() == 'done\n'


def play(path):
    at = len(log())
    (voice / 'play.new').write_text(str(path)); (voice / 'play.new').rename(voice / 'play')
    return at


said_by = lambda e: re.search(r'text: "(.*)"', e['more'])
is_said = lambda e: e['more'].startswith('Said')


def sentence(path):
    """Plays a recording, and how long each part of the way to the answer takes."""
    at = play(path)
    told = until('told', at, is_said)
    sounds = told and until('speaker', at, lambda e: e['more'] == 'sounds')
    if not sounds:
        return None
    # On a busy machine she can pause between two pieces, which is not the end of her answer.
    def over():
        last = [e for e in log()[at:] if e['what'] in ('speaker', 'sentence')][-1]
        return last['more'] == 'silent' and time.time() * 1000 - last['at'] > 1200 + 2000 * (not Near.paced)
    wait(over, 60)
    now = log()[at:]
    last = next(e['at'] for e in now if e['what'] == 'last sound')
    end = [e['at'] for e in now if e['what'] == 'cut' and e['more'].startswith('Ends')][-1]
    look = [e['at'] for e in now if e['what'] == 'cut' and e['more'] == 'Look'][-1]
    # A sentence that ended first has its transcript only as it is told.
    there = ([e['at'] for e in now if e['what'] == 'transcript' and e['at'] >= look] or [told['at']])[-1]
    first = next(e['at'] for e in now if e['what'] == 'sentence')
    if first - told['at'] > 400:
        print('SLOW', first - told['at'], 'ms, the model was asked after',
              [round(t - told['at']) for t in Model.asked if told['at'] - 50 < t < first], 'load', os.getloadavg()[0], flush=True)
    return dict(text=said_by(told)[1], said=sum(e['what'] == 'told' and is_said(e) for e in now),
                end=end - last, stt=told['at'] - end, agent=first - told['at'], sound=sounds['at'] - first,
                all=sounds['at'] - last, stt_alone=there - look,
                gap=sum(int(e['more']) for e in now if e['what'] == 'gap'))


def parts(name, times):
    for part in ('end', 'stt', 'agent', 'sound', 'all', 'stt_alone', 'gap'):
        all_of = sorted(t[part] for t in times)
        if all_of:
            print(f'PART {name} {part}: median {statistics.median(all_of):.0f} ms, 9 of 10 within '
                  f'{all_of[len(all_of) * 9 // 10 - 1]}, from {all_of[0]} to {all_of[-1]}, n {len(all_of)}')


def paced(look):
    """The same sentences where the services take as long as on the user's laptop."""
    global fox
    fox.kill(); fox.wait()
    time.sleep(1)
    Near.paced, since = True, len(log())
    fox = companion(VOICE_LOOK=str(look))
    wait(lambda: seen()[-1]['pick'] and seen()[-1]['mood'] == 'Resting' and seen()[-1]['name'])
    time.sleep(2)
    does('key f9')
    until('warm', since)
    times = []
    for n, (who, text) in enumerate(SENTENCES):
        Near.hears = text
        got = sentence(clips[n])
        if got:
            check(f'paced {look}, as one: {text}', got['said'] == 1, got)
            times.append(got)
    parts(f'PACED look {look}', times)
    does('key f9')
    time.sleep(1)


HER, MARK = (1244, 611), (1244, 530)


def by_hand():
    """Held, she listens until she is let go of. Let go of on the small microphone she goes on, looks
    different, and a tap ends it and opens no line."""
    since = len(seen())
    look = lambda name: sp.Popen(['sh', '-c', f'sleep 1.3; grim -s 2 -g "1000,420 280x300" {LAB}/{name}.png; cp {LAB}/{name}.png target/'])
    a_look = look('held')
    does('slide {} {} {} {}'.format(*HER, *HER))
    a_look.wait()
    check('held, she listens', bool(wait(lambda: any(s['talk'] == 'Held' for s in seen()[since:]), 5)))
    wait(lambda: seen()[-1]['talk'] == 'None', 5)
    time.sleep(1)
    check('and no longer once she is let go of', seen()[-1]['talk'] == 'None' and not any(s['talk'] == 'Open' for s in seen()[since:]), seen()[-3:])
    since = len(seen())
    a_look = look('on-the-mark')
    does('slide {} {} {} {}'.format(*HER, *MARK))
    a_look.wait()
    time.sleep(1.5)
    check('let go of on the microphone, the call stays open', seen()[-1]['talk'] == 'Open', seen()[-3:])
    sp.run(['grim', '-s', '2', '-g', '1000,420 280x300', 'target/open.png'])
    at = play(clips[0])
    told = until('told', at, is_said)
    check('and she hears', bool(told))
    until('speaker', at, lambda e: e['more'] == 'sounds'); until('speaker', at, lambda e: e['more'] == 'silent')
    time.sleep(1)
    check('it is open after the answer too', seen()[-1]['talk'] == 'Open', seen()[-1])
    since = len(seen())
    does('click {} {}'.format(*HER))
    time.sleep(1.5)
    check('a tap ends it', seen()[-1]['talk'] == 'None', seen()[-1])
    check('and opens no line', not any(s['line'] for s in seen()[since:]), seen()[since:])
    fox = seen()[-1]['fox']
    session = next(s for s in a.ask({'call': dict(node='local', session='', agent='', op='Sessions')})['Sessions']
                   if s['id'] == seen()[-1]['pick']['session'])
    check("she is the fox of the picked agent's session", session['fox']['name'] == fox, session.get('fox'), fox)


def late():
    """How long the agent's first words take, and where, also while the disk is busy."""
    Near.made['Yes.', False] = bytes(4800)
    does('key f9')
    wait(lambda: seen()[-1]['mood'] == 'Listening')
    sentence(clips[0])
    Near.paced = True
    for name, hog in (('QUIET DISK', None), ('BUSY DISK', f'while :; do dd if=/dev/zero of={LAB}/hog bs=1M count=300 conv=fsync 2>/dev/null; done')):
        busy = hog and sp.Popen(['sh', '-c', hog], start_new_session=True)
        times = []
        for n in range(16):
            Near.hears = SENTENCES[n % 4][1]
            at = len(log())
            got = sentence(clips[n % 4])
            if got:
                times.append(got)
                told = until('told', at, is_said)['at']
                trace = [l.split(' ', 2)[1:] for l in (LAB / 'companion.log').read_text().split('\n') if l.startswith('TRACE') and 'say:' in l]
                print('WAY', name, got['agent'], 'ms:', *(f'{what[5:]} {int(t) - told};' for t, what in trace if 0 <= int(t) - told < got['agent'] + 60),
                      'model asked', *(round(t - told) for t in Model.asked if 0 < t - told < got['agent'] + 60), flush=True)
        parts(name, times)
        if busy:
            os.killpg(busy.pid, 9)


def held():
    """The talk key: she listens for as long as it is down, and a short press opens nothing."""
    global fox
    fox.kill(); fox.wait()
    Near.paced, since = False, len(log())
    fox = companion()
    wait(lambda: seen()[-1]['pick'] and seen()[-1]['mood'] == 'Resting' and seen()[-1]['name'])
    time.sleep(2)
    mine = seen()[-1]['pick']
    key = lambda what: sp.run([LAB / 'rig-companion', 'talk', what], env=env, check=True)
    said = lambda at: [said_by(e)[1] for e in log()[at:] if e['what'] == 'told' and is_said(e)]
    closed = lambda at: bool(until('microphone', at, lambda e: e['more'] == 'closed', 8))

    def hold(path, more=.4, seconds=None):
        at = len(log())
        key('down')
        until('microphone', at, lambda e: e['more'] == 'open')
        play(path)
        if seconds is None:
            until('last sound', at); time.sleep(more)
        else:
            time.sleep(seconds)
        key('up')
        return at

    at, before = len(log()), len(persons(mine))
    key('down'); time.sleep(.1); key('up')
    check('a short press closes the microphone again', closed(at))
    time.sleep(3)
    check('and sends nothing', said(at) == [] and len(persons(mine)) == before, log()[at:])
    check('and she says that one holds it', 'Hold ' in (seen()[-1]['said'] or ''), seen()[-1])

    at = hold(clips[0])
    check('let go of, it closes', closed(at))
    until('told', at, is_said)
    check('a held sentence arrives', 'build' in ' '.join(said(at)).lower() and len(said(at)) == 1, said(at))
    until('speaker', at, lambda e: e['more'] == 'sounds')

    # Over a sentence of hers: she is silent at once.
    two = len(log())
    key('down')
    check('she is silent as he holds it', bool(until('speaker', two, lambda e: e['more'] in ('silent', 'pauses'), 2)))
    until('microphone', two, lambda e: e['more'] == 'open')
    play(clips[3]); until('last sound', two); time.sleep(.4); key('up')
    until('told', two, is_said)
    check('and hears what he says over her', 'tests' in ' '.join(said(two)).lower(), said(two))
    until('speaker', two, lambda e: e['more'] == 'sounds'); time.sleep(8)

    # A pause of 3 s in the middle.
    long = voice / 'long.wav'
    with wave.open(str(long), 'wb') as out:
        out.setparams((1, 2, 24000, 0, 'NONE', ''))
        for n, clip in enumerate((clips[2], clips[3])):
            out.writeframes(bytes(24000 * 2 * 3) if n else b'')
            out.writeframes(wave.open(str(clip)).readframes(1 << 30))
    at = hold(long)
    until('told', at, is_said, 40); time.sleep(2)
    heard = ' '.join(said(at)).lower()
    check('with a long pause in it, it is one message', len(said(at)) == 1 and 'session' in heard and 'tests' in heard, said(at))
    time.sleep(8)

    # Twice in a row.
    at, before = len(log()), len(persons(mine))
    hold(clips[2], .3); hold(clips[3], .3)
    wait(lambda: len(said(at)) == 2, 30)
    check('two quick ones both arrive, in order', 'session' in said(at)[0].lower() and 'tests' in said(at)[1].lower(), said(at))
    check('each once', wait(lambda: len(persons(mine)) == before + 2, 15) and True, persons(mine)[before:])
    time.sleep(10)

    # Its release never comes.
    at = len(log())
    key('down'); until('microphone', at, lambda e: e['more'] == 'open')
    play(clips[0])
    check('a lost release: after a while she stops listening', bool(until('microphone', at, lambda e: e['more'] == 'closed', 35)))
    until('told', at, is_said)
    check('what he said is sent all the same', len(said(at)) == 1, said(at))
    check('and she says so', wait(lambda: any('stopped listening' in (s['said'] or '') for s in seen()[-8:]), 5) and True, seen()[-4:])
    time.sleep(6)


def quits():
    """Asked to, as at the end of a desktop session, she goes."""
    wait(seen)
    time.sleep(5)
    asked = time.monotonic()
    fox.terminate()
    try:
        code = fox.wait(10)
        check('asked to quit, she does', code == 0, code)
        print(f'QUIT after {time.monotonic() - asked:.2f} s, code {code}')
    except sp.TimeoutExpired:
        check('asked to quit, she does', False, 'still there after 10 s')
        fox.kill()


def goes_on():
    """With headphones she is silent as soon as the person speaks again, and stays so."""
    global fox
    fox.kill(); fox.wait()
    settings = a.home / 'settings.toml'
    settings.write_text(settings.read_text().replace('provider = "pipeline"', 'provider = "pipeline"\necho_cancel = true'))
    Near.paced, since = True, len(log())
    fox = companion(VOICE_HEADPHONES='1')
    wait(lambda: seen()[-1]['pick'] and seen()[-1]['mood'] == 'Resting' and seen()[-1]['name'])
    time.sleep(2)
    does('key f9')
    until('warm', since)
    Near.hears = SENTENCES[0][1]
    at = play(clips[0])
    check('she answers', bool(until('speaker', at, lambda e: e['more'] == 'sounds')))
    time.sleep(.6)
    Near.hears = SENTENCES[1][1]
    at = play(clips[1])
    begins = until('cut', at, lambda e: e['more'] == 'Begins')
    stops = until('speaker', at, lambda e: e['more'] == 'pauses')
    check('she is silent as he goes on', begins and stops and stops['at'] - begins['at'] < 200, (begins, stops))
    told = until('told', at, is_said)
    check('what he said arrives', told and said_by(told)[1] == SENTENCES[1][1], told)
    between = [e for e in log()[at:] if stops and told and stops['at'] < e['at'] < told['at']]
    check('and until then she stays silent', not any(e['what'] == 'speaker' and e['more'] in ('goes on', 'sounds') for e in between), between)
    # What of the first answer was not spoken yet is not spoken later.
    time.sleep(12)
    spoken = [e['more'] for e in log()[at:] if e['what'] == 'sentence']
    check('then the second answer alone', len(spoken) == 3, spoken)

    # He goes on while the agent still thinks about the first part.
    mine, (first, second) = seen()[-1]['pick'], (SENTENCES[2][1], SENTENCES[3][1])
    hold = scripted.pauses[first] = threading.Event()
    before, asked = len(persons(mine)), len(scripted.requests)
    Near.hears, at = first, play(clips[2])
    until('told', at, is_said)
    wait(lambda: any(turns[-1] == first for turns in scripted.requests[asked:]), 20)
    Near.hears, at = second, play(clips[3])
    until('told', at, is_said)
    time.sleep(12)
    hold.set(); del scripted.pauses[first]
    last = scripted.requests[-1]
    check('the agent reads both parts together', ' '.join(last).endswith(f'{first} {second}'), last[-3:])
    check('each part is there once', persons(mine)[before:] == [first, second], persons(mine)[before:])
    spoken = [e['more'] for e in log()[at:] if e['what'] == 'sentence']
    check('one answer is spoken to both', len(spoken) == 3, spoken)
    shown = [s['said'] for s in seen()[-12:] if s['said'] and ('no answer yet' in s['said'] or 'not known' in s['said'])]
    check('and she does not wait for the first', not shown, shown)
    does('key f9')
    time.sleep(1)


def brisk():
    """At the speed he likes, whether there is silence before the rest of an answer. What the
    services take is as at speed 1, so the real ones have a little more time than here."""
    global fox
    fox.kill(); fox.wait()
    settings = a.home / 'settings.toml'
    settings.write_text(settings.read_text().replace('\necho_cancel = true', '').replace('voice = "af_heart"', 'voice = "af_bella"\nspeed = 1.35'))
    Near.paced, since, times = False, len(log()), []
    fox = companion()
    wait(lambda: seen()[-1]['pick'] and seen()[-1]['mood'] == 'Resting' and seen()[-1]['name'])
    time.sleep(2)
    from_here = (voice / 'spoken.pcm').stat().st_size
    does('key f9')
    until('warm', since)
    for n in range(6):
        Near.hears = SENTENCES[n][1]
        got = sentence(clips[n])
        if n == 0:
            answer = (voice / 'spoken.pcm').read_bytes()[from_here:]
            with wave.open('target/answer-1.35.wav', 'wb') as out:
                out.setparams((1, 2, 48000, 0, 'NONE', ''))
                out.writeframes(answer)
            Near.paced = True
        elif got:
            times.append(got)
    parts('SPEED 1.35', times)
    check('each of the five is answered', len(times) == 5)
    check('no silence inside an answer at 1.35', times and not any(t['gap'] for t in times), [t['gap'] for t in times])
    does('key f9')
    time.sleep(1)


def scenario():
    for name in ('one', 'two'):
        a.work.joinpath(name).mkdir()
        op = {'Start': dict(id=name, folder=name, resume=None, model=None)}
        assert a.ask({'call': dict(node='local', session='', agent='', op=op)}) == 'Starting'
    sessions = lambda: a.ask({'call': dict(node='local', session='', agent='', op='Sessions')}).get('Sessions', [])
    wait(lambda: len(sessions()) == 2, 600)
    targets = [dict(node='local', session=s['id'], agent=s['agents'][0]['agent'])
               for s in sorted(sessions(), key=lambda s: s['start'])]
    other, mine = targets
    pick(mine)
    until_seen = lambda holds, n=30: wait(lambda: any(holds(s) for s in seen()[-4:]), n)
    until_seen(lambda s: s['pick'] == mine, 60)
    time.sleep(1)
    if 'LATE' in os.environ:
        return late()
    check('at rest the microphone is closed', not [e for e in log() if e['what'] == 'microphone'])

    does('key f9')
    check('the key opens it', bool(until('microphone', 0, lambda e: e['more'] == 'open')))
    until_seen(lambda s: s['mood'] == 'Listening')
    print('she shows', seen()[-1])
    check('she shows that she listens, and for whom', (seen()[-1]['said'] or '').startswith('To '), seen()[-1])
    sp.run(['grim', '-s', '2', '-g', '620,440 660x280', str(LAB / 'listening.png')])
    time.sleep(1)
    times, expected = [], []
    for n, (who, text) in enumerate(SENTENCES if SPEEDS else SENTENCES[:4]):
        got = sentence(clips[n])
        check(f'heard and answered aloud: {text}', bool(got))
        if got:
            expected.append(got['text'])
            print('TIMES', json.dumps(got), flush=True)
            check('as one sentence', got['said'] == 1, got)
            times.append(got)
    check('each is there once, in this order', persons(mine) == expected, persons(mine), expected)
    check('and nowhere else', persons(other) == [], persons(other))
    pcm = (voice / 'spoken.pcm').read_bytes()
    with wave.open(str(voice / 'spoken.wav'), 'wb') as out:
        out.setparams((1, 2, 48000, 0, 'NONE', '')); out.writeframes(pcm[:48000 * 2 * 20])
    spoken = transcribe(voice / 'spoken.wav')
    print('what came from the speaker:', spoken)
    check('the answer was spoken', all(w in spoken.lower() for w in ('server is done', 'tests pass', 'publish')), spoken)
    parts('THIS RUNNER', times)

    # A person who pauses in the middle.
    before = len(persons(mine))
    at = play(LAB / 'jfk.wav')
    until('last sound', at); until('told', at, is_said)
    time.sleep(6)
    wait(lambda: not any(e for e in log()[-1:] if e['what'] == 'sentence'), 20)
    time.sleep(6)
    pieces = [said_by(e)[1] for e in log()[at:] if e['what'] == 'told' and is_said(e)]
    print('the same recording, as a whole:', transcribe(LAB / 'jfk.wav'))
    print('A RECORDING WITH PAUSES came in', len(pieces), 'pieces:', pieces)
    check('its pieces are there once', persons(mine)[before:] == pieces, persons(mine)[before:])

    # Another agent is picked before the sentence is written down.
    before, at = persons(mine), play(clips[0])
    until('last sound', at); pick(other)
    check('turning away closes it', bool(until('microphone', at, lambda e: e['more'] == 'closed')))
    wait(lambda: len(persons(mine)) == len(before) + 1, 20)
    time.sleep(4)
    check('the sentence went to whom it was begun for', persons(other) == [], persons(other))
    check('and its late answer is not spoken', not [e for e in log()[at:] if e['what'] == 'sentence'], log()[at:])
    play(clips[1]); time.sleep(3)
    check('a closed microphone hears nothing', len(persons(mine)) == len(before) + 1 and persons(other) == [])
    (voice / 'play').unlink()
    does('key f9'); at = len(log())
    wait(lambda: seen()[-1]['mood'] == 'Listening')
    does('key f9')
    check('the key closes it', bool(until('microphone', at - 1, lambda e: e['more'] == 'closed')))
    wait(lambda: seen()[-1]['mood'] != 'Listening')
    Near.made['Yes.', False] = Near.made['Yes.', True] = bytes(4800)
    by_hand()
    held()
    goes_on()
    if SPEEDS:
        for look in (480, 240):
            paced(look)
        brisk()
    quits()


SENTENCES = [('am_michael', 'Is the build on the server done?'),
             ('bf_emma', 'Please look at the log file and tell me what went wrong.'),
             ('am_adam', 'Stop the old session.'),
             ('af_bella', 'How many tests failed last night?'),
             ('bm_george', 'Open the settings and turn off the second plugin.'),
             ('af_nicole', 'What did you change in the last commit?'),
             ('am_michael', 'Write a short summary of this page for me.'),
             ('bf_emma', 'Can you run it again on the laptop?'),
             ('am_adam', 'I think the problem is in the network code.'),
             ('af_bella', 'Thank you, that is enough for today.')]
clips = [speak(text, who, voice / f'clip{n}.wav') for n, (who, text) in enumerate(SENTENCES)]
print('warm:', transcribe(clips[0]))
near = ThreadingHTTPServer(('127.0.0.1', 18081), Near)
threading.Thread(target=near.serve_forever, daemon=True).start()
server = ThreadingHTTPServer(('127.0.0.1', 11434), Model)
threading.Thread(target=server.serve_forever, daemon=True).start()
a = Machine('alpha')
with open(a.home / 'settings.toml', 'a') as out:
    out.write(f'''[voice]
provider = "pipeline"
[voice.stt]
base_url = "{NEAR}"
model = "{STT}"
[voice.tts]
base_url = "{NEAR}"
model = "{TTS}"
voice = "af_heart"
''')
a.start()
env = {**a.env, 'COMPANION_LOG': str(LAB / 'seen'), 'VOICE_TRIAL': str(voice), 'RUST_BACKTRACE': '1',
       'SWAYSOCK': os.environ['SWAYSOCK']}
out = open(LAB / 'companion.log', 'w')


def companion(**more):
    return sp.Popen([LAB / 'rig-companion'], env={**env, **more}, stdin=sp.DEVNULL, stdout=out, stderr=out)


fox = companion()
hand = sp.Popen([LAB / 'rig-companion', 'hand'], env=env, text=True, stdin=sp.PIPE, stdout=sp.PIPE)
sp.run(['swaymsg', 'bindsym', 'F9', 'exec', f'env RIG_HOME={a.home} {LAB}/rig-companion talk'], check=True)
try:
    quits() if 'QUIT' in os.environ else scenario()
finally:
    fox.terminate(); hand.terminate(); a.proc.terminate(); a.proc.wait(5)
print('FAILED', failed, 'of', len(checked))
raise SystemExit(bool(failed))
