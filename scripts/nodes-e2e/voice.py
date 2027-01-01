"""Two held Rigs, one timed silent microphone and two local speech endpoints."""

from contextlib import ExitStack, closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import shutil
import subprocess as sp
from threading import Event, Thread
import time

from driver import Driver, ROOT, connected, log, pair, until
from firefox import Tab
from lifecycle import requests, start_model


class Speech(BaseHTTPRequestHandler):
    def do_POST(self):
        data = self.rfile.read(int(self.headers['Content-Length']))
        if self.path == '/v1/audio/transcriptions':
            if b'RIFF' not in data:
                return self.send_error(400, 'expected a WAV recording')
            text = self.server.words
            log('recording', text, len(data), 'bytes including form')
            self.server.recorded.set()
            if not self.server.release.wait(30):
                return self.send_error(504)
            body = json.dumps({'text': text}).encode()
            kind = 'application/json'
        elif self.path == '/v1/audio/speech':
            text = json.loads(data)['input']
            log('speech:', text)
            self.server.spoken.append(text)
            body = bytes(4800)
            kind = 'audio/pcm'
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def sound(stack, machine, url):
    home = machine.home.parent
    runtime = home / 'runtime'
    runtime.mkdir(mode=0o700)
    machine.env.update(XDG_RUNTIME_DIR=str(runtime), PULSE_SINK='rig', PULSE_SOURCE='rig.monitor')
    sp.run(['pulseaudio', '--start', '--exit-idle-time=-1'], env=machine.env, check=True)
    stack.callback(sp.run, ['pulseaudio', '--kill'], env=machine.env)
    sp.run(['pactl', 'load-module', 'module-null-sink', 'sink_name=rig'],
           env=machine.env, check=True, stdout=sp.DEVNULL)
    # Give the monitor a running, low-latency clock before opening the microphone.
    silence = stack.enter_context(sp.Popen(
        ['pacat', '--playback', '--raw', '--latency-msec=30', '--device=rig', '/dev/zero'],
        env=machine.env, stdout=sp.DEVNULL))
    stack.callback(silence.terminate)
    (home / '.asoundrc').write_text('pcm.!default pulse\nctl.!default pulse\n')
    plugin = machine.home / 'plugins/rig-voice'
    shutil.copytree(ROOT / 'plugins/rig-voice', plugin, ignore=shutil.ignore_patterns('target', 'Cargo.lock'))
    with (machine.home / 'settings.toml').open('a') as settings:
        settings.write(f'''
[[plugins.extra]]
crate = "rig-voice"
plugin = "rig_voice::VoicePlugin"
path = "{plugin}"
[voice]
provider = "pipeline"
[voice.stt]
base_url = "{url}"
model = "test"
[voice.tts]
base_url = "{url}"
model = "test"
voice = "test"
''')


def record(screen, speech, text, hold=False):
    speech.words = text
    speech.recorded.clear()
    speech.release.clear()
    if not hold:
        speech.release.set()
    tap(screen)
    assert speech.recorded.wait(10), 'no recording reached the transcription endpoint'


def tap(screen):
    screen.type('/voice')
    screen.expect('● rec', 10)
    time.sleep(4)
    sources = sp.check_output(['pactl', 'list', 'short', 'sources'], env=screen.machine.env, text=True)
    log('microphone while recording:', sources.strip())
    screen.type('/voice')


def main(stack):
    speech = stack.enter_context(ThreadingHTTPServer(('127.0.0.1', 0), Speech))
    speech.spoken = []
    speech.release, speech.recorded = Event(), Event()
    Thread(target=speech.serve_forever, daemon=True).start()
    stack.callback(speech.shutdown)
    models = [start_model(stack, port) for port in (11438, 11439)]
    driver = stack.enter_context(closing(Driver()))
    a, b = [driver.machine(name, model) for name, model in zip(('alpha', 'bravo'), models)]
    sound(stack, a, f'http://127.0.0.1:{speech.server_port}/v1')
    a.build_plugins()
    screen = a.start()
    server = b.start()
    pair(a, b)
    tab = Tab(a)
    stack.callback(tab.detach)
    try:
        tab.talk(b)
        record(screen, speech, 'SpokenFirst')
        server.expect('FAKE-MODEL turns: SpokenFirst')
        until('spoken reply', lambda: 'SpokenFirst' in ' '.join(speech.spoken))
        assert ' '.join(speech.spoken).count('SpokenFirst') == 1
        log('PASS voice reached the selected remote agent and its answer reached speech')
        record(screen, speech, 'SpokenSecond', hold=True)
        tab.talk(a)
        speech.release.set()
        server.expect(r'FAKE-MODEL turns: SpokenFirst \| SpokenSecond')
        time.sleep(2)
        assert 'SpokenSecond' not in ' '.join(speech.spoken)
        log('PASS changing agents during transcription kept the recipient and silenced the old reply')
        tab.talk(b)
        driver.cut(True)
        until('disconnected notice', lambda: 'reconnecting' in tab.text())
        record(screen, speech, 'NeverSent')
        screen.expect('not sent')
        driver.cut(False)
        connected(a, b)
        until('answer history after heal', lambda: 'reconnecting' not in tab.text()
              and 'SpokenSecond' in tab.text())
        time.sleep(3)
        assert 'NeverSent' not in tab.text() and not requests(11438)
        assert [q['chat'] for q in requests(11439) if 'chat' in q] == [
            ['SpokenFirst'], ['SpokenFirst', 'SpokenSecond']]
        assert ' '.join(speech.spoken).count('SpokenFirst') == 1
        log('PASS speech refused while disconnected did not start work on reconnect')
    finally:
        speech.release.set()
        log('last terminal:', screen.text().strip()[-2000:])
        log('last Firefox:', tab.text())


if __name__ == '__main__':
    with ExitStack() as stack:
        main(stack)
