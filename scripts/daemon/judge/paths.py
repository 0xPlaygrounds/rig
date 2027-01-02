"""Five paths against the generated plugin project, trial microphone and a loopback model."""
import json
import os
import subprocess as sp
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import model
from lab import LAB, Machine, wait
from playwright.sync_api import sync_playwright, expect

clips = Path('crates/rig-cassette/fixtures/clips')
voice = LAB/'voice'
spoken = 'My name is Sam Rivera.'
answers = []
release = threading.Event()


class Words(model.Model):
    def respond(self, body, stream=False):
        if not stream or model.requests[-1][-1] != 'cedar':
            return super().respond(body, stream)
        self.send_response(200)
        self.send_header('Content-Type','text/event-stream')
        self.end_headers()
        for word in ['Growing',' taller.']:
            choice = body['choices'][0]
            choice['delta']['content'] = word
            choice['finish_reason'] = None if word == 'Growing' else 'stop'
            self.wfile.write(f'data: {json.dumps(body)}\n\n'.encode())
            self.wfile.flush()
            if word == 'Growing': release.wait(20)
        self.wfile.write(b'data: [DONE]\n\n')


class Speech(BaseHTTPRequestHandler):
    def do_POST(self):
        data = self.rfile.read(int(self.headers['Content-Length']))
        if self.path.endswith('/speech'):
            answers.append(json.loads(data)['input'])
            with wave.open(str(clips/'uh_huh.wav')) as source:
                body = source.readframes(source.getnframes())
            mime = 'audio/pcm'
        else:
            assert self.path.endswith('/transcriptions') and b'RIFF' in data
            body = json.dumps({'text':spoken}).encode()
            mime = 'application/json'
        self.send_response(200)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def trial():
    voice.mkdir()
    for port,handler in [(11434,Words),(18081,Speech)]:
        server = ThreadingHTTPServer(('127.0.0.1',port),handler)
        threading.Thread(target=server.serve_forever,daemon=True).start()
    a = Machine('alpha')
    settings = a.home/'settings.toml'
    settings.write_text(settings.read_text()+'''
[retry]
max_retries=7
[voice]
provider="pipeline"
[voice.stt]
base_url="http://127.0.0.1:18081/v1"
model="trial"
[voice.tts]
base_url="http://127.0.0.1:18081/v1"
model="trial"
voice="af_heart"
''')
    a.start()
    def ask(op,**target):
        return a.ask({'call':dict(dict(node='local',session='',agent=''),**target,op=op)})
    (a.work/'grove').mkdir()
    assert ask({'Start':dict(id='trial',folder='grove',resume=None)}) == 'Starting'
    first = wait(lambda: ask('Sessions').get('Sessions'),350)[0]
    target = dict(node='local',session=first['id'],agent=first['agents'][0]['agent'])
    def rows():
        return ask({'Read':{'after':None}},**target)['Snapshot']['rows']
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page()
        page.set_default_timeout(14000)
        page.goto(Path(a.ask({'open':'current'})).as_uri(),wait_until='commit')
        frame = page.frame_locator('iframe.shown')
        box = frame.locator('#composer textarea:visible')
        def key(k):
            box.press('Control+b')
            expect(frame.locator('#commands')).to_be_visible()
            page.keyboard.press(k)
        log = frame.locator('#log')
        box.click()
        page.keyboard.type('cedar')
        page.keyboard.press('Enter')
        expect(log).to_contain_text('Growing',timeout=16000)
        assert not release.is_set() and 'taller' not in log.inner_text()
        receipt = next(r for r in rows() if r['kind']=='user')
        assert receipt['text']=='cedar' and receipt.get('sent'), receipt
        release.set()
        expect(log).to_contain_text('Growing taller.')
        print('PASS key, receipt and word before stream end')
        record = dict(received=receipt['text'],partial='Growing',answer='Growing taller.')
        key('t')
        frame.get_by_label('New agent name').fill('Sprout')
        frame.get_by_label('Working directory').press('Enter')
        selected = frame.locator('#agents [aria-current=true]')
        expect(selected).to_contain_text('Sprout',timeout=15000)
        key('x')
        expect(frame.locator('#agents button')).to_have_count(1,timeout=14000)
        expect(log).to_contain_text('Growing taller.')
        record['after_close'] = [r['agent']==target['agent'] for r in ask('Sessions')['Sessions'][0]['agents']]
        assert record['after_close']==[True]
        print('PASS close')
        box.press('/')
        frame.locator('#paths:visible').wait_for()
        page.keyboard.type('settings')
        page.keyboard.press('Enter')
        form = frame.locator('.panel.settings')
        search = form.get_by_label('Search',exact=True)
        search.fill('retry.max_retries')
        field = form.locator('.number input')
        expect(field).to_have_value('7')
        settings.write_text(settings.read_text().replace('max_retries=7','max_retries=6'))
        expect(field).to_have_value('6',timeout=8000)
        record['setting'] = ['7',field.input_value()]
        print('PASS changed setting')
        form.get_by_title('Close',exact=True).click()
        a.ask({'set_pick':dict(revision=a.ask({'pick':True})['revision'],target=target)})
        env = dict(a.env,SWAYSOCK=os.environ['SWAYSOCK'],COMPANION_LOG=str(LAB/'seen'),
                   VOICE_TRIAL=str(voice),VOICE_HEADPHONES='1')
        binary = LAB/'rig-companion'
        fox = sp.Popen([binary],env=env)
        try:
            wait(lambda: (LAB/'seen').exists() and target['agent'] in (LAB/'seen').read_text(),30)
            wait(lambda: '"appears":true' in (LAB/'seen').read_text(),30)
            page.wait_for_timeout(1000)
            sp.run([binary,'talk'],env=env,check=True)
            wait(lambda: (voice/'log').exists() and 'microphone' in (voice/'log').read_text(),15)
            (voice/'play').write_text(str((clips/'name_sam_rivera.wav').resolve()))
            expect(log).to_contain_text('Answered '+spoken,timeout=24000)
            wait(lambda: (voice/'spoken.pcm').exists() and (voice/'spoken.pcm').stat().st_size>0,10)
            record['said'] = [r['text'] for r in rows() if r['kind']=='user']
            record['speech'] = answers
            record['model'] = model.requests
            assert record['said']==['cedar',spoken] and model.requests==[['cedar'],['cedar',spoken]]
            assert spoken in ' '.join(answers)
            print('PASS trial microphone through local speech, model, page and speaker',record)
            Path(os.environ['RECORD']).write_text(json.dumps(record,indent=2)+'\n')
        finally:
            print((LAB/'seen').read_text()[-560:])
            fox.terminate()
            if (voice/'log').exists(): print((voice/'log').read_text()[-740:])


trial()
