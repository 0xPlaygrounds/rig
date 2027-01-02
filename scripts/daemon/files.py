"""Paste, drop and pick files in the sandbox, through local and paired owners."""
from pathlib import Path
import base64
from playwright.sync_api import sync_playwright, expect
from lab import Machine, pair, wait
import model


def check(browser, machine, name, touch=False):
    page = browser.new_page(has_touch=touch)
    page.set_default_timeout(6000)
    page.on('pageerror', lambda e: print('PAGE ERROR', e))
    page.goto(Path(machine.ask({'open': 'current'})).as_uri(), wait_until='commit')
    frame = page.frame_locator('iframe.shown')
    frame.locator('#agents button').filter(has_text=name).first.click(timeout=20000)
    box = frame.locator('textarea:visible')
    name += ' ' + browser.browser_type.name
    def pick(data):
        with page.expect_file_chooser() as chooser:
            frame.get_by_role('button', name='Attach files').click()
        chooser.value.set_files(data)
    if touch:
        pick(dict(name='tap.txt', mimeType='text/plain', buffer=('tap ' + name).encode()))
        expect(frame.locator('#attached button.ready')).to_have_count(1)
        expect(box).to_have_value('')
        frame.locator('#send').tap()
        expect(frame.locator('#attached button')).to_have_count(0)
        wait(lambda: any('tap ' + name in turns[-1] for turns in model.requests))
        page.close()
        return
    box.fill('Read these ' + name)
    pick(dict(name='picked.txt', mimeType='text/plain', buffer=b'x' * 70000 + b' END PICK'))
    box.evaluate('''n => {
        for (const [type, name] of [['drop', 'dropped'], ['paste', 'pasted']]) {
            const data = new DataTransfer()
            data.items.add(new File([name + ' data'], name + '.txt', {type: 'text/plain'}))
            const event = new Event(type, {bubbles:true, cancelable:true})
            Object.defineProperty(event, type === 'drop' ? 'dataTransfer' : 'clipboardData', {value: data})
            n.dispatchEvent(event)
        }
    }''')
    png = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII=')
    pick(dict(name='dot.png', mimeType='image/png', buffer=png))
    try:
        expect(frame.locator('#attached button.ready')).to_have_count(4, timeout=6000)
    except Exception:
        print('Attached:', frame.locator('#attached').inner_text())
        raise
    box.press('Enter')
    expect(frame.locator('#attached button')).to_have_count(0)
    for label in ['picked', 'dropped', 'pasted']:
        expect(frame.locator('.chat:not([hidden]) .thought').filter(has_text=label + '.txt').last).to_be_visible(timeout=15000)
    preview = frame.locator('.chat:not([hidden]) .thought').filter(has_text='[image]')
    if preview.count():
        preview.last.scroll_into_view_if_needed()
    image = frame.locator('.chat:not([hidden]) .thought img').last
    try:
        expect(image).to_be_visible(timeout=7000)
        expect(image).to_have_js_property('naturalWidth', 1)
    except Exception:
        print('NOTICES', frame.locator('.chat:not([hidden]) .thought').all_text_contents()[-8:])
        raise
    wait(lambda: any('Read these ' + name in turns[-1] and 'END PICK' in turns[-1]
                     and 'dropped data' in turns[-1] and 'pasted data' in turns[-1] for turns in model.requests))
    pick(dict(name='alone.txt', mimeType='text/plain', buffer=('alone ' + name).encode()))
    page.keyboard.press('F9')
    bar = frame.locator('#confirmation')
    expect(bar).to_contain_text('was not sent')
    bar.get_by_role('button', name='All right').click()
    expect(frame.locator('#attached button.ready')).to_have_count(1)
    box.press('Enter')
    expect(frame.locator('#attached button')).to_have_count(0)
    wait(lambda: any('alone ' + name in turns[-1] for turns in model.requests))
    expect(frame.locator('.chat:not([hidden]) .thought').filter(has_text='alone.txt').last).to_be_visible()
    page.close()


model.serve()
a, b = Machine('alpha'), Machine('bravo')
a.start()
b.start()
try:
    pair(a, b)
    peer = a.ask({'status': True})['peers'][0][0]
    failures = []
    for machine, node in [(a, 'local'), (b, peer)]:
        name = machine.name + '-files'
        (machine.work/name).mkdir()
        def ask(op):
            return a.ask({'call': dict(node=node, session='', agent='', op=op)})
        wait(lambda: ask('Sessions') == {'Sessions': []})
        assert ask({'Start': dict(id=name, folder=name, resume=None, model='ollama/gemma3')}) == 'Starting'
        wait(lambda: ask('Sessions').get('Sessions'), 450)
        with sync_playwright() as pw:
            for engine in [pw.firefox, pw.chromium]:
                with engine.launch() as browser:
                    try:
                        check(browser, a, name)
                        check(browser, a, name, touch=True)
                        print('PASS', machine.name, engine.name, 'including touch Send')
                    except Exception as error:
                        failures.append((machine.name, engine.name, repr(error)))
    assert not failures, failures
finally:
    for machine in (a, b):
        machine.proc.terminate()
        machine.proc.wait(5)
