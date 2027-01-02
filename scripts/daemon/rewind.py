"""The terminal's two-turn Alt+Up trial in the window, with and without Forks."""
import json
import subprocess as sp
from pathlib import Path
from playwright.sync_api import expect, sync_playwright
from lab import Machine, pair, running, wait
from model import requests, serve


def trial(machine, browser, forks):
    args = [] if machine is a else ['--node', 'bravo']

    def run(*words, body=None):
        return json.loads(sp.check_output([a.env['CROSS_RIG'], 'node', 'json', *args, *words],
                                         input=json.dumps(body), env=a.env, text=True, timeout=20))

    token = run('start', 'demo')['start']
    session = wait(lambda: next((s for s in run('list') if s['start'] == token), None), 450)['id']
    page = browser.new_page()
    try:
        assert run('call', session, body={'op':'writing'})['ok']['rewind'] == forks
        page.goto(Path(a.ask({'open':'current'})).as_uri(), wait_until='commit')
        frame = page.frame_locator('iframe.shown')
        names = frame.locator(f'#agents button:visible:not([data-state="Unknown"]):not(.old)[title^="{machine.name} /"]')
        names.first.click(timeout=20000)
        line = frame.locator('#line textarea:visible')
        chat = frame.locator('.chat:visible')
        selected = chat.locator('[aria-current=true]')
        for question in ('first question', 'second question'):
            line.fill(question)
            line.press('Enter')
            expect(chat).to_contain_text('Answered ' + question, timeout=15000)
        line.press('Alt+ArrowUp')
        expect(selected).to_contain_text('Answered second question')
        line.press('Alt+ArrowUp')
        expect(selected).to_have_text('second question')
        line.press('Alt+ArrowDown')
        expect(selected).to_contain_text('Answered second question')
        line.press('Escape')
        expect(selected).to_have_count(0)
        line.fill('x')
        line.press('Alt+ArrowUp')
        page.keyboard.down('Alt')
        line.press('ArrowUp')
        page.keyboard.down('Enter')
        page.keyboard.up('Alt')
        page.wait_for_timeout(540)
        page.keyboard.down('Enter')
        page.keyboard.up('Enter')
        if forks:
            expect(line).to_have_value('second question', timeout=15000)
            expect(chat).to_contain_text('Answered first question')
            expect(chat).not_to_contain_text('second question')
            line.fill('continued')
            line.press('Enter')
            expect(chat).to_contain_text('Answered continued', timeout=15000)
            assert requests[-1] == ['first question', 'continued'], requests[-1]
            expect(names).to_have_count(2)
            names.locator('xpath=self::*[@aria-current="false"]').click()
            expect(line).to_have_value('x')
            expect(chat).to_contain_text('Answered second question')
        else:
            expect(frame.locator('#notices')).to_contain_text('Nothing was sent')
            page.wait_for_timeout(1000)
            assert requests[-1] == ['first question', 'second question'], requests[-1]
            expect(line).to_have_value('x')
            expect(selected).to_have_count(0)
            line.press('Enter')
            expect(chat).to_contain_text('Answered x', timeout=15000)
            assert requests[-1] == ['first question', 'second question', 'x'], requests[-1]
            expect(names).to_have_count(1)
            assert 'error' in run('call', session, body={'op':'rewind', 'message':'m0'})
        print('PASS', machine.name, browser.browser_type.name, 'Forks', forks, flush=True)
    except Exception:
        print(frame.locator('body').inner_text()[-1000:], flush=True)
        raise
    finally:
        page.close()
        run('stop', session, '--yes')
        wait(lambda: not run('list'))


serve()
a, b = Machine('alpha'), Machine('bravo')
settings = b.home/'settings.toml'
settings.write_text(settings.read_text().replace('enable = [', 'enable = ["rig_basics::sessions::forks::ForksPlugin", '))
for owner in (a, b):
    (owner.work/'demo').mkdir()
with running(a, b):
    pair(a, b)
    with sync_playwright() as play:
        for engine in (play.chromium, play.firefox):
            browser = engine.launch()
            trial(a, browser, False)
            trial(b, browser, True)
            browser.close()
