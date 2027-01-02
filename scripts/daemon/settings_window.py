"""Change the selected session's settings through the live page on both machines."""
from pathlib import Path
from playwright.sync_api import sync_playwright, expect
from lab import Machine, pair, wait
from model import serve
import tomllib


def check(browser, owner, folder):
    page = browser.new_page(viewport={'width': 1000, 'height': 560})
    page.goto(Path(a.ask({'open': 'current'})).as_uri(), wait_until='commit')
    frame = page.frame_locator('iframe.shown')
    frame.locator('#agents button').filter(has_text=folder).first.click(timeout=15000)
    frame.locator('#line textarea:visible').focus()
    key = page.keyboard.press
    key('/')
    page.keyboard.type('settings')
    frame.locator('#paths > div').first.wait_for()
    key('Enter')
    form = frame.locator('.panel.settings')
    expect(form).to_be_visible()
    key('/')
    page.keyboard.type('retry.max_retries')
    field = form.locator('.number input')
    path = owner.home/'settings.toml'
    baseline = path.read_text()
    expect(field).to_have_value('7')
    path.write_text(baseline.replace('max_retries=7', 'max_retries=6'))
    expect(field).to_have_value('6')
    print('PASS read external edit', owner.name, flush=True)
    key('Enter')
    page.keyboard.type('5')
    key('Enter')
    undo = form.get_by_role('button', name='Undo', exact=True)
    expect(undo).to_be_enabled()
    assert tomllib.loads(path.read_text())['retry']['max_retries'] == 5, form.locator('.why').all_text_contents()
    assert '# keep' in path.read_text() and 'SECRET_CANARY' in path.read_text()
    form.locator('summary').click()
    expect(form.locator('.history p').first).to_contain_text('retry.max_retries')
    assert 'SECRET_CANARY' not in form.inner_text()
    undo.click()
    expect(field).to_have_value('6')
    expect(form.locator('.history p').first).to_contain_text('Undid')
    assert tomllib.loads(path.read_text())['retry']['max_retries'] == 6
    key('Backspace')
    expect(field).to_have_value('4')
    assert 'max_retries' not in tomllib.loads(path.read_text()).get('retry', {})
    key('Escape')
    key('Escape')
    expect(form).to_have_count(0)
    expect(frame.locator('textarea:visible')).to_be_focused()
    page.close()


serve()
a, b = Machine('alpha'), Machine('bravo')
for machine in (a,b):
    with (machine.home/'settings.toml').open('a') as settings:
        settings.write("\n# keep\n[unknown]\nkey='SECRET_CANARY'\n[retry]\nmax_retries=7\n")
    machine.start()
try:
    pair(a,b)
    peer = a.ask({'status':True})['peers'][0][0]
    failures = []
    for machine, node in ((a,'local'),(b,peer)):
        folder = machine.name+'-settings'
        (machine.work/folder).mkdir()
        def ask(op):
            return a.ask({'call':dict(node=node,session='',agent='',op=op)})
        wait(lambda: ask('Sessions') == {'Sessions':[]})
        assert ask({'Start':dict(id=folder,folder=folder,resume=None)}) == 'Starting'
        wait(lambda: ask('Sessions').get('Sessions'), 450)
        with sync_playwright() as pw:
            for engine in (pw.chromium,pw.firefox):
                path = machine.home/'settings.toml'
                before = path.read_text()
                with engine.launch() as browser:
                    try:
                        check(browser,machine,folder)
                        print('PASS',machine.name,engine.name)
                    except Exception as error:
                        failures.append((machine.name,engine.name,repr(error)))
                    finally:
                        path.write_text(before)
    assert not failures, failures
finally:
    for machine in (a,b):
        machine.proc.terminate()
        machine.proc.wait(5)
