"""The status line of a running turn in an actual local and paired session."""
from pathlib import Path
from playwright.sync_api import sync_playwright, expect
from lab import Machine, pair, wait
import model


def check(browser, machine, name):
    page = browser.new_page(viewport={'width': 1400, 'height': 720})
    page.goto(Path(machine.ask({'open': 'current'})).as_uri(), wait_until='commit')
    frame = page.frame_locator('iframe.shown')
    frame.locator('#agents button').filter(has_text=name).first.click(timeout=15000)
    status = frame.locator('#status')
    for part in ['tokens', 'turn']:
        expect(status.locator(f'[data-part="{part}"]')).to_be_visible(timeout=5000)
    expect(status).to_contain_text('↑10 ↓5')
    expect(status).to_contain_text('this turn')
    status.locator('#details').click(timeout=3000)
    expect(frame.locator('#measures')).to_contain_text(name)
    expect(frame.locator('#measures')).to_contain_text('Rig ')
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
        name = machine.name + '-meter'
        folder = machine.work/name
        folder.mkdir()
        def ask(op, session='', agent=''):
            return a.ask({'call': dict(node=node, session=session, agent=agent, op=op)})
        wait(lambda: ask('Sessions') == {'Sessions': []})
        assert ask({'Start': dict(id=name, folder=name, resume=None)}) == 'Starting'
        row, = wait(lambda: ask('Sessions').get('Sessions'), 450)
        target = row['id'], row['agents'][0]['agent']
        assert 'Accepted' in ask({'Submit': {'id': name, 'text': 'PleaseRun', 'from': 'person'}}, *target)
        wait(lambda: (folder/'began').exists())
        with sync_playwright() as pw:
            for engine in [pw.firefox, pw.chromium]:
                with engine.launch() as browser:
                    try:
                        check(browser, a, name)
                        print('PASS', machine.name, engine.name)
                    except Exception as error:
                        failures.append((machine.name, engine.name, repr(error)))
        (folder/'release').touch()
    assert not failures, failures
finally:
    for machine in (a, b):
        machine.proc.terminate()
        machine.proc.wait(5)
