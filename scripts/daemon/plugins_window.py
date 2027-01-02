"""Enable and disable a plugin through the shipped window on both owners."""
import os
import shutil
from pathlib import Path
from playwright.sync_api import sync_playwright, expect
from lab import LAB, Machine, pair, wait
from model import serve


def panel(browser, folder):
    page = browser.new_page(viewport={'width': 1100, 'height': 600})
    page.goto(Path(a.ask({'open': 'current'})).as_uri(), wait_until='commit')
    frame = page.frame_locator('iframe.shown')
    frame.locator('#agents button').filter(has_text=folder).first.click(timeout=15000)
    frame.locator('#line textarea:visible').press('/')
    page.keyboard.type('plugins')
    frame.locator('#paths > [aria-selected=true]').wait_for()
    page.keyboard.press('Enter')
    form = frame.locator('.panel.plugins')
    expect(form).to_be_visible()
    form.get_by_role('searchbox').fill('rig_basics::fast::FastPlugin')
    fast = form.get_by_role('switch', name='Fast mode', exact=True)
    expect(fast).to_be_visible()
    return page, form, fast


def exercise(machine, node, pw):
    folder = machine.name + '-plugins'
    (machine.work/folder).mkdir()

    def ask(op):
        return a.ask({'call': dict(node=node, session='', agent='', op=op)})

    wait(lambda: ask('Sessions') == {'Sessions': []})
    assert ask({'Start': dict(id=folder, folder=folder, resume=None)}) == 'Starting'
    row, = wait(lambda: ask('Sessions').get('Sessions'), 450)
    if packed:
        with pw.chromium.launch() as browser:
            page, form, fast = panel(browser, folder)
            expect(form.locator('.availability')).to_contain_text('RIG_SOURCE')
            expect(fast).to_have_attribute('aria-checked', 'true')
            search = form.get_by_role('searchbox')
            search.fill('Forks and rewind')
            expect(form.get_by_role('switch', name='Forks and rewind', exact=True)).to_be_disabled()
            search.fill('rig_basics::fast::FastPlugin')
            for on, suffix in [(False, '-off'), (True, '-on')]:
                fast.click()
                form.locator('.apply').click()
                expect(form.locator('.says')).to_contain_text('next start')
                expect(form.locator('.apply')).to_be_disabled()
                assert ask('Sessions')['Sessions'][0]['pid'] == row['pid']
                page.close()
                stop = {'Stop': dict(id=folder+'-stop', incarnation=row['incarnation'])}
                assert a.ask({'call': dict(node=node, session=row['id'], agent='', op=stop)}) == 'Stopping'
                wait(lambda: ask('Sessions') == {'Sessions': []})
                folder = machine.name + suffix
                (machine.work/folder).mkdir()
                assert ask({'Start': dict(id=folder, folder=folder, resume=None)}) == 'Starting'
                row, = wait(lambda: ask('Sessions').get('Sessions'))
                page, form, fast = panel(browser, folder)
                expect(fast).to_have_attribute('aria-checked', str(on).lower())
                expect(form.locator('.row .details')).to_contain_text('Running' if on else 'Not running')
                print('PASS', machine.name, 'packaged Fast mode', on, 'without compiling', flush=True)
        return
    for engine, on in [(pw.chromium, True), (pw.firefox, False)]:
        with engine.launch() as browser:
            page, form, fast = panel(browser, folder)
            expect(fast).to_have_attribute('aria-checked', str(not on).lower())
            path = machine.home/'settings.toml'
            before = path.read_text()
            fast.click()
            expect(form.locator('.apply')).to_contain_text('1 change')
            assert path.read_text() == before
            form.locator('.apply').click()
            expect(form.locator('.state')).to_be_visible(timeout=10000)
            assert path.read_text() != before
            row = wait(lambda: next((r for r in ask('Sessions').get('Sessions', [])
                       if r['id'] == row['id'] and r['pid'] != row['pid']), None), 180)
            page.close()
            page, form, fast = panel(browser, folder)
            expect(fast).to_have_attribute('aria-checked', str(on).lower())
            expect(form.locator('.row .details').last).to_contain_text('Running' if on else 'Not running')
            page.close()
            print('PASS', machine.name, engine.name, 'Fast mode', on, flush=True)


serve()
a, b = Machine('alpha'), Machine('bravo')
packed = bool(os.environ.get('PACKED'))
if packed:
    for machine in (a, b):
        if machine is a:
            machine.env['RIG_SOURCE'] = '/missing/SECRET_CANARY'
        else:
            # A checkout in Cargo's cache is unusable, like a missing checkout.
            machine.env.pop('RIG_SOURCE')
            machine.env['CARGO_HOME'] = os.environ['GITHUB_WORKSPACE']
        binary = 'target/debug/rig-harness-agent'
        shutil.copy2(LAB/'seed/rig'/binary, machine.home/binary)
a.start()
b.start()
try:
    pair(a, b)
    peer = a.ask({'status': True})['peers'][0][0]
    with sync_playwright() as pw:
        for machine, node in [(a, 'local'), (b, peer)]:
            exercise(machine, node, pw)
finally:
    for machine in (a, b):
        machine.proc.terminate()
        machine.proc.wait(5)
