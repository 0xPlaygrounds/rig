"""A helper that an agent starts itself, seen in the window: on this machine and on a paired one. And
what the line to write in knows there of this project and of the person's keys."""
import hashlib
import json
import os
import subprocess as sp
from pathlib import Path
from playwright.sync_api import expect, sync_playwright
from lab import Machine, pair, wait
from model import serve


def look(machine, browser, run, session, agent):
    demo = machine.work/'demo'
    (demo/'release').unlink(missing_ok=True)
    page = browser.new_page(viewport={'width': 1000, 'height': 562})
    page.goto(Path(a.ask({'open': 'current'})).as_uri(), wait_until='commit')
    frame = page.frame_locator('iframe.shown')
    names = frame.locator(f'#agents button:visible[title^="{machine.name} /"]')
    kin = frame.locator('#kin button:visible')
    line = frame.locator('#line textarea:visible')
    expect(names).to_have_count(1, timeout=20000)
    names.first.click()
    before = kin.count()
    run('send', session, 'PleaseHelp', agent)
    helper = kin.last
    expect(kin).to_have_count(max(2, before + 1), timeout=20000)
    expect(helper).to_have_attribute('data-state', 'Working', timeout=15000)
    expect(helper.locator('.name')).to_contain_text('reads the roof plan')
    assert names.count() == 1, names.all_inner_texts()
    expect(names.first.locator('.mark')).to_have_text('●')
    # Each has a head of its own.
    heads = frame.locator('#kin canvas').evaluate_all('all => all.map(it => it.toDataURL())')
    assert len(set(heads)) == len(heads), len(heads)
    line.focus()
    # His own key goes to the next one, and the usual one to the one before, which is the newest.
    page.keyboard.press('Shift+F6' if before else 'Alt+h')
    expect(helper).to_have_attribute('aria-current', 'true', timeout=5000)
    # What she was asked and what she runs, in the conversation that is in sight.
    chat = frame.locator('#log > .chat:visible')
    expect(chat).to_have_count(1)
    expect(chat.locator('.tool').first).to_be_in_viewport(timeout=10000)
    expect(chat).to_contain_text('PleaseRun this')
    expect(names.first).to_have_attribute('aria-current', 'true')
    if out := os.environ.get('SHOTS'):
        page.screenshot(path=f'{out}/helper-{machine.name}-{browser.browser_type.name}.png')
    (demo/'release').touch()
    expect(helper).not_to_have_attribute('data-state', 'Working', timeout=20000)
    expect(names.first).not_to_have_attribute('data-state', 'Working', timeout=20000)
    # From the last one it goes on to their agent. And what was written in this project in another window or a terminal.
    page.keyboard.press('Alt+h')
    expect(kin.first).to_have_attribute('aria-current', 'true', timeout=5000)
    line.focus()
    for text in ('written in another session', ''):
        page.keyboard.press('ArrowUp' if text else 'ArrowDown')
        expect(line).to_have_value(text, timeout=5000)
    page.close()
    print('PASS', machine.name, browser.browser_type.name, 'a helper, its head, the mark of its agent, and own keys and history', flush=True)


def scenario():
    for owner in (a, b):
        with (owner.home/'settings.toml').open('a') as settings:
            settings.write('\n[multiplexer]\nsub_next = "alt+h"\n')
    pair(a, b)
    peer = a.ask({'status': True})['peers'][0][0]
    request = dict(node=peer, session='', agent='', op='Sessions')
    wait(lambda: a.ask({'call': request}) == {'Sessions': []})
    for machine in (a, b):
        (machine.work/'demo').mkdir()
        args = [] if machine is a else ['--node', 'bravo']

        def run(*words):
            command = [a.env['CROSS_RIG'], 'node', 'json', *args, *words]
            return json.loads(sp.check_output(command, env=a.env, text=True, timeout=20))

        token = run('start', 'demo')['start']
        row = wait(lambda: next((s for s in run('list') if s['start'] == token), None), 450)
        # As Rig names the folder of a project.
        place = str((machine.work/'demo').resolve())
        kept = machine.home/'projects'/f'demo-{hashlib.sha256(place.encode()).hexdigest()[:8]}'/'tui'/'history.jsonl'
        kept.parent.mkdir(parents=True, exist_ok=True)
        kept.write_text(json.dumps('written in another session') + '\n')
        known = json.loads(sp.run([a.env['CROSS_RIG'], 'node', 'json', *args, 'call', row['id']], env=a.env, text=True,
                                  input='{"op":"writing"}', capture_output=True, timeout=20).stdout)
        found = [str(it) for it in (machine.home/'projects').rglob('*')]
        assert known['ok']['before'] == ['written in another session'], (known, found, place)
        with sync_playwright() as pw:
            for browser in (pw.chromium.launch(args=['--no-sandbox']), pw.firefox.launch()):
                look(machine, browser, run, row['id'], row['agents'][0]['agent'])
                browser.close()
        run('stop', row['id'], '--yes')
        wait(lambda: not run('list'))


serve()
a, b = Machine('alpha'), Machine('bravo')
a.start()
b.start()
try:
    scenario()
finally:
    for m in (a, b):
        m.proc.terminate()
        m.proc.wait(5)
