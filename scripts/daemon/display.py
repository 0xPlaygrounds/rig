"""Plugin rendering and display choices in an actual local and paired session."""
from pathlib import Path
from playwright.sync_api import sync_playwright, expect
from lab import Machine, pair, wait
import model
import subprocess as sp
from lab import LAB


def check(browser, machine, name):
    page = browser.new_page(viewport={'width': 1400, 'height': 720})
    page.goto(Path(machine.ask({'open': 'current'})).as_uri(), wait_until='commit')
    frame = page.frame_locator('iframe.shown')
    frame.locator('#agents button').filter(has_text=name).first.click(timeout=15000)
    expect(frame.locator('#hints')).to_be_hidden()
    if name.startswith("bravo"):
        expect(frame.locator("#doing")).to_be_hidden()
        expect(frame.locator("#menu")).to_be_visible()
    else:
        expect(frame.locator("#doing")).to_be_visible()
        expect(frame.locator("#doing")).to_have_css("animation-name", "none")
    expect(frame.locator("#status.still")).to_have_count(1)
    frame.locator('#line textarea:visible').press('/')
    page.keyboard.type('plugin transcript')
    frame.locator('#paths > [aria-selected=true]').wait_for(timeout=5000)
    page.keyboard.press('Enter')
    expect(frame.locator('.plugin-transcript pre')).to_contain_text('Shell from plugin <em>literal</em>')
    page.keyboard.press('Escape')
    expect(frame.locator('.plugin-transcript')).to_have_count(0)
    page.close()


model.serve()
a, b = Machine('alpha'), Machine('bravo')
fixture = LAB/'display'
fixture.mkdir()
(fixture/'Cargo.toml').write_text(f'''[package]
name = "display"
version = "0.1.0"
edition = "2024"
[lib]
path = "display.rs"
[dependencies]
bevy_ecs = "=0.20.1"
rig-harness = {{ path = "{Path.cwd()}/crates/rig-harness" }}
rig-tui = {{ path = "{Path.cwd()}/plugins/rig-tui" }}
''')
(fixture/'display.rs').write_bytes(Path(__file__).with_name('display.rs').read_bytes())
for owner in (a,b):
    extra = ', "rig_tui::status::StatusLinePlugin"' if owner is b else ""
    with (owner.home/'settings.toml').open('a') as settings:
        settings.write(f'''disable = ["rig_tui::hints::KeyHintsPlugin"{extra}]
[[plugins.extra]]
crate = "display"
path = "{fixture}"
plugin = "display::Display"
[activity]
animate = false
''')
    sp.run([owner.env['CROSS_RIG'], 'build'], cwd=owner.work, env=owner.env, check=True)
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
