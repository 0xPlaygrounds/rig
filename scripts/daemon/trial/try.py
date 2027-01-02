"""Exercise the unpacked trial, including a real terminal hangup."""
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import time
from playwright.sync_api import sync_playwright, expect
from terminal import Terminal

root = Path(sys.argv[1]).resolve()
assert root.parent == Path('/tmp') and root.name.startswith('trial.')


def command(*args):
    out = sp.check_output([root/'run', *args], text=True, timeout=45)
    print('run', *args, out.strip(),flush=True)
    return out


def sessions(n, named=None):
    end=time.monotonic()+25
    while time.monotonic()<end:
        names=set(re.findall(r'^(.+): \d+ agents$',command('node','status'),re.M))
        if len(names)==n and (named is None or named in names):
            return names
        time.sleep(.5)
    raise RuntimeError(('session names', names, n))


def opened(page):
    url=command('node','open').strip()
    assert url.startswith('file://')
    page.goto(url,wait_until='commit')
    page.wait_for_selector('#machine option',state='attached')
    return page.frame_locator('iframe.shown')


def pick(ui,sid):
    ui.locator('#agents button').filter(has_text=sid).first.click()


first = Terminal(root)
assert sessions(1)=={'work · new'}
second = Terminal(root)
assert all(re.fullmatch(r'work · new \(.+\)', name) for name in sessions(2))
one, two = 'First counter', 'work · new'
os.write(first.fd,b'/name First counter\r')
assert sessions(2,one)=={one,two}
print('PASS duplicate titles distinguished and /name shown in status')
with sync_playwright() as pw:
    browser=pw.chromium.launch(headless=True)
    page=browser.new_page()
    ui=opened(page)
    for sid in (one,two):
        pick(ui,sid)
    page.click('#new')
    page.select_option('#machine','local')
    page.fill('#folder','third')
    expect(page.locator('#model option').first).to_contain_text('qwen3')
    page.click('#launch button')
    expect(page.locator('#launch')).to_be_hidden(timeout=45000)
    third = 'third · new'
    assert sessions(3,third)=={one,two,third}
    print('PASS three sessions',one,two,third,flush=True)
    for sid in (third,one):
        pick(ui,sid)
        box=ui.locator('textarea:visible')
        box.fill('Count for a minute' if sid==third else 'Count in the first session')
        box.press('Enter')
        ui.locator('#log .chat:not([hidden])').get_by_text('Still working, 3 of 60.',exact=False).first.wait_for(timeout=20000)
    third = 'third · Count for a minute'
    assert first.close()
    assert sessions(3)=={one,two,third}
    ui.locator('#log .chat:not([hidden])').get_by_text('Still working, 15 of 60.',exact=False).first.wait_for(timeout=22000)
    print('PASS first owner continued on page after PTY hangup',flush=True)
    resumed=Terminal(root,'node','attach',one)
    from_page=Terminal(root,'node','attach',choose=third)
    assert sessions(3)=={one,two,third}
    page.close()
    page=browser.new_page()
    ui=opened(page)
    pick(ui,third)
    ui.locator('#log .chat:not([hidden])').get_by_text('Finished, 60 of 60.',exact=False).first.wait_for(timeout=67000)
    print('PASS browser owner kept working',flush=True)
    pick(ui,one)
    ui.locator('#log .chat:not([hidden])').get_by_text('Finished, 60 of 60.',exact=False).first.wait_for()
    print('PASS agent completed after terminal hangup',flush=True)
    browser.close()
command('stop-all')
for terminal in (second,resumed,from_page):
    assert terminal.close()
assert 'Stopped.' in command('node','status')
sp.run(['rm','-rf','--',root],check=True)
assert not root.exists()
print('PASS stopped and removed isolated package')
