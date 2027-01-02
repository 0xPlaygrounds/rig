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


def sessions(n):
    end=time.monotonic()+25
    while time.monotonic()<end:
        ids=set(re.findall(r'^(\S+): \d+ agents$',command('node','status'),re.M))
        if len(ids)==n:
            return ids
        time.sleep(.5)
    raise RuntimeError(('session count', ids, n))


def opened(page):
    url=command('node','open').strip()
    assert url.startswith('file://')
    page.goto(url,wait_until='commit')
    page.wait_for_selector('#machine option',state='attached')
    return page.frame_locator('iframe.shown')


def pick(ui,sid):
    ui.locator('#agents button').filter(has_text=sid).first.click()


first = Terminal(root)
one, = sessions(1)
second = Terminal(root)
two, = sessions(2)-{one}
with sync_playwright() as pw:
    browser=pw.chromium.launch(headless=True)
    page=browser.new_page()
    ui=opened(page)
    for sid in (one,two):
        pick(ui,sid)
    page.click('#start summary')
    page.fill('#folder','third')
    page.click('#launch button')
    expect(page.locator('#result')).to_have_text('Starting')
    page.click('#start summary')
    third, = sessions(3)-{one,two}
    print('PASS three sessions',one,two,third,flush=True)
    for sid in (third,one):
        pick(ui,sid)
        box=ui.locator('textarea:visible')
        box.fill('Count for a minute' if sid==third else 'Count in the first session')
        box.press('Enter')
        ui.locator('#log .chat:not([hidden])').get_by_text('Still working, 3 of 60.',exact=False).first.wait_for(timeout=20000)
    ended=first.close()
    if ended:
        assert sessions(2)=={two,third}
        print('LIMIT terminal hangup stopped first owner',flush=True)
    else:
        assert sessions(3)=={one,two,third}
        print('ALIVE first owner after PTY hangup',flush=True)
    pick(ui,third)
    ui.locator('#log .chat:not([hidden])').get_by_text('Still working, 15 of 60.',exact=False).first.wait_for(timeout=22000)
    resumed=Terminal(root,'-r',one) if ended else first
    assert sessions(3)=={one,two,third}
    page.close()
    page=browser.new_page()
    ui=opened(page)
    pick(ui,third)
    ui.locator('#log .chat:not([hidden])').get_by_text('Finished, 60 of 60.',exact=False).first.wait_for(timeout=67000)
    print('PASS browser owner kept working',flush=True)
    pick(ui,one)
    if ended:
        ui.locator('#log .chat:not([hidden])').get_by_text('Count in the first session',exact=True).first.wait_for()
        print('PASS terminal history reopened',flush=True)
    else:
        ui.locator('#log .chat:not([hidden])').get_by_text('Finished, 60 of 60.',exact=False).first.wait_for()
        print('PASS agent completed after terminal hangup',flush=True)
    browser.close()
command('stop-all')
for terminal in (second,resumed):
    assert terminal.close()
assert 'Stopped.' in command('node','status')
sp.run(['rm','-rf','--',root],check=True)
assert not root.exists()
print('PASS stopped and removed isolated package')
