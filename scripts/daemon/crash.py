"""Chromium is killed in the middle of typing, again and again: what of the last letters is still there
in the window that is opened next. Fails if one is gone that was typed longer before than `MOST`."""
import json
import os
from pathlib import Path
import random
import re
import signal
import socket
import subprocess as sp
import time
from urllib.request import urlopen
from playwright.sync_api import Error as PlaywrightError, sync_playwright
from lab import LAB, Machine, wait
from model import serve

ROUNDS, LONG, PACE, MOST = int(os.environ.get('ROUNDS', 20)), int(os.environ.get('LONG', 0)), float(os.environ.get('PACE', .06)), .25
LETTERS = 'the quick brown fox digs her den under an old oak '


RUNNING = []


def opened(pw, number):
    url = Path(a.ask({'open': 'current'})).as_uri()
    with socket.socket() as free:
        free.bind(('127.0.0.1', 0))
        port = free.getsockname()[1]
    child = sp.Popen([pw.chromium.executable_path, '--headless=new', '--no-sandbox', '--no-first-run', f'--remote-debugging-port={port}',
                      f'--user-data-dir={LAB}/profile', url], start_new_session=True, stdout=sp.DEVNULL, stderr=sp.DEVNULL)
    RUNNING[:] = [child]
    # A page that is still on its way to Rig as the trial takes hold of it is never seen to arrive.
    def arrived():
        try:
            return any(it['url'].startswith('http') and it['type'] == 'page' for it in json.load(urlopen(f'http://127.0.0.1:{port}/json')))
        except OSError:
            return False
    wait(arrived, 20)
    # Nor is a frame of it that comes then, so the trial takes hold of it anew.
    for _ in range(8):
        browser = pw.chromium.connect_over_cdp(f'http://127.0.0.1:{port}')
        page = next(page for page in browser.contexts[0].pages if page.url.startswith('http'))
        line = page.frame_locator('iframe.shown').locator('textarea:visible')
        try:
            line.wait_for(timeout=3000)
            break
        except PlaywrightError:
            browser.close()
    else:
        raise TimeoutError('The window has no line to write in')
    return child, page, line


serve()
a = Machine('alpha')
(a.work/'keys').mkdir()
a.start()
try:
    def call(op):
        return a.ask({'call': dict(node='local', session='', agent='', op=op)})
    assert call({'Start': dict(id='keys', folder='keys', resume=None)}) == 'Starting'
    wait(lambda: call('Sessions').get('Sessions'), 450)
    random.seed(43)
    lost, ages, wrote, typing = [], [], 0, 0
    written = lambda: int(re.search(r'^write_bytes: (\d+)', Path(f'/proc/{a.proc.pid}/io').read_text(), re.M)[1])
    with sync_playwright() as pw:
        child, page, line = opened(pw, 0)
        if LONG:
            line.fill(('a long message ' * LONG)[:LONG])
            page.wait_for_timeout(1500)
        for number in range(1, ROUNDS + 1):
            line.focus()
            before, typed = line.input_value(), []
            began, disk = time.monotonic(), written()
            until = began + random.uniform(1, 2.5)
            while time.monotonic() < until:
                letter = LETTERS[len(typed) % len(LETTERS)]
                page.keyboard.press('Space' if letter == ' ' else letter)
                typed.append((letter, time.monotonic()))
                time.sleep(max(0, min(random.uniform(.5, 1.5) * PACE, until - time.monotonic())))
            os.killpg(child.pid, signal.SIGKILL)
            killed = time.monotonic()
            wrote, typing = wrote + written() - disk, typing + killed - began
            child.wait(5)
            child, page, line = opened(pw, number)
            whole, kept = before + ''.join(letter for letter, _ in typed), line.input_value()
            if not whole.startswith(kept) or len(kept) < len(before):
                at = next((at for at, (x, y) in enumerate(zip(whole, kept)) if x != y), min(len(whole), len(kept)))
                page.wait_for_timeout(3000)
                raise AssertionError(dict(before=len(before), whole=len(whole), kept=len(kept), differs=at, wanted=whole[at:][:60], got=kept[at:][:60], later=len(line.input_value()),
                                          disk=[len(row.get('draft') or '') for row in json.loads((a.home/'node/tab').read_text())['desk']['all'].values()]))
            lost.append(len(whole) - len(kept))
            # How long before the end the first of the lost ones was typed.
            ages.append(killed - typed[-lost[-1]][1] if lost[-1] else 0)
            print(f'{number}: of {len(typed)} letters {lost[-1]} lost, the first {ages[-1] * 1000:.0f} ms before the end', flush=True)
        os.killpg(child.pid, signal.SIGKILL)
    middle = lambda all: sorted(all)[len(all) // 2]
    print(f'letters lost: middle {middle(lost)}, most {max(lost)}; time lost: middle {middle(ages) * 1000:.0f} ms, most {max(ages) * 1000:.0f} ms', flush=True)
    print(f'written while typing: {wrote / typing / 1024:.0f} KiB a second', flush=True)
    assert max(ages) <= MOST, f'more than {MOST} s of typing is gone'
    print('PASS a crash in the middle of typing takes no more than the last moment')
finally:
    for child in RUNNING:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    a.proc.terminate()
    a.proc.wait(5)
