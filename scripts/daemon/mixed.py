"""Sessions of an older build under a new node and page: mixed.py, with the older `rig` and its agent in LAB and the new one as LAB/new.

Nothing may put a notice up by itself, and what the older session cannot do says so or is not offered."""
import os
from pathlib import Path
import signal
import sys
from playwright.sync_api import expect, sync_playwright
from lab import LAB, Machine, wait
from model import serve

serve()
a = Machine('alpha')
# Else the launcher builds their agent anew, from the newer source.
a.env['RIG_SOURCE'] = os.environ['OLDER']
a.start()
for name in ('house', 'barn'):
    (a.work/name).mkdir()


def rows():
    return a.ask({'call': dict(node='local', session='', agent='', op='Sessions')})['Sessions']


for name in ('house', 'barn'):
    a.ask({'call': dict(node='local', session='', agent='', op={'Start': dict(id=name, folder=str(a.work/name), resume=None)})})
wait(lambda: len(rows()) == 2, 400)
pids = sorted(row['pid'] for row in rows())
a.proc.terminate()
a.proc.wait(10)
(LAB/'new').replace(LAB/'rig')
a.start()
wait(lambda: len(rows()) == 2, 60)
assert sorted(row['pid'] for row in rows()) == pids
said = a.ask({'call': dict(node='local', session=rows()[0]['id'], agent=rows()[0]['agents'][0]['agent'], op={'CloseAgent': {'id': 'asks'}})})
assert 'older Rig' in str(said), f'these sessions are not of the older build: {said}'
print('PASS two sessions of the older build are under the new node', flush=True)

wrong = []


class Late(Exception):
    """A step took longer than it may."""


def late(*_):
    raise Late('it took longer than it may')


signal.signal(signal.SIGALRM, late)


def step(what, does, seconds=25):
    """Each step has a limit of its own. One that fails is pictured and noted, and the next one goes on."""
    signal.alarm(seconds)
    try:
        return does()
    except (Exception, Late) as why:
        signal.alarm(0)
        wrong.append(f'{what}: {" ".join(str(why).split())[:300]}')
        print('MISSED', wrong[-1], flush=True)
        try:
            page.screenshot(path=f'mixed-{len(wrong)}.png', timeout=5000)
        except Exception as no:
            print('MISSED even a picture:', str(no)[:120], flush=True)
    finally:
        signal.alarm(0)


NEWER = ('r ', 'm ', 'reasoning effort', 'R ', 'settings', 'w ', 'W ', '{ ', '} ')


def by_itself():
    for at in (0, 1, 0):
        frame.locator('#agents button').nth(at).click()
        page.wait_for_timeout(5000)
        for notice in said():
            wrong.append(f'by itself: {notice}')
    print('NOTE by itself:', wrong or 'nothing', flush=True)


def opens():
    frame.locator('textarea:visible').click()
    page.keyboard.press('Control+b')
    expect(frame.locator('#commands')).to_be_visible()


def closes():
    """Nothing is open any more. Esc only where something is, as in the line it stops a turn."""
    for button in frame.locator('#confirmation button:visible').all()[-1:]:
        button.click()
    for _ in range(5):
        if not (frame.locator('#commands').is_visible() or frame.locator('#launch').is_visible() or frame.locator('.over, dialog[open], .panel, #foxes:not([hidden])').count()):
            return
        page.keyboard.press('Escape')
        page.wait_for_timeout(150)
    raise AssertionError(f"still open: {frame.locator('.over, dialog[open], .panel').all_inner_texts()}")


def offers():
    opens()
    found = frame.locator('#list [role=option]').evaluate_all("all => all.map(it => [it.innerText.replace(/\\s+/g, ' ').trim(), it.getAttribute('aria-disabled') === 'true'])")
    page.keyboard.press('Escape')
    assert len(found) > 15, found
    return found


def does(at, name):
    before = frame.locator('#agents button').count()
    opens()
    frame.locator('#list [role=option]').nth(at).click()
    page.wait_for_timeout(1500)
    bar = frame.locator('#confirmation').inner_text() if frame.locator('#confirmation').is_visible() else ''
    over = ' / '.join(' '.join(it.split())[:160] for it in frame.locator('.over, dialog[open], .panel').all_inner_texts())
    notices = said()
    print('DOES', name, '| notices', notices, '| bar', ' '.join(bar.split())[:200], '| over', over[:300], '| form', frame.locator('#launch').is_visible(), flush=True)
    if name.startswith('x '):
        assert 'older Rig' in bar, f'x says {bar!r}'
    # It takes no name or folder. A name that is typed all the same stays there, and is for no model.
    if name.startswith('t '):
        assert 'older Rig' in over and not notices and not bar, f'it says {notices} {bar!r} and opens {over!r}'
        page.keyboard.type('ProposedName')
        page.keyboard.press('Enter')
        expect(frame.locator('.new-agent .error')).to_contain_text('Leave both empty')
        expect(frame.get_by_label('New agent name')).to_have_value('ProposedName')
        frame.get_by_label('New agent name').fill('')
        page.keyboard.press('Enter')
        expect(frame.locator('#agents button')).to_have_count(before + 1, timeout=10000)
        turn('the new one')
        print('PASS a new agent in an older session answers', flush=True)
    # What an older session cannot do says so at once, and takes what is typed on.
    if name.startswith(NEWER):
        assert 'older Rig' in over and not notices, f'it says {notices} and opens {over!r}'
        page.keyboard.type('SprintReview')
        page.keyboard.press('Enter')
        expect(frame.get_by_label('Not sent')).to_have_value('SprintReview')
        page.keyboard.press('Escape')
        expect(frame.locator('textarea:visible')).to_have_value('')


def turn(text='still here'):
    box = frame.locator('textarea:visible')
    box.click()
    box.fill(text)
    box.press('Enter')
    expect(frame.locator('.chat:not([hidden])')).to_contain_text(f'Answered {text}', timeout=12000)
    print('PASS a turn goes through', flush=True)


try:
    with sync_playwright() as pw:
        browser = getattr(pw, sys.argv[1] if len(sys.argv) > 1 else 'chromium').launch()
        page = browser.new_page(viewport={'width': 1280, 'height': 800})
        page.set_default_timeout(8000)
        page.on('pageerror', lambda why: wrong.append(f'page error: {why}'))
        page.goto(Path(a.ask({'open': 'current'})).as_uri(), wait_until='commit')
        frame = page.frame_locator('iframe.shown')
        expect(frame.locator('#agents button')).to_have_count(2, timeout=20000)
        frame.locator('body').evaluate("() => { window.seen = []; new MutationObserver(all => { for (const m of all) for (const it of m.addedNodes) if (it.textContent) seen.push(it.textContent) }).observe(document.getElementById('notices'), { childList: true }) }")
        said = lambda: frame.locator('body').evaluate('() => seen.splice(0)')
        step('what comes by itself', by_itself, 40)
        for at, (name, off) in enumerate(step('the list', offers) or []):
            if off or name.startswith(('1-9', '[', ']')):
                print('OFF ', name, flush=True)
                continue
            step(name, lambda: does(at, name))
            step(f'closing after {name}', closes)
        step('a turn', turn, 40)
        page.screenshot(path='mixed.png')
        browser.close()
    assert sorted(row['pid'] for row in rows()) == pids, rows()
    print('PASS both sessions are the same processes', flush=True)
finally:
    # What goes on here would keep whoever reads this waiting.
    for pid in pids:
        os.kill(pid, signal.SIGTERM)
    a.proc.terminate()
for one in wrong:
    print('WRONG', one)
raise SystemExit(1 if wrong else 0)
