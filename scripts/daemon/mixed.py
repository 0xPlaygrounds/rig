"""Sessions of an older build under a new node and page: mixed.py, with the older `rig` and its agent in LAB and the new one as LAB/new.

Nothing may put a notice up by itself, and what the older session cannot do says so or is not offered."""
import os
from pathlib import Path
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
with sync_playwright() as pw:
    browser = getattr(pw, sys.argv[1] if len(sys.argv) > 1 else 'chromium').launch()
    page = browser.new_page(viewport={'width': 1280, 'height': 800})
    page.on('pageerror', lambda why: wrong.append(f'page error: {why}'))
    page.goto(Path(a.ask({'open': 'current'})).as_uri(), wait_until='commit')
    frame = page.frame_locator('iframe.shown')
    expect(frame.locator('#agents button')).to_have_count(2, timeout=20000)
    frame.locator('body').evaluate("() => { window.seen = []; new MutationObserver(all => { for (const m of all) for (const it of m.addedNodes) if (it.textContent) seen.push(it.textContent) }).observe(document.getElementById('notices'), { childList: true }) }")
    said = lambda: frame.locator('body').evaluate('() => seen.splice(0)')
    for at in (0, 1, 0):
        frame.locator('#agents button').nth(at).click()
        page.wait_for_timeout(5000)
        for notice in said():
            wrong.append(f'by itself: {notice}')
    print('NOTE by itself:', wrong or 'nothing', flush=True)
    def opens():
        frame.locator('textarea:visible').click()
        page.keyboard.press('Control+b')
        expect(page.locator('#commands')).to_be_visible()
    opens()
    offered = page.locator('#list [role=option]').evaluate_all("all => all.map(it => [it.innerText.replace(/\\s+/g, ' '), it.getAttribute('aria-disabled') === 'true'])")
    page.keyboard.press('Escape')
    assert len(offered) > 15, offered
    for at, (name, off) in enumerate(offered):
        if off or name.startswith(('1-9', '[', ']')):
            print('OFF ', name, flush=True)
            continue
        opens()
        page.locator('#list [role=option]').nth(at).click()
        page.wait_for_timeout(1500)
        bar = page.locator('#bar').inner_text() if page.locator('#bar').is_visible() else ''
        over = ' / '.join(' '.join(it.split())[:160] for it in frame.locator('.over, .panel').all_inner_texts())
        print('DOES', name, '| notices', said(), '| bar', bar[:200], '| over', over[:300], '| form', page.locator('#launch').is_visible(), flush=True)
        if name.startswith('x ') and 'older Rig' not in bar:
            wrong.append(f'x says {bar!r}')
        if name.startswith('settings'):
            view = frame.locator('.panel.settings')
            fields = view.locator('.rows :is(input, select, .switch), .rows small button').count()
            if 'needs a newer session' not in view.inner_text() or fields:
                wrong.append(f'the settings offer {fields} fields: {view.inner_text()[:200]!r}')
        for button in page.locator('#bar button').all()[-1:]:
            button.click()
        for _ in range(4):
            if page.locator('#commands').is_visible() or page.locator('#launch').is_visible() or frame.locator('.over, .panel, #foxes:not([hidden])').count():
                page.keyboard.press('Escape')
                page.wait_for_timeout(150)
    box = frame.locator('textarea:visible')
    box.click()
    box.fill('still here')
    box.press('Enter')
    expect(frame.locator('.chat:not([hidden])')).to_contain_text('Answered still here', timeout=20000)
    print('PASS a turn goes through', flush=True)
    page.screenshot(path='mixed.png')
    browser.close()
assert sorted(row['pid'] for row in rows()) == pids, rows()
a.proc.terminate()
for one in wrong:
    print('WRONG', one)
raise SystemExit(1 if wrong else 0)
