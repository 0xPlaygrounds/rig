"""Pictures of the page over the made-up sessions: shots.py OUT. Needs Playwright and `rig` beside it."""
import os
from pathlib import Path
import sys
import time
from playwright.sync_api import expect, sync_playwright
import demo

SIZES = ((1512, 982), (760, 930), (1000, 560))
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)


def pictures(page):
    frame = lambda: page.frame_locator('iframe.shown')
    def shot(name):
        page.wait_for_timeout(700)
        page.screenshot(path=out/f'{name}-{page.viewport_size["width"]}.png')
        print('SHOT', name, page.viewport_size['width'], flush=True)
    def command(key):
        frame().locator('textarea:visible').focus()
        page.keyboard.press('Control+b')
        expect(frame().locator('#commands')).to_be_visible()
        page.keyboard.press(key)
    frame().locator('#agents button').nth(7).wait_for(timeout=20000)
    for wide, high in SIZES:
        page.set_viewport_size({'width': wide, 'height': high})
        command('2')
        page.wait_for_timeout(600)
        shot('1-works')
        frame().locator('body').evaluate("it => { it.style.setProperty('--edge', '1ch'); document.documentElement.style.setProperty('--edge', '1ch'); document.getElementById('trim').style.display = 'none' }")
        shot('1b-works-no-border')
        frame().locator('body').evaluate("it => { it.style.removeProperty('--edge'); document.documentElement.style.removeProperty('--edge'); document.getElementById('trim').style.display = '' }")
        page.keyboard.press('Control+b')
        shot('2-commands')
        page.keyboard.press('Escape')
        command('1')
        shot('3-eight-sessions')
        command('8')
        shot('4-empty')
        frame().locator('textarea:visible').focus()
        page.keyboard.press('/')
        page.keyboard.type('new')
        shot('5-slash')
        page.keyboard.press('Enter')
        shot('6-new-session')
        page.keyboard.press('Escape')
        command('5')
        shot('7-asks')
        command('f')
        page.wait_for_timeout(300)
        shot('8-foxes')
        frame().locator('#foxes header button').click()


def main():
    with demo.up() as address, sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={'width': 1512, 'height': 982})
        page.on('pageerror', lambda why: print('PAGE ERROR', why, flush=True))
        page.on('console', lambda said: said.type == 'error' and print('CONSOLE', said.text, flush=True))
        page.goto(address, wait_until='commit')
        try:
            pictures(page)
        except BaseException:
            page.screenshot(path=out/'failed.png')
            raise
        finally:
            browser.close()


main()
