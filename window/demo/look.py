"""Looks into the page of a window that was built with `inspect`: what has the keys, and what arrives."""
import sys
import time
from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    browser = pw.chromium.connect_over_cdp('http://127.0.0.1:9333')
    for context in browser.contexts:
        for page in context.pages:
            print('page', page.url, 'focus', page.evaluate('[document.hasFocus(), document.activeElement?.localName, document.visibilityState, innerWidth, innerHeight]'))
            print('keys', page.evaluate("[sessionStorage.length, localStorage.length, performance.now() | 0, document.body.innerText.slice(0, 200)]"))
            print('bar', page.evaluate("document.getElementById('bar')?.innerText"))
            for frame in page.frames[1:]:
                print('frame', frame.evaluate("[document.hasFocus(), document.activeElement?.localName, document.querySelector('textarea:not([hidden])')?.value]"))
                frame.evaluate("window.got ??= []; for (const kind of ['keydown', 'pointerdown', 'focus', 'blur']) addEventListener(kind, event => got.push(kind + ' ' + (event.key ?? '')), true)")
            if len(sys.argv) > 1:
                time.sleep(float(sys.argv[1]))
                for frame in page.frames[1:]:
                    print('got', frame.evaluate('[got.slice(0, 12), document.querySelector("textarea:not([hidden])")?.value]'))
    browser.close()
