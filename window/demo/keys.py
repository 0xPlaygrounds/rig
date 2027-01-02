#!/usr/bin/env python3
"""Who has the keys in Rig's window after clicks, keys and a crash of the page: keys.py WINDOW. Needs a window built with `inspect`.

Clicks and keys enter at Chromium's first process, so only the desktop's own part is left out."""
import subprocess as sp
import sys
import time
from measure import Tool, targets, until


def connect():
    page = until(lambda: Tool(next(it for it in targets() if it['type'] == 'page')['webSocketDebuggerUrl']))
    inner = until(lambda: Tool(next(it for it in targets() if '.localhost' in it['url'])['webSocketDebuggerUrl']))
    until(lambda: inner.run("document.querySelectorAll('.chat:not([hidden]) > *').length > 0"))
    time.sleep(1)
    return page, inner


def main():
    child = sp.Popen([sys.argv[1]], stdout=sp.DEVNULL, stderr=sp.DEVNULL)
    page, inner = connect()
    bad = []

    def key(name, text='', code=0, ctrl=False):
        code = code or ord(name.upper())
        page.ask('Input.dispatchKeyEvent', type='keyDown' if text else 'rawKeyDown', key=name, text=text, windowsVirtualKeyCode=code, modifiers=2 if ctrl else 0)
        page.ask('Input.dispatchKeyEvent', type='keyUp', key=name, windowsVirtualKeyCode=code, modifiers=2 if ctrl else 0)
        time.sleep(.2)

    def click(x, y):
        for kind in ('mousePressed', 'mouseReleased'):
            page.ask('Input.dispatchMouseEvent', type=kind, x=x, y=y, button='left', clickCount=1)
        time.sleep(.3)

    def box():
        return inner.run("document.querySelector('textarea:not([hidden])').value")

    def says(what, holds):
        print('PASS' if holds else 'WRONG', what, flush=True)
        if not holds:
            bad.append(what)

    def lands(what, letter):
        before = box()
        key(letter, letter)
        says(f'{what}: the next letter is in the message', box() == before + letter)

    is_open = lambda: inner.run("!document.getElementById('commands').hidden")
    sight = "document.querySelector('#agents [aria-current=true]').innerText"
    was = inner.run(sight)
    click(*inner.run("(() => { const it = document.querySelectorAll('#agents button')[2].getBoundingClientRect(); return [it.x + 30, it.y + 10] })()"))
    says('a click arrives: another session is in sight', inner.run(sight) != was)
    lands('after that', 'a')
    key('b', ctrl=True)
    says('Ctrl+B opens the list', is_open())
    click(400, 600)
    says('a click beside the list closes it', not is_open())
    lands('after that', 'b')
    click(400, 300)
    lands('after a click in the conversation', 'c')
    key('b', ctrl=True)
    key('n', 'n')
    key('Escape', code=27)
    lands('after Esc from the form', 'd')
    kept = box()
    page.send('Page.crash')
    time.sleep(3)
    page, inner = connect()
    says(f'after a crash the message is there: {box()!r}', box() == kept)
    lands('after a crash', 'e')
    page.send('Browser.close')
    child.wait(15)
    sys.exit(len(bad))


main()
