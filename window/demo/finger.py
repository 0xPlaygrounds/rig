#!/usr/bin/env python3
"""Whether the keyboard on the screen comes for a finger on Rig's line, writes there and leaves it in sight: finger.sh WINDOW.

The finger is one of KWin's own test protocol, so it takes the whole way from the compositor. WINDOW is built with `inspect`."""
import base64
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import time
sys.path.insert(0, os.environ['FINGER'])
from pywayland.client import Display
from proto.fake_input import OrgKdeKwinFakeInput
import demo
from measure import Tool, targets, until

FOLDER = Path(os.environ['FINGER'])
bad, said = [], lambda: [json.loads(l) for l in (FOLDER / 'keyboard').read_text().split('\n')[:-1]]
display = Display(); display.connect()
hands = {}
registry = display.get_registry()
registry.dispatcher['global'] = lambda it, number, name, version: name == OrgKdeKwinFakeInput.name and hands.update(it=it.bind(number, OrgKdeKwinFakeInput, min(version, 4)))
display.roundtrip()
hand = hands['it']
hand.authenticate('finger', 'a test'); display.roundtrip()


def connect():
    page = until(lambda: Tool(next(it for it in targets() if it['type'] == 'page')['webSocketDebuggerUrl']))
    inner = until(lambda: Tool(next(it for it in targets() if '.localhost' in it['url'])['webSocketDebuggerUrl']))
    until(lambda: inner.run("document.querySelectorAll('.chat:not([hidden]) > *').length > 0"))
    time.sleep(1)
    return page, inner


def check(what, holds, *more):
    print('PASS' if holds else 'WRONG', what, *(() if holds else more), flush=True)
    if not holds:
        bad.append(what)


def finger(x, y):
    hand.touch_down(0, x, y); hand.touch_frame(); display.roundtrip(); time.sleep(.06)
    hand.touch_up(0); hand.touch_frame(); display.roundtrip(); time.sleep(.9)


def mouse(x, y):
    hand.pointer_motion_absolute(x, y); display.roundtrip(); time.sleep(.1)
    for state in (1, 0):
        hand.button(0x110, state); display.roundtrip(); time.sleep(.05)
    time.sleep(.9)


def here():
    """Within a few seconds."""
    try:
        return until(lambda: shown()['visible'] is True, 4)
    except TimeoutError:
        return False


def away():
    """Also after the time in which it could still come."""
    time.sleep(1.2)
    return shown()['visible'] is False


def soon(holds, seconds=8):
    """Whether that holds within a time, and how long it took."""
    began = time.monotonic()
    try:
        until(holds, seconds)
    except TimeoutError:
        return False
    print(f'   after {time.monotonic() - began:.1f} s', flush=True)
    return True


def shown():
    """What KWin says of the keyboard."""
    def one(name):
        told = sp.run(['gdbus', 'call', '--session', '-d', 'org.kde.KWin', '-o', '/VirtualKeyboard', '-m', 'org.freedesktop.DBus.Properties.Get',
                       'org.kde.kwin.VirtualKeyboard', name], capture_output=True, text=True)
        return 'true' in told.stdout if not told.returncode else told.stderr.strip()
    return {name: one(name) for name in ('available', 'active', 'visible')}


def write(*what):
    (FOLDER / 'write.new').write_text(json.dumps(what)); (FOLDER / 'write.new').rename(FOLDER / 'write'); time.sleep(.6)


def keys(value, top):
    """Types on a real keyboard, which begins at `top`, by its own keys: where they are shows in what they write."""
    asks = lambda: len(re.findall(r'\] zwp_text_input_v3#\d+\.delete_surrounding_text', (FOLDER / 'window.log').read_text()))

    def press(at):
        for does in (lambda: hand.touch_down(0, *at), lambda: hand.touch_up(0)):
            does(); hand.touch_frame(); display.roundtrip(); time.sleep(.08)
        time.sleep(.35)
        return value()
    high, letters, back = 800 - top, {}, None
    for row in (.12, .37, .62):
        for x in range(30, 1270, 45):
            before = value()
            now = press((x, top + high * row))
            if len(now) == len(before) + 1 and now[-1].isalpha():
                letters.setdefault(now[-1].lower(), (x, top + high * row))
            elif before and now == before[:-1]:
                back = back or (x, top + high * row)
        if back and len(letters) > 5:
            break
    print('   its keys:', ''.join(letters), 'and backspace at', back, flush=True)
    check('a real keyboard writes in the line by its own keys', len(letters) > 5 and back, value())
    if not (back and letters):
        return
    while value():
        if press(back) == '':
            break
    one, two = list(letters.values())[:2]
    space = (640, 800 - high * .1)
    for what, does in (('a word', (one, two, one)), ('its last letter away', (back,)), ('a space', (space,)), ('the space away', (back,)), ('a letter away', (back,)), ('another', (two,)), ('away', (back,))):
        before, asked = value(), asks()
        for at in does:
            press(at)
        print(f'   {what}: {before!r} -> {value()!r}, delete requests {asks() - asked}', flush=True)
        if does == (back,):
            check(f'{what}: one letter less', value() == before[:-1], repr(before), repr(value()))
    while value():
        before = value()
        if press(back) == before:
            break


def main():
    log = open(FOLDER / 'window.log', 'w')
    child = sp.Popen([sys.argv[1], *os.environ.get('SWITCHES', '').split()], env={**demo.ENV, 'WAYLAND_DEBUG': '1'}, stdout=log, stderr=log)
    page, inner = connect()
    run = inner.run
    LINE = "document.querySelector('textarea:not([hidden])')"
    where = lambda what: run(f"(() => {{ const it = {what}.getBoundingClientRect(); return [it.x + it.width / 2, it.y + it.height / 2, it.top, it.bottom, innerWidth, innerHeight] }})()")
    run("addEventListener('pointerdown', it => { window.last = [it.clientX, it.clientY, it.pointerType, it.target.tagName] }, true)")
    time.sleep(1)
    check('it is not there as the window opens', away(), shown())
    finger(640, 300)
    # There can be a title over the page. Where the finger came down in the window, it notes itself.
    down = re.findall(r'wl_touch[@#]\d+\.down\(.*?, 0, ([\d.]+), ([\d.]+)\)', (FOLDER / 'window.log').read_text())
    off = [640 - float(down[-1][0]), 300 - float(down[-1][1])]
    full = where(LINE)[5]
    print('the page begins at', off, 'and is', full, 'high; the first touch:', run('window.last'), flush=True)
    short = lambda: soon(lambda: where(LINE)[5] < full)
    whole = lambda: soon(lambda: where(LINE)[5] == full)

    def tap(what, how=finger):
        x, y = where(what)[:2]
        how(x + off[0], y + off[1])
        return run('window.last')

    def shot(name):
        (Path('../../target') / f"finger-{os.environ.get('NAME', 'own')}-{name}.png").write_bytes(base64.b64decode(page.ask('Page.captureScreenshot')['data']))

    beside = lambda: finger(640, 190)
    since = lambda at: [it[1:] for it in said()[at:]]
    value = lambda: run(f'{LINE}.value')
    print('KWin at first', shown(), 'page', where(LINE), flush=True)

    check('it is not there before a finger wants it', away(), shown())
    at = len(said()); touched = tap(LINE)
    check('a finger on the line calls the keyboard', 'KEYBOARD' in os.environ or ['comes'] in since(at), touched, since(at), run('document.activeElement.tagName'))
    check('and KWin shows it', here(), shown())
    check('the page gets shorter', short(), where(LINE))
    high = where(LINE)
    print('with the keyboard: the line from', high[2], 'to', high[3], 'of', high[5], 'high, scale', run('visualViewport.height'), flush=True)
    shot('with')
    if 'KEYBOARD' in os.environ:
        check('the line stays above it', high[3] <= high[5], high)
        keys(value, where(LINE)[5] + off[1])
        beside(); check('beside the line it goes', away(), shown())
        check('and the page is as high as before', whole(), where(LINE))
        tap("document.querySelectorAll('#agents button')[3]")
        check('who only reads another agent is left without it', away(), shown())
        shot('reading'); beside(); tap(LINE, mouse)
        check('nor does a mouse on the line call it', away(), shown())
        beside(); tap("document.querySelectorAll('#agents button')[4]")
        FIELD = "document.querySelector('.session-question input')"
        until(lambda: run(f"!!{FIELD}")); time.sleep(.5); tap(FIELD); short()
        field = where(FIELD)
        check('a finger on the answer of a question calls it', here(), shown())
        check('and that stays above it', field[5] < full and field[3] <= field[5], field)
        shot('question')
        return child.terminate()
    check('the line stays above it', high[3] + off[1] <= 401, high, off)
    write('text', 'hello ')
    check('what it writes lands in the line', value() == 'hello ', repr(value()))
    write('composing', 'wor')
    check('what it is composing is seen there', value() == 'hello wor', repr(value()))
    write('composing', 'world')
    check('and replaced as it goes on', value() == 'hello world', repr(value()))
    write('text', 'world')
    check('and is there once when it is done', value() == 'hello world', repr(value()))
    check('the keyboard knows what is before it', any(it[0] == 'around' for it in since(at)), since(at)[-6:])
    print(since(at), flush=True)

    # Chromium drops that one: after composed words it has not told yet what is before the cursor.
    write('deletes', 3)
    print('a request to delete right after composed words:', repr(value()), flush=True)
    write('text', 'rld'); write('key', 0xff08)
    print('its backspace as a key:', repr(value()), flush=True)
    write('deletes', 2)
    check('later such a request deletes', value() == 'hello world', repr(value()))
    at = len(said()); write('composing', 'half')
    half = value(); beside()
    check('beside the line it goes', away(), since(at), shown())
    print('what was composed then:', repr(half), '->', repr(value()), flush=True)
    check('and the page is as high as before', whole(), where(LINE))
    shot('without')
    tap(LINE)
    check('a finger on the line again: it is there', here(), since(at), shown())

    agent = lambda n: f"document.querySelectorAll('#agents button')[{n}]"
    sight = lambda: run("document.querySelector('#agents [aria-current=true]')?.innerText")
    write('text', ' '); write('composing', 'mine'); before, was = value(), sight()
    tap(agent(2)); time.sleep(.5)
    check('another agent comes', sight() != was, was)
    check('and who goes to another has the keyboard away', away(), shown())
    check('what was composed for the one before is not in its line', value() == '', repr(value()))
    tap(LINE); write('text', 'other')
    check('it writes in the line of the new one', value() == 'other', repr(value()))
    tap(agent(0)); time.sleep(.5)
    check('and the one before has its own', value() == before, repr(before), repr(value()))

    beside(); time.sleep(.3)
    check('beside it again, it goes', away(), shown())
    at = len(said()); tap(agent(3)); time.sleep(.5)
    check('who only reads another agent is left without it', away() and sight().startswith('4'), sight(), since(at)[:2], shown())
    shot('reading')
    beside()
    tap(agent(4))
    FIELD = "document.querySelector('.session-question input')"
    until(lambda: run(f"!!{FIELD}")); time.sleep(.5); beside()
    at = len(said()); tap(FIELD)
    check('a finger on the answer of a question calls it', here(), since(at), shown())
    short()
    field = where(FIELD)
    check('and that stays above it', field[3] + off[1] <= 401, field)
    write('text', '2019')
    check('what it writes is the answer', run(f"{FIELD}.value") == '2019', run(f"{FIELD}.value"), repr(value()))
    shot('question')
    write('key', 0xff0d); time.sleep(1)
    print('Enter as a key answers:', not run(f"!!{FIELD}"), flush=True)
    tap(agent(7)); tap(LINE); write('text', 'Sent by finger')
    write('key', 0xff0d); time.sleep(1)
    print('Enter as a key sends:', repr(value()), flush=True)
    if value():
        tap("document.getElementById('send')")
    check('Enter sends it', value() == '' and 'Sent by finger' in run("document.getElementById('log').innerText"), repr(value()))

    tap(LINE); write('text', 'Sent by its button'); was = shown()['visible']
    tap("document.getElementById('send')"); time.sleep(.5)
    check('and its button too', value() == '' and 'Sent by its button' in run("document.getElementById('log').innerText"), repr(value()))
    print('after the button: keyboard', was, '->', shown()['visible'], flush=True)
    beside(); tap("document.getElementById('send')")
    check('which calls no keyboard by itself', away(), shown())
    beside(); tap(LINE, mouse)
    check('nor does a mouse on the line', away(), shown())
    child.terminate()
    child.wait(10)


with demo.up():
    main()
print('WRONG', bad, flush=True)
# The objects of the finger do not outlive their connection.
os._exit(bool(bad))
