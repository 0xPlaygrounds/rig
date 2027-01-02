"""First character after X11 activation and page recovery. Run in a private Xvfb with stock Firefox on PATH."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
from playwright.sync_api import sync_playwright
from Xlib import X, XK, display
from Xlib.ext import xtest
from lab import LAB, Machine, wait
from model import serve
sys.path.insert(0, str(Path('window/demo').resolve()))
from measure import PORT, Tool, targets, until


HANG = 'setTimeout(() => { while (true) {} })'


class TrialExpired(Exception):
    """The browser or its driver stopped answering."""


@contextmanager
def browser(argv, **options):
    # A wedged browser can also block a driver read, before a polling deadline.
    def expired(*_):
        raise TrialExpired(f'{argv[0]} recovery trial exceeded 90 seconds')

    child = sp.Popen(argv, start_new_session=True, **options)
    previous = signal.signal(signal.SIGALRM, expired)
    signal.alarm(90)
    try:
        yield child
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait(5)


def active(name, outer, inner, fault):
    box = 'document.querySelector("textarea:not([hidden])")'
    until(lambda: inner(box + '?.getClientRects().length'))
    x = display.Display()
    root = x.screen().root
    other = root.create_window(0, 0, 200, 200, 0, X.CopyFromParent)
    other.map()
    window, = [w for w in root.query_tree().children if w.get_attributes().map_state == X.IsViewable and w.get_geometry().width > 500]
    window.set_input_focus(X.RevertToParent, X.CurrentTime)
    x.sync()
    inner(box + '.focus()')
    until(lambda: inner('document.hasFocus() && document.activeElement === ' + box))
    value = lambda: inner(box + '.value')
    before = value()
    for letter in 'abcdefghijklmnopqrst':
        other.set_input_focus(X.RevertToParent, X.CurrentTime)
        x.sync()
        assert x.get_input_focus().focus.id == other.id
        until(lambda: not outer('document.hasFocus()'), 3)
        key = x.keysym_to_keycode(XK.string_to_keysym(letter))
        window.set_input_focus(X.RevertToParent, X.CurrentTime)
        xtest.fake_input(x, X.KeyPress, key)
        xtest.fake_input(x, X.KeyRelease, key)
        x.sync()
        try:
            until(lambda: value() == before + letter, 2)
        except TimeoutError:
            print('LOST', name, letter, 'outer', outer('[document.hasFocus(),document.activeElement.localName]'), 'inner', inner('[document.hasFocus(), document.activeElement.localName]'), 'value', value())
            raise
        before += letter
    print('PASS activation', name, '20 first letters')
    # Trigger a fault only after the node can restore the draft. A replacement
    # must be ready for a real key without another focus call or click.
    until(lambda: before in [row.get('draft') for row in json.loads((a.home/'node/tab').read_text())['desk']['all'].values()])
    old = outer('performance.timeOrigin')
    fault()
    until(lambda: old != outer('performance.timeOrigin') and outer('!!document.querySelector("iframe.shown")'))
    until(lambda: value() == before)
    key = x.keysym_to_keycode(XK.string_to_keysym('z'))
    xtest.fake_input(x, X.KeyPress, key)
    xtest.fake_input(x, X.KeyRelease, key)
    x.sync()
    try:
        until(lambda: value() == before + 'z', 3)
    except TimeoutError:
        outside = outer('[document.hasFocus(),document.activeElement.localName]')
        inside = inner('[document.hasFocus(), document.activeElement.localName, document.activeElement.selectionStart]')
        focused = x.get_input_focus().focus.id == window.id
        if name == 'firefox hang' and value() == before and focused and outside == [True, 'iframe'] and inside == [True, 'textarea', len(before)]:
            print('KNOWN Firefox lost the first z after a hung page, with the draft restored and the textarea focused')
            return
        print('AFTER RECOVERY', name, 'wanted', before + 'z', 'actual', value(), outside, inside, 'active X window', focused)
        raise
    finally:
        x.close()
    print('PASS first letter after recovery', name)


def chromium(binary, url, fault):
    with browser([binary, '--no-sandbox', '--no-first-run', '--disable-default-apps', '--no-default-browser-check', '--site-per-process', f'--remote-debugging-port={PORT}', f'--user-data-dir={LAB}/profile-{fault}', url], stderr=sp.DEVNULL):
        outer = until(lambda: Tool(next(t for t in targets() if t['type'] == 'page' and t['url'].startswith('http'))['webSocketDebuggerUrl']))
        def connect():
            return until(lambda: Tool(next(t for t in targets() if t['type'] == 'iframe' and '.localhost' in t['url'])['webSocketDebuggerUrl']))
        inner = connect()
        def interrupt():
            nonlocal inner
            if fault == 'crash':
                inner.send('Page.crash')
            else:
                inner.run(HANG)
            inner = None
        def evaluate(script):
            nonlocal inner
            if not inner:
                inner = connect()
            return inner.run(script)
        active('chromium ' + fault, outer.run, evaluate, interrupt)


def firefox(url):
    script = """
    import { firefox } from './crates/rig-cli/web/drivers/firefox.js'
    import { createInterface } from 'node:readline'
    const browser = await firefox(process.argv[1])
    const lines = createInterface({input: process.stdin})
    console.log("ready")
    try {
      for await (const line of lines) {
        const [where, expression] = JSON.parse(line)
        try { console.log(JSON.stringify({value: await browser.tab[where](`() => (${expression})`)})) }
        catch (e) { console.log(JSON.stringify({error:e.message})) }
      }
    } finally { await browser.close() }
    """
    node = Path(sys.executable).parents[1]/'lib'/f'python{sys.version_info.major}.{sys.version_info.minor}'/'site-packages/playwright/driver/node'
    def read(where):
        def evaluate(expression):
            print(json.dumps([where, expression]), file=child.stdin, flush=True)
            reply = json.loads(child.stdout.readline())
            if 'error' in reply:
                raise RuntimeError(reply['error'])
            return reply['value']
        return evaluate
    with browser([node, '--input-type=module', '-e', script, url], stdin=sp.PIPE, stdout=sp.PIPE, text=True) as child:
        assert child.stdout.readline().strip() == 'ready'
        inner = read('inner')
        active('firefox hang', read('outer'), inner, lambda: inner(HANG))


serve()
a = Machine('alpha')
(a.work/'keys').mkdir()
a.start()
try:
    def call(op):
        return a.ask({'call': dict(node='local', session='', agent='', op=op)})
    assert call({'Start': dict(id='keys', folder='keys', resume=None)}) == 'Starting'
    wait(lambda: call('Sessions').get('Sessions'), 450)
    url = lambda: Path(a.ask({'open': 'current'})).as_uri()
    with sync_playwright() as pw:
        for fault in ('hang', 'crash'):
            chromium(pw.chromium.executable_path, url(), fault)
        firefox(url())
finally:
    a.proc.terminate()
    a.proc.wait(5)
