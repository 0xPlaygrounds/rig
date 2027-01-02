"""Chromium input against the shipped page. Only the session replies are fixtures."""
import functools
import http.server
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

UI = Path(__file__).resolve().parents[3] / 'crates/rig-cli/web/ui'
RIG = '''
globalThis.sent = []
globalThis.asked = []
const fields = Array.from({ length: 18 }, (_, i) => ({ path: ['trial', `flag_${i}`],
  kind: 'switch', default: false, description: `Option ${i}` }))
let revision = 'r1'
globalThis.rig = {
  listen: receive => { globalThis.hear = receive },
  send: message => sent.push(structuredClone(message)),
  call: async (target, request) => {
    asked.push([target, structuredClone(request)])
    switch (request.op) {
      case 'question': return { question: globalThis.question }
      case 'answer': globalThis.question = null; return {}
      case 'commands': return { commands: [{ name: '/inspect', args: true, help: 'Which file?' }] }
      case 'run': return { notices: ['File inspected'] }
      case 'complete': return { start: request.text.lastIndexOf('@'), more: false,
        items: ['a.rs', 'b.rs'].map(path => ({ path, text: '@' + path, folder: false })) }
      case 'terminal': return { terminal: target === 'shell' ? { id: 'tty1', name: 'Build', text: '$ ready' } : null }
      case 'set':
        fields.find(field => field.path.join('.') === request.path.join('.')).value = request.value
        revision = 'r2'
        break
      case 'settings': if (globalThis.denied) throw { text: 'No access' }; if (request.revision === revision) return {}; break
      default: return { calls: [], finished: [], question: null, picker: null }
    }
    return { changes: true, revision, sections: [{ name: 'Trial', fields }] }
  },
}
'''


def agent(target, number=0, of=None, state='Done', turn=None):
    return dict(target=target, name=target, number=number, of=of, group='g', node='here',
                session='s', state=state, status=state, turn=turn, busy=turn is not None)


def world(page, turn):
    agents = [agent('main', 1, state='Working', turn=turn), agent('second', 2),
              agent('child', of='main'), agent('asks', of='child', state='Waiting'), agent('shell', 3)]
    page.evaluate('message => hear([message])', dict(t='world', nodes=[dict(name='here')], agents=agents, companion=None))


def chat(page, *rows):
    page.evaluate('message => hear([message])', dict(t='chat', target='main', rows=rows, first=0, place='', pending=[]))


def home(page):
    fox = page.locator('#fox')
    fox.wait_for()
    box = fox.bounding_box()
    pictures = []
    # With reduced motion the gaze is drawn synchronously and nothing else animates.
    for x in [50, 950, 50]:
        page.mouse.move(x, box['y'] + box['height'] / 2)
        pictures.append(fox.evaluate('canvas => canvas.toDataURL()'))
    assert pictures[0] != pictures[1] and pictures[0] == pictures[2]
    page.locator('#stop').hover()
    page.mouse.down()
    world(page, 'new')
    page.mouse.up()
    stops = page.evaluate("sent.filter(m => m.t === 'stop')")
    assert stops == [dict(t='stop', target='main', turn='old')], stops


def conversation(page):
    chat(page, dict(id='job', kind='tool', text='line\n' * 12,
                    call=dict(tool='probe', arguments='{}', status='done')))
    head = page.locator('.tool .head')
    output = page.locator('.tool .output')
    assert output.evaluate('node => node.scrollHeight > node.clientHeight')
    head.press('Space')
    assert head.get_attribute('aria-expanded') == 'true' and output.evaluate('node => node.scrollHeight === node.clientHeight')
    head.press('Space')
    assert head.get_attribute('aria-expanded') == 'false'

    chat(page, dict(id='long', kind='user', text='reading\n' * 80))
    log = page.locator('#log')
    log.hover()
    # Hold back native scrolling for the first notch. A reply arrives before a scroll event.
    log.evaluate('''node => node.addEventListener('wheel', event => {
      event.preventDefault()
      globalThis.notch = node.scrollTop
    }, { passive: false, once: true })''')
    page.mouse.wheel(0, -100)
    page.wait_for_function('globalThis.notch > 0')
    top, before, after, gap = log.evaluate('''node => {
      const before = node.scrollTop
      hear([{t: 'rows', at: 1, rows: [{kind: 'user', id: 'new', text: 'later\\n'.repeat(20)}]}])
      return [notch, before, node.scrollTop, node.scrollHeight - node.clientHeight - node.scrollTop]
    }''')
    assert top == before and abs(after - top) <= 1 and gap > 100, (top, before, after, gap)


def choose(page, name):
    page.keyboard.press('Control+b')
    row = page.locator('#list [role=option]').filter(has_text=name)
    at = row.evaluate('node => [...node.parentElement.querySelectorAll("[role=option]")].indexOf(node)')
    for _ in range(at // 8):
        page.keyboard.press('PageDown')
    for _ in range(at % 8):
        page.keyboard.press('ArrowDown')
    assert row.get_attribute('aria-selected') == 'true', name
    page.keyboard.press('Enter')


def commands(page):
    line = page.locator('#line textarea:visible')
    choose(page, '/inspect')
    panel = page.locator('.session-command')
    assert panel.locator('input').input_value() == '/inspect '
    panel.locator('input').fill('/inspect b.rs')
    panel.get_by_role('button', name='Run').click()
    assert panel.locator('.reply').inner_text() == 'File inspected'
    panel.get_by_role('button', name='Close').click()
    assert not panel.count() and line.evaluate('node => document.activeElement === node')
    runs = page.evaluate("asked.filter(([, r]) => r.op === 'run')")
    assert runs == [['main', dict(op='run', line='/inspect b.rs')]], runs
    assert not line.input_value() and not page.evaluate("sent.some(m => ['prompt', 'draft'].includes(m.t))")


def settings(page):
    choose(page, 'settings')
    selected = page.locator('dialog.settings [aria-selected=true]')
    assert selected.locator('b').inner_text() == 'Flag 0'
    for key, index in [('PageDown', 8), ('PageDown', 16), ('PageUp', 8), ('ArrowUp', 7)]:
        page.keyboard.press(key)
        assert selected.locator('b').inner_text() == f'Flag {index}', key
    # Space in the search field goes to the selected switch, not into the query.
    page.keyboard.press('/')
    search = page.locator('dialog.settings input[type=search]')
    assert search.evaluate('node => node === document.activeElement')
    page.keyboard.press('Space')
    edits = page.evaluate("asked.filter(([, r]) => r.op === 'set')")
    assert edits == [['main', dict(op='set', revision='r1', path=['trial', 'flag_7'], value=True)]], edits
    assert not search.input_value() and selected.get_by_role('switch').get_attribute('aria-checked') == 'true'
    page.locator('dialog.settings').get_by_text('Flag 6', exact=True).click()
    assert selected.locator('b').inner_text() == 'Flag 6'
    page.keyboard.press('Escape')
    assert not page.locator('dialog.settings').count()
    page.evaluate('globalThis.denied = true')
    choose(page, 'settings')
    page.get_by_text('No access', exact=True).wait_for()
    page.get_by_role('button', name='Close', exact=True).click()
    assert not page.locator('dialog').count()


def questions(page):
    page.evaluate("globalThis.question = { id:'tree', title:'Tree', text:'Which?', free:true, allowed:true, choices:[] }")
    field = page.get_by_placeholder('Your answer')
    field.fill('ash')
    field.press('Escape')
    assert page.locator('#line textarea:visible').evaluate('e => e === document.activeElement')
    assert not page.evaluate("asked.some(([,r]) => r.op === 'answer')")
    field.press('Enter')
    answers = page.evaluate("asked.filter(([,r]) => r.op === 'answer')")
    assert answers == [['main', dict(op='answer', question='tree', choices=[], text='ash')]], answers
    assert not field.count()


def completion(page):
    line = page.locator('#line textarea:visible')
    line.click()
    line.press_sequentially('read @')
    assert line.input_value() == 'read @', line.input_value()
    assert page.evaluate("asked.some(([, r]) => r.op === 'complete')"), page.evaluate('asked.slice(-5)')
    files = page.get_by_role('listbox', name='Files')
    files.get_by_role('option', name='b.rs').hover()
    page.mouse.down()
    assert line.input_value() == 'read @'
    page.mouse.up()
    assert line.input_value() == 'read @b.rs '
    assert not files.count() and line.evaluate('node => node === document.activeElement')
    page.keyboard.type('now')
    assert line.input_value() == 'read @b.rs now'


def history(page):
    chat(page, dict(id='m1.0', kind='user', text='first question'))
    line = page.locator('#line textarea:visible')
    line.press('ArrowUp')
    assert line.input_value() == 'first question'
    line.press('ArrowDown')
    assert line.input_value() == ''


def destinations(page):
    page.locator('#menu').click()
    page.keyboard.press('Tab')
    assert page.evaluate("sent.at(-1).target") == 'child'
    choose(page, 'helper before')
    assert page.evaluate("sent.at(-1).target") == 'main'
    shown = ['child','main']
    for key, target in [('Alt+ArrowDown', 'second'), ('Alt+ArrowUp', 'main'),
                        ('Shift+F7', 'child'), ('Shift+F6', 'main'), ('F8', 'asks')]:
        page.keyboard.press(key)
        shown.append(target)
        actual = page.evaluate("sent.filter(m => m.t === 'show').map(m => m.target)")
        assert actual == shown, (key, actual)
    assert page.locator('#kin [aria-current=true] .name').inner_text() == 'asks'


def terminal(page):
    page.keyboard.press('Alt+3')
    root = page.locator('.held-terminal')
    assert root.locator('.output').inner_text() == '$ ready'
    assert root.evaluate('node => node === document.activeElement')
    page.wait_for_function("asked.some(([, r]) => r.op === 'terminal_size')")
    size = "asked.findLast(([, r]) => r.op === 'terminal_size')"
    target, first = page.evaluate(size)
    assert target == 'shell' and first['id'] == 'tty1' and first['cols'] > 0 and first['rows'] > 0, first
    page.set_viewport_size(dict(width=720, height=540))
    page.wait_for_function(f"first => {size}[1].cols < first.cols && {size}[1].rows < first.rows", arg=first)
    target, smaller = page.evaluate(size)
    assert target == 'shell' and smaller['id'] == 'tty1' and smaller['cols'] > 0 and smaller['rows'] > 0, smaller

    # Observe the shortcut after the terminal handler, then supply the paste without OS clipboard access.
    root.evaluate('''node => node.addEventListener('keydown', event => {
      if (event.key === 'V' && event.ctrlKey && event.shiftKey) {
        globalThis.allowedPaste = !event.defaultPrevented
        event.preventDefault()
      }
    })''')
    page.keyboard.press('Escape')
    page.keyboard.press('Space')
    page.keyboard.press('Control+Shift+V')
    assert page.evaluate('globalThis.allowedPaste')
    text = 'two lines\nwith spaces λ'
    consumed = root.evaluate('''(node, text) => {
      const clipboardData = new DataTransfer()
      clipboardData.setData('text/plain', text)
      clipboardData.setData('text/html', '<b>different</b>')
      return !node.dispatchEvent(new ClipboardEvent('paste', { clipboardData, bubbles: true, cancelable: true }))
    }''', text)
    assert consumed
    page.keyboard.press('Enter')
    inputs = page.evaluate("asked.filter(([, r]) => ['terminal_key', 'terminal_paste'].includes(r.op))")
    assert inputs == [['shell', dict(op='terminal_key', id='tty1', key='esc')],
                      ['shell', dict(op='terminal_key', id='tty1', key='space')],
                      ['shell', dict(op='terminal_paste', id='tty1', text=text)],
                      ['shell', dict(op='terminal_key', id='tty1', key='Enter')]], inputs


def trial():
    serve = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(UI))
    http.server.SimpleHTTPRequestHandler.log_message = lambda *_: None
    with http.server.ThreadingHTTPServer(('127.0.0.1', 0), serve) as server, sync_playwright() as play:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        browser = play.chromium.launch()
        page = browser.new_page(viewport=dict(width=1000, height=760), reduced_motion='reduce')
        errors = []
        page.set_default_timeout(5000)
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.add_init_script(RIG)
        page.goto(f'http://127.0.0.1:{server.server_port}/index.html')
        page.wait_for_function('!!globalThis.hear')
        world(page, 'old')
        chat(page)
        for check in (home, conversation, commands, settings, questions, completion, destinations, terminal):
            check(page)
            assert not errors, errors
            print('ok', check.__name__, flush=True)
        # Without the optional line part the page still owns plain Up and Down.
        page.route('**/parts.js', lambda route: route.fulfill(content_type='text/javascript', body='export const parts = []'))
        page.reload()
        page.wait_for_function('!!globalThis.hear')
        world(page, None)
        history(page)
        assert not errors, errors
        print('ok history')
        browser.close()
        server.shutdown()


if __name__ == '__main__':
    trial()
