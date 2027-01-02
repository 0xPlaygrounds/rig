"""Exercise the window's own keys in Chromium. Only the other side of rig is simulated."""
import functools, http.server, threading
from pathlib import Path
from playwright.sync_api import sync_playwright
from input_keys import choose

UI = Path(__file__).resolve().parents[3] / 'crates/rig-cli/web/ui'
RIG = '''
globalThis.sent = []; globalThis.asked = []
globalThis.rig = {
  listen: receive => { globalThis.hear = receive },
  send: message => sent.push(structuredClone(message)),
  call: async (target, request) => {
    asked.push([target, JSON.parse(JSON.stringify(request))])
    if (request.op === 'commands' && globalThis.simulateOlderOwner) throw { why: 'refused' }
    if (request.op === 'writing') return { keys: {}, before: [] }
    if (request.op === 'model_options') return { effort: 'low', efforts: ['low', 'high'] }
    if (request.op === 'commands') return { commands: [{ name: '/echo', args: true, help: 'What to repeat' }] }
    return { notices: [], work: [], question: null, sections: [] }
  }
}
'''


def agent(number):
    state = 'Waiting' if number == 6 else 'Done'
    return dict(target=f'a{number}', name=f'agent {number}', number=number, node='here', group='g',
                session='s', status=state, state=state, unseen=number == 3, old=False, busy=False,
                fox=None, turn=None, of=None, about=None)


def keys(page, *sequence):
    for key in sequence:
        page.keyboard.press(key)


def actions(page):
    return page.evaluate("sent.splice(0).filter(it => it.t !== 'place')")


def requests(page, op):
    return page.evaluate('op => asked.filter(([, request]) => request.op === op)', op)


def shown(page, number):
    sent = actions(page)
    assert sent == [{'t': 'show', 'target': f'a{number}'}], sent
    assert page.locator('#agents [aria-current=true] .name').inner_text() == f'{number}:agent {number}'


def destinations(page):
    for menu in (False, True):
        for number in (2, 3, 4, 5, 6, 7, 8, 9, 1):
            if not menu:
                keys(page, f'Control+{number}')
            else:
                keys(page, 'Control+b', str(number))
            shown(page, number)
    keys(page, 'Control+b', '[')
    shown(page, 11)
    keys(page, 'Control+b', ']')
    shown(page, 1)
    keys(page, 'Control+b', 'a')
    shown(page, 6)  # A waiting agent takes priority over unread messages.
    keys(page, 'Control+b', 'a')
    shown(page, 3)
    keys(page, 'Control+b', 'Backspace')
    shown(page, 6)
    keys(page, 'Control+7')
    shown(page, 7)
    keys(page, 'Control+6')
    shown(page, 6)
    keys(page, 'F8')
    shown(page, 3)
    keys(page, 'F9')
    assert requests(page, 'session') == [['a3', {'op': 'session', 'action': 'close', 'sure': False}]]
    shown(page, 4)


def zoom(page):
    for shortcut, by in [('Shift+Equal', 1), ('=', 1), ('-', -1), ('0', 0)]:
        for sequence in [(f'Control+{shortcut}',), ('Control+b', shortcut)]:
            keys(page, *sequence)
            sent = actions(page)
            assert sent == [{'t': 'zoom', 'by': by}], (sequence, sent)


def window(page):
    keys(page, 'Control+b', 'd')
    assert actions(page) == [{'t': 'desktop'}]
    keys(page, 'Control+b', 'b')
    assert page.locator('#why').inner_text() == 'No agent has changed the page.'
    assert not actions(page)
    keys(page, 'Escape')
    page.evaluate("hear([{t: 'versions', back: true}])")
    keys(page, 'Control+b', 'b')
    assert actions(page) == [{'t': 'back'}]
    keys(page, 'Control+b', 'v')
    assert actions(page) == [{'t': 'companion', 'target': 'a1'}]
    assert 'go to agent 1 now' in page.locator('#confirmation').inner_text()
    keys(page, 'Control+b', 'f')
    assert page.locator('#foxes article:visible').count() == 9
    keys(page, 'Escape')
    assert page.locator('#foxes').is_hidden() and page.locator('#line textarea:visible').count() == 1


def workspaces(page):
    for key, action in [('w', 'pick'), ('Shift+BracketRight', 'next'), ('Shift+BracketLeft', 'prev'), ('Shift+KeyW', 'local')]:
        keys(page, 'Control+b', key)
        assert requests(page, 'run') == [['a1', {'op': 'run', 'line': f'/workspace {action}'}]]
        page.evaluate('asked.length = 0')
    assert not actions(page)


def navigation(page):
    keys(page, 'Control+b', 'Shift+KeyT')
    active = page.locator('.agent-switch [aria-selected=true]')
    for key, number in [('ArrowDown', 2), ('PageDown', 10), ('ArrowUp', 9), ('PageUp', 1)]:
        keys(page, key)
        assert f'/ agent {number} ' in active.inner_text(), (key, active.inner_text())
    keys(page, 'Escape')
    assert page.locator('.agent-switch').count() == 0 and not actions(page)
    keys(page, 'Control+b', 'Shift+KeyT', 'PageDown', 'ArrowUp', 'Enter')
    shown(page, 8)


def commands(page):
    keys(page, 'Control+b')
    selected = page.locator('#list [aria-selected=true]')
    for key, index in [('ArrowDown', 1), ('PageDown', 9), ('ArrowUp', 8), ('PageUp', 0)]:
        keys(page, key)
        assert selected.evaluate('row => [...row.parentNode.querySelectorAll("[role=option]")].indexOf(row)') == index, key
    keys(page, 'ArrowDown', 'Enter')
    shown(page, 2)
    keys(page, 'Control+b', 't')
    assert page.get_by_label('New agent name').is_visible()
    page.keyboard.type('discarded')
    keys(page, 'Escape')
    assert page.locator('.new-agent').count() == 0 and not requests(page, 'create_agent')
    choose(page, 'reasoning effort')
    assert page.get_by_label('Reasoning effort').get_attribute('placeholder') == 'low'
    page.keyboard.type('high')
    keys(page, 'Enter')
    assert requests(page, 'model') == [['a2', {'op': 'model', 'effort': 'high'}]]
    choose(page, 'echo')
    page.keyboard.type('hello')
    page.locator('.session-command').get_by_role('button', name='Run').click()
    assert requests(page, 'run') == [['a2', {'op': 'run', 'line': '/echo hello'}]]
    assert not actions(page)


def foxes(page):
    keys(page, 'Control+b', 'f')
    root = page.locator('#foxes')
    button = lambda name: root.get_by_role('button', name=name, exact=True).first
    generation = root.locator('h2')
    button('Show me nine others').click()
    assert generation.inner_text() == 'Foxes, generation 2'
    button('Back').click()
    assert generation.inner_text() == 'Foxes, generation 1'
    face = root.locator('canvas').first
    image = lambda canvas: canvas.evaluate('node => node.toDataURL()')
    box = face.bounding_box()
    views = []
    for x in [2, box['width'] - 2, 2]:
        face.hover(position=dict(x=x, y=box['height']/2))
        views.append(image(face))
    assert views[0] == views[2] != views[1]
    face.dispatch_event('pointerdown')
    assert image(face) != views[2]
    button('Keep').click()
    assert button('Kept').get_attribute('aria-pressed') == 'true'
    wild = root.get_by_label('How wild the kits are')
    wild.press('End')
    assert wild.input_value() == '100'
    button('Breed the next nine').click()
    cards = root.locator('article')
    assert cards.count() == 9 and 'stayed' in cards.first.inner_text()
    assert 'kit of Ink' in cards.nth(1).inner_text()
    button('Start over').click()
    assert generation.inner_text() == 'Foxes, generation 1' and button('Back').is_disabled()
    assert 'the original' in cards.first.inner_text()
    button('Close').click()
    assert root.is_hidden()
    keys(page, 'Control+b', 'f')
    cards.nth(1).get_by_role('button').click()
    button('Give her to this session').click()
    assert root.is_hidden()
    keys(page, 'Control+b', 'f')
    button('Start over').click()
    button('Close').click()
    keys(page, 'Control+b', 'f')
    assert 'the fox of this session' in cards.first.inner_text()


def fresh(page):
    keys(page, 'Control+b', 't')
    assert not requests(page, 'session')
    assert 'older Rig' in page.locator('.new-agent').inner_text()
    keys(page, 'Enter')
    assert requests(page, 'session') == [['a1', {'op': 'session', 'action': 'fresh', 'sure': False}]]


def selection(page):
    page.evaluate('''() => {
      hear([{t:'chat', target:'a1', first:0, place:'', pending:[], rows:[{id:'first',kind:'user',text:'reading'}]}])
      const line = document.createElement('div')
      line.dataset.id = 'selection'
      line.innerHTML = '<p>See <b>src/ink.rs</b> here</p><p>another line</p>'
      document.querySelector('.chat:not([hidden])').append(line)
      window.addEventListener('copy', event => { globalThis.copied = event.clipboardData.getData('text/plain') })
    }''')
    text = page.locator('[data-id=selection] b')
    for count, expected in [(2, 'src/ink.rs'), (3, 'See src/ink.rs here'), (4, 'See src/ink.rs here\n\nanother line')]:
        page.evaluate('globalThis.copied = null')
        text.click(click_count=count)
        selected, copied = page.evaluate('[getSelection().toString(), copied]')
        assert selected == copied and selected.strip() == expected, (count, selected, copied)
    assert page.locator('#copied').inner_text().startswith('Copied ')
    assert page.evaluate('''() => {
      const dataTransfer = new DataTransfer()
      dataTransfer.items.add(new File(['text'], 'note.txt'))
      return !document.dispatchEvent(new DragEvent('dragover', { dataTransfer, cancelable:true }))
    }''')
    assert not requests(page, 'put')


def main():
    serve = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(UI))
    http.server.SimpleHTTPRequestHandler.log_message = lambda *_: None
    with http.server.ThreadingHTTPServer(('127.0.0.1', 0), serve) as server, sync_playwright() as play:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        browser = play.chromium.launch()
        for trial in (destinations, zoom, window, workspaces, navigation, commands, foxes, fresh, selection):
            errors = []
            page = browser.new_page(reduced_motion='reduce')
            page.set_default_timeout(5000)
            page.on('pageerror', lambda error: errors.append(str(error)))
            if trial == fresh:
                page.add_init_script('globalThis.simulateOlderOwner = true')
            page.add_init_script(RIG)
            page.goto(f'http://127.0.0.1:{server.server_port}/index.html')
            page.wait_for_function('() => !!globalThis.hear')
            page.evaluate('messages => hear(messages)', [
                dict(t='world', nodes=[dict(name='here', why=None)], agents=[agent(i) for i in range(1, 12)], companion=None),
                dict(t='chat', target='a1', rows=[], first=0, place='', pending=[]),
            ])
            trial(page)
            assert not errors, errors
            page.close()
            print('ok   ', trial.__name__, flush=True)
        browser.close()
        server.shutdown()


if __name__ == '__main__':
    main()
