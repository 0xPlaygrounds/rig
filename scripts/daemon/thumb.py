"""The page on a handheld, by finger: 1000 by 560, and with the lower half under a keyboard. What can be pressed is measured, and pictured into SHOTS."""
import functools, http.server, os, sys, threading
from pathlib import Path
from playwright.sync_api import sync_playwright

OUT = Path(os.environ.get('SHOTS', '.'))
# About 5.8 mm on his screen, which has 7.5 of these to the mm.
LEAST = int(os.environ.get('LEAST', 40))
UI = Path(__file__).resolve().parents[2] / 'crates/rig-cli/web/ui'

MEASURE = '''() => {
  const open = [...document.querySelectorAll('dialog[open]')].at(-1)
  const all = [...(open ?? document).querySelectorAll('button, select, input, textarea, [role=option], label, summary, a')].filter(it => it.checkVisibility({ visibilityProperty: true }))
  const found = []
  for (const it of all) {
    it.scrollIntoView({ block: 'nearest' })
    const box = it.getBoundingClientRect(), x = box.x + box.width / 2, y = box.y + box.height / 2
    const mine = at => { const hit = document.elementFromPoint(x, at); return !!hit && (it.contains(hit) || hit.closest('label')?.contains(it)) }
    if (!mine(y)) { found.push([it.localName, it.id || it.className || it.type, (it.ariaLabel || it.textContent || it.placeholder || '').trim().slice(0, 30), 0, 0]); continue }
    let [up, down] = [y, y]
    while (up > 0 && y - up < 60 && mine(up - 1)) up--
    while (down < innerHeight && down - y < 60 && mine(down + 1)) down++
    let [left, right] = [x, x]
    const beside = at => { const hit = document.elementFromPoint(at, y); return !!hit && it.contains(hit) }
    while (left > 0 && x - left < 60 && beside(left - 1)) left--
    while (right < innerWidth && right - x < 60 && beside(right + 1)) right++
    found.push([it.localName, it.id || it.className || it.type, (it.ariaLabel || it.textContent || it.placeholder || '').trim().slice(0, 30), Math.round(down - up) + 1, Math.round(right - left) + 1])
  }
  return found
}'''
LOOKS = '''() => { const it = id => document.querySelector(id)?.getBoundingClientRect(), log = it('#log'), line = it('#line')
  return { high: innerHeight, log: Math.round(log.height), line: [Math.round(line.top), Math.round(line.bottom)], foot: Math.round(innerHeight - line.top) } }'''

RIG = '''
const wait = { question: { question: { id: 'q', title: 'Which photos can go?', text: 'Name the year, or choose one of these.', allowed: true, multiple: false, multiline: false, free: true, initial: null, choices: [['one', 'Those of last year'], ['two', 'All that are blurred'], ['three', 'None of them']].map(([id, label]) => ({ id, label, checked: false, more: null })) } } }
const field = (name, more) => ({ path: ['retry', name], description: 'What ' + name + ' is for, in a sentence', default: null, ...more })
globalThis.rig = { send() {}, listen: hear => { globalThis.hear = hear }, call: async (target, request) => {
  const answers = {
    commands: { commands: [['/help', 'Shows what there is', false], ['/model', 'Another model', true], ['/compact', 'Makes the conversation short', false], ['/agents', 'Who is there', true], ['/plugins', 'What is switched on', false], ['/quit', 'Ends this session', false]].map(([name, help, args]) => ({ name, help, args })) },
    complete: { more: false, start: 0, items: [...Array(14).keys()].map(n => ({ path: `src/part-${n}.rs`, text: `@src/part-${n}.rs`, folder: false })) },
    writing: { keys: {}, before: [] }, work: { work: [] }, run: { notices: ['/help   Shows what there is', '/model  Another model'] },
    model_options: { model: 'demo/one', models: ['demo/one', 'demo/two'], effort: 'high', efforts: ['low', 'high'] },
    question: globalThis.asks ? wait.question : { question: null },
    picker: { picker: globalThis.picks ? { id: 'p', revision: '1', title: 'Models', selected: '0', items: [...Array(9).keys()].map(n => ({ id: String(n), label: `demo/model-${n}`, detail: [['Price', `$${n}`]] })) } : null },
    settings: { changes: true, revision: 'one', sections: [{ name: 'retry', description: 'What is tried again', fields: [field('limit', { kind: 'number', default: 4 }), field('active', { kind: 'switch', default: false }), field('token', { kind: 'text', secret: true }), field('pause', { kind: 'number', default: 2 })] }] },
    session: { model: 'demo/one', models: ['demo/one', 'demo/two'], folder: '/home/me', asks: request.action === 'end' ? { agents: 1, work: 0 } : undefined },
    put: { at: 9e9, id: 'sealed' },
  }
  return structuredClone(answers[request.op] ?? {})
} }
'''


def begin(page):
    def agent(target, name, number=0, of=None, state='Done', **more):
        return {'target': target, 'node': 'here', 'group': target[0], 'fox': None, 'session': 's' + target[0], 'name': name, 'status': state.lower(), 'state': state, 'busy': state == 'Working', 'turn': None, 'old': False,
                'of': of, 'number': number, 'unseen': False, 'about': {'model': 'demo/one', 'effort': 'high', 'since': 0, 'doing': 'reading', 'context': 41}, **more}
    agents = [agent('a', 'garden', 1, state='Working', turn='t'), agent('b', 'letters to the council', 2), agent('c', 'photos', 3, state='Waiting'), agent('d', 'taxes', 4), agent('a1', 'reads the plan', of='a', state='Working'), agent('a2', 'looks for seeds', of='a')]
    rows = [(kind, text) for n in range(6) for kind, text in (('user', f'What about bed {n + 1}?'), ('agent', f'Bed {n + 1} gets the sun until noon. Lettuce and radish do well there, and the beans can climb along the fence behind it.'))]
    page.evaluate('messages => hear(messages)', [
        {'t': 'world', 'nodes': [{'name': 'here', 'why': None}], 'agents': agents, 'companion': 'b'}, {'t': 'machines', 'peers': []}, {'t': 'versions', 'back': False},
        {'t': 'chat', 'target': 'a', 'rows': [{'kind': kind, 'id': str(n), 'text': text} for n, (kind, text) in enumerate(rows)], 'first': 0, 'place': '', 'pending': []}])
    page.wait_for_timeout(300)


def menu(words):
    def opens(page):
        page.locator('#menu').tap()
        if words:
            page.locator('#list [role=option]').filter(has_text=words).first.tap()
    return opens


def types(words):
    return lambda page: page.locator('#line textarea:visible').press_sequentially(words)


def asked(what):
    def opens(page):
        page.evaluate(f'globalThis.{what} = true')
        page.locator('#agents button').nth(2).tap()
        page.locator('.session-question, .session-picker').wait_for()
    return opens


def answers(page):
    """The keyboard comes as the field is tapped, and the page is half as high only then."""
    high = page.viewport_size['height']
    page.set_viewport_size({'width': 1000, 'height': 560})
    asked('asks')(page)
    page.locator('.session-question input:not([type])').tap()
    page.set_viewport_size({'width': 1000, 'height': high})
    page.wait_for_timeout(200)
    for what in (page.locator('.session-question input:not([type])'), page.locator('.session-question button')):
        box = what.bounding_box()
        seen = page.evaluate('([x, y]) => document.elementFromPoint(x, y)?.closest(".session-question") !== null', [box['x'] + box['width'] / 2, box['y'] + box['height'] / 2])
        assert seen, 'what one answers with is out of sight'


def attached(page):
    with page.expect_file_chooser() as chooser:
        page.get_by_role('button', name='Attach files').tap()
    chooser.value.set_files([{'name': name, 'mimeType': 'text/plain', 'buffer': b'x'} for name in ('plan.txt', 'seeds.txt')])


VIEWS = {
    'talk': lambda page: None, 'long': types('A long thought that goes on. ' * 12), 'slash': types('/'), 'files': types('see @part'), 'help': types('/help\n'), 'attached': attached,
    'menu': menu(None), 'start': menu('new session'), 'agent': menu('new agent'), 'choose': menu('choose an agent'), 'rename': menu('rename'), 'model': menu('choose the model'), 'end': menu('end the whole'),
    'foxes': menu('foxes'), 'settings': menu('settings'), 'question': asked('asks'), 'answer': answers, 'picker': asked('picks'),
}
serve = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(UI))
http.server.SimpleHTTPRequestHandler.log_message = lambda *_: None
server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), serve)
threading.Thread(target=server.serve_forever, daemon=True).start()
low = []
with sync_playwright() as play:
    for browser in (play.chromium.launch(),):
        for high in (560, 280):
            for name, opens in VIEWS.items():
                context = browser.new_context(viewport={'width': 1000, 'height': high}, has_touch=True, device_scale_factor=1.92)
                page = context.new_page()
                page.on('pageerror', lambda error: print('ERROR', name, error, flush=True))
                page.add_init_script(RIG)
                page.goto(f'http://127.0.0.1:{server.server_port}/index.html')
                page.wait_for_function('() => !!globalThis.hear')
                begin(page)
                try:
                    opens(page)
                    page.wait_for_timeout(350)
                    page.screenshot(path=OUT / f'{name}-{high}.png')
                    print(f'{name} {high}', page.evaluate(LOOKS), flush=True)
                    for kind, which, words, tall, wide in page.evaluate(MEASURE):
                        if min(tall, wide) < LEAST:
                            low.append((name, high, which, words, tall))
                            print('  LOW', tall, wide, kind, which, '|', words, flush=True)
                except Exception as error:
                    print('FAILED', name, high, ' '.join(str(error).split())[:200], flush=True)
                    low.append((name, high, 'failed', '', 0))
                context.close()
print(len(low), 'too low')
sys.exit(bool(low) and 'LEAST' in os.environ)
