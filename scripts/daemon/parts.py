"""The parts of the page for helpers and for the line to write in, in a browser with real keys. What
Rig would say is made up here; what the page shows and sends is checked."""
import functools, http.server, json, os, sys, threading
from pathlib import Path
from playwright.sync_api import sync_playwright

UI = Path(__file__).resolve().parents[2] / 'crates/rig-cli/web/ui'
RIG = '''
globalThis.sent = []; globalThis.asked = []
globalThis.rig = { send: message => sent.push(structuredClone(message)), listen: hear => { globalThis.hear = hear }, call: async (target, request) => {
  asked.push([target, request])
  if (globalThis.unknown > performance.now()) throw { why: 'gone', text: 'That agent is not there any more.' }
  if (request.op === 'writing' && globalThis.late) await new Promise(resolve => setTimeout(resolve, late))
  if (request.op === 'writing') return { keys: { next: 'f7', sub_next: 'f8', close: 'alt+shift+x' }, before: target === 'a' ? ['oldest', 'older\\nof two lines'] : [] }
  if (request.op === 'unsent' && globalThis.lag) await new Promise(resolve => setTimeout(resolve, lag))
  if (request.op === 'unsent') return { texts: request.newest ? [globalThis.waiting?.pop()].filter(Boolean) : (globalThis.waiting ?? []).splice(0) }
  if (request.op === 'complete') {
    if (request.text.endsWith('@slow')) { globalThis.slow = (globalThis.slow ?? 0) + 1; if (slow < 3) return { items: [], more: true, start: request.text.length - 5 } }
    const all = [['src/', '@src/', true], ['src/ink.rs', '@src/ink.rs', false], ['two words.md', '@"two words.md"', false]]
    if (request.text.endsWith('@many')) return { more: false, start: request.text.length - 5, items: [...Array(18).keys()].map(n => ({ path: `many/${n}`, text: `@many/${n}`, folder: false })) }
    const word = /@"?([^@]*)$/.exec(request.text)[1]
    return { more: false, start: request.text.lastIndexOf('@'), items: all.filter(([path]) => path.includes(word === 'slow' ? '' : word)).map(([path, text, folder]) => ({ path, text, folder })) }
  }
  if (globalThis.old && ['commands', 'keep', 'create_agent', 'rename', 'writing'].includes(request.op)) throw { why: 'refused', text: 'This session runs an older Rig.' }
  if (request.op === 'commands' && globalThis.slowly) await new Promise(resolve => setTimeout(resolve, slowly))
  if (request.op === 'commands') return { commands: [['/help', 'Shows what there is', false], ['/model', 'Another model', true], ['/models', 'All of them', false], ['/cd', 'Goes to another home', true]].map(([name, help, args]) => ({ name, help, args })) }
  if (request.op === 'session' && request.action === 'end') return request.sure ? {} : { asks: { agents: 1, work: 0 } }
  // What other parts ask for is not looked at here.
  return { commands: [], notices: [], work: [], question: null, sections: [] }
} }
'''
bad = []


def check(what, ok, seen=''):
    print('ok   ' if ok else 'WRONG', what, '' if ok else seen, flush=True)
    bad.extend([] if ok else [what])


def agent(target, name, number=0, of=None, state='Done', **more):
    return {'target': target, 'node': 'here', 'group': 'g', 'fox': None, 'session': 's', 'name': name, 'status': state, 'state': state, 'busy': state == 'Working',
            'turn': None, 'old': False, 'of': of, 'number': number, 'unseen': False, 'about': None, **more}


def world(page, *agents):
    page.evaluate('message => hear([message])', {'t': 'world', 'nodes': [{'name': 'here', 'why': None}], 'agents': agents, 'companion': None})


PROMPTS = "sent.filter(it => it.t === 'prompt').map(it => it.text)"
RUNS = "asked.filter(([, it]) => it.op === 'run').map(([, it]) => it.line)"

# What begins so comes first, and then what has it in its name, such as the window's own.
MOD = ['/modelAnother model', '/modelsAll of them', '/choose the modelCtrl+B m']


def commands(page, line):
    """What begins with / stays in the line, and the list only looks at it."""
    key, rows, value = page.keyboard.press, page.locator('#paths > div'), line.input_value
    marked = page.locator('#paths > [aria-selected=true]')
    runs, prompts = (lambda: page.evaluate(RUNS)), (lambda: page.evaluate(PROMPTS))
    key('Control+c')
    line.press_sequentially('/mod')
    check('commands are offered after /, the best first', rows.all_inner_texts() == MOD, rows.all_inner_texts())
    check('and the words stay in the line', value() == '/mod')
    key('Enter')
    check('Enter completes what is not whole, and runs nothing', (value(), runs()) == ('/model ', []), (value(), runs()))
    page.keyboard.type('big one')
    key('Enter')
    check('Enter runs a whole one with its words', (value(), runs()) == ('', ['/model big one']), (value(), runs()))
    line.press_sequentially('/mod')
    key('ArrowDown')
    key('Enter')
    check('one that was gone to runs', (value(), runs()[1:]) == ('', ['/models']), (value(), runs()))
    was = prompts()
    for words in ('/home/gsc', '/model/x', '/tmp/plan: here?'):
        line.press_sequentially(words)
        check(f'{words}: no list, and all of it in the line', (rows.count(), value()) == (0, words), (rows.all_inner_texts(), value()))
        key('Enter')
        was.append(words)
        check(f'{words} is said as written', (value(), prompts()) == ('', was), (value(), prompts()))
    for words, why in (('/hepl', 'Unknown command /hepl.'), ('/hepl me', 'Unknown command /hepl.'), ('/help me', '/help takes no text after it: “me”.')):
        for again in (False, True):
            line.press_sequentially(words)
            key('Enter')
            said = page.locator('#notices').inner_text()
            check(f'{words} is refused, and stays in the line{", also when it is typed anew" if again else ""}', (value(), prompts()) == (words, was) and f'{why} Enter sends it to the model as it is.' in said, (value(), prompts(), said))
            if not again:
                key('Control+c')
        key('Enter')
        was.append(words)
        check(f'{words} is said by the next Enter', (value(), prompts()) == ('', was), (value(), prompts()))
    line.press_sequentially('/home')
    check('one that is only told of with the word is there and not marked', '/cd' in rows.first.inner_text() and marked.count() == 0, rows.all_inner_texts())
    key('Enter')
    key('Enter')
    was.append('/home')
    check('so Enter says the word, and the list goes', (prompts(), rows.count()) == (was, 0), prompts())
    line.press_sequentially('/mo')
    key('Escape')
    page.keyboard.type('d')
    check('Esc closes the list for good and keeps the words', (value(), rows.count()) == ('/mod', 0), value())
    key('Enter')
    key('Enter')
    was.append('/mod')
    check('and then Enter says them', prompts() == was, prompts())
    page.evaluate("""() => { const box = document.querySelector('#line textarea:not([hidden])'); box.focus(); document.execCommand('insertText', false, ''); box.value = '/mod'; box.setSelectionRange(4, 4); box.dispatchEvent(new InputEvent('input', { bubbles: true, inputType: 'insertFromPaste' })) }""")
    check('what is pasted opens no list', (value(), rows.count()) == ('/mod', 0), rows.all_inner_texts())
    page.keyboard.type('e')
    check('and what is typed after it does', rows.all_inner_texts() == MOD, rows.all_inner_texts())
    key('Control+c')
    check('an empty line has no list', rows.count() == 0)
    page.evaluate('document.activeElement.blur()')
    page.keyboard.type('/mod')
    check('with the keys nowhere / is for the line too', value() == '/mod' and rows.all_inner_texts() == MOD, (value(), rows.all_inner_texts()))
    rows.nth(1).click()
    check('a click runs', runs()[2:] == ['/models'], runs())
    line.press_sequentially('/foxes')
    key('Enter')
    check("the window's own commands are there as well", value() == '' and prompts() == was, (value(), prompts()))
    key('Escape')
    line.click()
    key('Control+c')



def words(page, line):
    """Nothing that somebody wrote is lost by a quick hand."""
    key, value = page.keyboard.press, line.input_value
    names = page.locator('#agents button:visible')
    said = [{'kind': 'user', 'id': '1', 'text': 'sent'}, {'kind': 'waiting', 'id': '2', 'text': 'for later'}]
    chat = lambda rows: page.evaluate('message => hear([message])', {'t': 'chat', 'target': 'a', 'rows': rows, 'first': 0, 'place': '', 'pending': []})
    names.first.click()
    line.click()
    chat(said)
    key('Control+c')
    page.evaluate("globalThis.waiting = ['for later']; globalThis.lag = 300")
    key('ArrowUp')
    key('F7')
    page.keyboard.type('of the second')
    page.wait_for_timeout(600)
    check('what was taken back is not written to another agent', value() == 'of the second', value())
    kept = page.evaluate("sent.findLast(it => it.t === 'draft' && it.target === 'a')?.text")
    check('but is the draft of its own', kept == 'for later', kept)
    key('Control+c')
    names.first.click()
    check('and in its line', value() == 'for later', value())
    page.evaluate('globalThis.lag = 0')
    chat(said[:1])
    key('Control+c')
    line.press_sequentially('a long thought')
    key('Control+j')
    line.press_sequentially('of two lines')
    key('Control+c')
    key('Control+p')
    thought = 'a long thought\nof two lines'
    check('Ctrl+C keeps a draft where Ctrl+P finds it', value() == thought, value())
    check('and it is kept in the project', page.evaluate("asked.findLast(([, it]) => it.op === 'keep' && it.text.startsWith('a long'))") == ['a', {'op': 'keep', 'text': thought}])
    key('Control+n')
    line.press_sequentially('half')
    key('Control+p')
    line.press_sequentially(', changed')
    key('Control+c')
    found = []
    for _ in range(3):
        key('Control+p')
        found.append(value())
    check('so is one that stood behind another, and that one as it was changed', found[:2] == [thought + ', changed', 'half'], found)
    for _ in range(3):
        key('Control+n')
    check('and the line is empty again', value() == '', value())



ALONE = [{'t': 'world', 'nodes': [], 'agents': [agent('a', 'main', 1)], 'companion': None}, {'t': 'chat', 'target': 'a', 'rows': [], 'first': 0, 'place': '', 'pending': []}]


def touches(browser, url):
    """A finger takes what it is lifted from, and one that moves only scrolls."""
    context = browser.new_context(viewport={'width': 1000, 'height': 560}, has_touch=True)
    page = context.new_page()
    page.add_init_script(RIG)
    page.goto(url)
    page.wait_for_function('() => !!globalThis.hear')
    page.evaluate('messages => hear(messages)', ALONE)
    line, rows = page.locator('#line textarea:visible'), page.locator('#paths > div')
    check('where there are fingers the line has no keys as the window opens', page.evaluate('document.activeElement.tagName') == 'BODY')
    page.keyboard.type('hi')
    check('and a keyboard writes there all the same', line.input_value() == 'hi', line.input_value())
    line.fill('')
    for words, taken in (('see @many', 'see @many/3 '), ('/', None)):
        line.press_sequentially(words)
        page.wait_for_selector('#paths > div')
        before = rows.count()
        # Only Chromium lets a trial move a finger.
        if browser.browser_type.name == 'chromium':
            cdp = context.new_cdp_session(page)
            box = rows.nth(3).bounding_box()
            at = lambda dy: [{'x': box['x'] + 50, 'y': box['y'] + 8 - dy}]
            cdp.send('Input.dispatchTouchEvent', {'type': 'touchStart', 'touchPoints': at(0)})
            for dy in (10, 25, 40, 55, 70, 85):
                page.wait_for_timeout(30)
                cdp.send('Input.dispatchTouchEvent', {'type': 'touchMove', 'touchPoints': at(dy)})
            cdp.send('Input.dispatchTouchEvent', {'type': 'touchEnd', 'touchPoints': []})
            page.wait_for_timeout(300)
            scrolled = page.evaluate("document.querySelector('#paths')?.scrollTop")
            check(f'a finger scrolls the list after {words}, and takes nothing', line.input_value() == words and rows.count() == before and scrolled, (line.input_value(), rows.count(), scrolled))
        if taken:
            rows.nth(3).tap()
            check('a tap takes what it is on, and the line has the keys', (line.input_value(), page.evaluate('document.activeElement.tagName')) == (taken, 'TEXTAREA'), line.input_value())
            page.keyboard.press('Control+c')
    # Who only reads wants no keyboard over half of the screen: after a finger the line has the keys once it is tapped.
    page.keyboard.press('Escape')
    line.fill('')
    page.evaluate('message => hear([message])', {'t': 'world', 'nodes': [], 'agents': [agent('a', 'main', 1), agent('b', 'second', 2), agent('b1', 'helps', of='b')], 'companion': None})
    names, has = page.locator('#agents button:visible'), lambda: page.evaluate('document.activeElement.tagName')
    line.tap()
    check('a finger on the line gives it the keys', has() == 'TEXTAREA', has())
    for what, press in (('another agent', names.nth(1).tap), ('a helper', page.locator('#kin button:visible').nth(1).tap), ('the first again', names.first.tap)):
        press()
        check(f'a finger on {what} gives the line no keys', has() != 'TEXTAREA', has())
    page.keyboard.type('hi')
    check('but a keyboard writes there at once', (line.input_value(), has()) == ('hi', 'TEXTAREA'), (line.input_value(), has()))
    page.locator('#send').tap()
    check('a finger that sends leaves the keys in the line', (line.input_value(), has()) == ('', 'TEXTAREA'), (line.input_value(), has()))
    page.locator('#log').tap()
    page.locator('#menu').tap()
    page.locator('#list [role=option]').filter(has_text='rename').first.tap()
    check('a form that was asked for has them', has() == 'INPUT', has())
    page.locator('.agent-profile button').filter(has_text='Cancel').tap()
    check('and the line has none as it closes', has() != 'TEXTAREA', has())
    names.nth(1).click()
    check('with a mouse the line has the keys at once', has() == 'TEXTAREA', has())
    context.close()


def late_branch(browser, url):
    page = browser.new_page()
    page.add_init_script(RIG + """
        const call = rig.call
        rig.call = async (target, request) => {
          if (request.op === 'writing') return { rewind: true }
          if (request.op === 'rewind') return { show: 'branch', draft: 'from the past' }
          return call(target, request)
        }
    """)
    page.goto(url)
    page.wait_for_function('() => !!globalThis.hear')
    page.evaluate('messages => hear(messages)', ALONE)
    page.evaluate("hear([{t:'rows', target:'a', at:0, rows:[{kind:'user', id:'m1.0', text:'from the past'}]}])")
    line = page.locator('#line textarea:visible')
    line.press('Alt+ArrowUp')
    line.press('Enter')
    line.press_sequentially('still here')
    world(page, agent('a', 'main', 1), agent('branch', 'other', 2))
    check('the late branch leaves the keys and the draft here', line.input_value() == 'still here' and line.evaluate('node => node === document.activeElement'))
    page.get_by_text('Show it', exact=True).click(timeout=3000)
    check('the offered branch has its own draft and sent nothing', line.input_value() == 'from the past' and not page.evaluate(PROMPTS))
    page.close()


def oldest(browser, url):
    """A session of an older Rig: what somebody types for a form that it has not is for no model."""
    page = browser.new_page()
    page.add_init_script(RIG + 'globalThis.old = true')
    page.goto(url)
    page.wait_for_function('() => !!globalThis.hear')
    page.evaluate('messages => hear(messages)', ALONE)
    knows = lambda commands: page.evaluate('message => hear([message])', {'t': 'world', 'nodes': [], 'agents': [agent('a', 'main', 1, **commands), agent('b', 'second', 2, commands=0)], 'companion': None})
    page.evaluate('asked.length = 0')
    knows({'commands': 0})
    page.wait_for_timeout(200)
    check('a session that has no commands is not asked for them', not page.evaluate("asked.some(([, it]) => it.op === 'commands')"))
    line, key = page.locator('#line textarea:visible'), page.keyboard.press
    said = lambda: page.evaluate("sent.filter(it => it.t === 'prompt').map(it => it.text)")
    line.press_sequentially('hold my draft: ')
    for command in 'rmTt':
        key('Control+b')
        key(command)
        page.keyboard.type('SprintReview')
        key('Enter')
        if command != 'T':
            over = page.locator('.over')
            check(f'{command} says that the session is too old', 'older Rig' in over.inner_text(), over.inner_text())
            check(f'{command} keeps what was typed on', over.locator('input').first.input_value() == 'SprintReview')
        key('Escape')
        check(f'after {command} the draft is as it was, and nothing was said', (line.input_value(), said()) == ('hold my draft: ', []), (line.input_value(), said()))
    key('Control+c')
    line.press_sequentially('/model')
    key('Enter')
    check('/model is not said to it, and stays', (line.input_value(), said()) == ('/model', []) and 'older Rig' in page.locator('#notices').inner_text(), (line.input_value(), said()))
    # What was typed there is for this agent alone, also when it is left by going to another one.
    line.fill('')
    key('Control+b')
    key('r')
    page.keyboard.type('OnlyHere')
    page.evaluate('asked.length = 0')
    page.locator('#agents button:visible').nth(1).click()
    kept = page.evaluate("asked.filter(([, it]) => it.op === 'keep')")
    check('what the refusal caught is kept for the agent it was typed at', kept == [['a', {'op': 'keep', 'text': 'OnlyHere'}]], kept)
    found = []
    for _ in range(4):
        key('Control+p')
        found.append(line.input_value())
    check('and does not come up at another', 'OnlyHere' not in found, found)
    line.fill('')
    page.locator('#agents button:visible').first.click()
    key('Control+p')
    check('but at its own', line.input_value() == 'OnlyHere', line.input_value())
    # It refuses once all the same, or nobody tells what it knows.
    for what, commands in (('all', {'commands': 65535}), ('what nobody tells', {})):
        line.fill('')
        knows(commands)
        page.wait_for_timeout(100)
        key('Control+b')
        key('r')
        check(f'one that knows {what} and refuses its commands still has its form', page.locator('.agent-profile').count() == 1 and page.locator('.too-old').count() == 0)
        key('Escape')
        line.click()
        line.press_sequentially('/model')
        key('Enter')
        page.wait_for_timeout(100)
        check('and /model is kept there', (line.input_value(), said()) == ('/model', []) and 'not known' in page.locator('#notices').inner_text(), (line.input_value(), said(), page.locator('#notices').inner_text()))
    page.close()


def ends(page):
    """Somebody ends one session and then another, and hears late that the first has ended."""
    one, two = agent('a', 'main', 1, session='first', group='g1'), agent('b', 'second', 2, session='other', group='g2')
    bar = page.locator('#confirmation')
    world(page, one, two)
    for its, name in ((0, 'first'), (1, 'other')):
        page.locator('#agents button:visible').nth(its).click()
        page.keyboard.press('Control+b')
        page.keyboard.press('E')
        bar.get_by_text('Keep it').wait_for()
        if name == 'first':
            bar.get_by_text('End the session', exact=True).click()
            page.wait_for_function("() => document.querySelector('#confirmation').textContent.includes('is ending')")
    world(page, two)
    check('a question stays though the session before it has ended', 'End the session other?' in bar.inner_text() and bar.get_by_role('button').count() == 2, bar.inner_text())
    check('and that is said beside it', 'first has ended.' in page.locator('#notices').inner_text(), page.locator('#notices').inner_text())
    bar.get_by_text('Keep it').click()
    world(page, agent('a', 'main', 1), agent('b', 'second', 2))
    page.locator('#agents button:visible').first.click()


serve = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(UI))
serve.log_message = lambda *_: None
http.server.SimpleHTTPRequestHandler.log_message = lambda *_: None
server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), serve)
threading.Thread(target=server.serve_forever, daemon=True).start()
with sync_playwright() as play:
    for browser in (play.firefox, play.chromium):
        print(browser.name)
        open_ = browser.launch()
        page = open_.new_page(viewport={'width': 1000, 'height': 560})
        page.on('pageerror', lambda error: check('no error in the page', False, str(error)))
        page.add_init_script(RIG)
        page.goto(f'http://127.0.0.1:{server.server_port}/index.html')
        page.wait_for_function('() => !!globalThis.hear')
        world(page, agent('a', 'main', 1), agent('b', 'second', 2), agent('a1', 'reads the code', of='a', state='Working'), agent('a2', 'asks', of='a1'))
        said = [{'kind': 'user', 'id': str(i), 'text': text} for i, text in enumerate(['said here', 'oldest'])]
        page.evaluate('message => hear([message])', {'t': 'chat', 'target': 'a', 'rows': said, 'first': 0, 'place': '', 'pending': []})
        line = page.locator('#line textarea:visible')
        names = page.locator('#agents button:visible')
        kin = page.locator('#kin button:visible')
        value = lambda: line.input_value()

        page.keyboard.press('Control+b')
        page.keyboard.press('r')
        page.keyboard.type('thatcher')
        page.keyboard.press('Enter')
        renamed, sent = page.evaluate("[asked.filter(([, request]) => request.op === 'rename'), sent.filter(it => it.t === 'prompt' || it.t === 'draft')]")
        check('an immediate name goes only to rename', renamed == [['a', {'op': 'rename', 'name': 'thatcher', 'session': False}]] and not sent and not value(), (renamed, sent, value()))

        check('only agents that the person made are in the row of names', names.count() == 2, names.all_inner_texts())
        check('the one with a helper that works says so', names.first.locator('.mark').inner_text() == '●', names.first.inner_text())
        check('its helpers have a row, with itself first', kin.count() == 3 and 'main' in kin.first.inner_text(), kin.all_inner_texts())
        drawn = page.evaluate("[...document.querySelectorAll('#kin canvas')].map(it => it.toDataURL())")
        check('each has a fox of its own', len(set(drawn)) == 3)
        world(page, agent('a', 'main', 1), agent('b', 'second', 2), agent('a1', 'reads the code', of='a', state='Working'), agent('a2', 'asks', of='a1', state='Waiting'))
        check('one that asks matters more', names.first.locator('.mark').inner_text() == '?', names.first.inner_text())
        kin.nth(1).click()
        check('a click shows the helper', page.evaluate("sent.findLast(it => it.t === 'show')?.target") == 'a1')
        check('its agent stays marked in the row of names', names.first.get_attribute('aria-current') == 'true')
        page.keyboard.press('F8')
        check('his own key goes to the next helper', page.evaluate("sent.findLast(it => it.t === 'show')?.target") == 'a2')
        page.keyboard.press('F7')
        check('and his key for the next agent passes over helpers', page.evaluate("sent.findLast(it => it.t === 'show')?.target") == 'b')
        check('one without helpers has no row of them', kin.count() == 0)
        page.keyboard.press('F6')
        check('what settings.toml does not name has its usual key', page.evaluate("sent.findLast(it => it.t === 'show')?.target") == 'a')
        page.keyboard.press('Shift+F8')
        check('Shift+F8 goes back to the last one', page.evaluate("sent.findLast(it => it.t === 'show')?.target") == 'b')
        names.first.click()

        kin.nth(2).click()
        page.keyboard.press('Control+b')
        page.keyboard.press(']')
        shown = page.evaluate("sent.findLast(it => it.t === 'show')?.target")
        check('next from a nested helper goes past its top agent, like F7', shown == 'b', shown)
        names.first.click()
        closes = lambda: page.evaluate("asked.filter(([, it]) => it.action === 'close').map(([target]) => target)")
        page.keyboard.press('F9')
        check('F9 no longer closes when rebound', not closes(), closes())
        names.first.click()
        page.keyboard.press('Alt+Shift+x')
        check('the configured key closes just the agent in sight', closes() == ['a'] and names.nth(1).get_attribute('aria-current') == 'true', closes())
        names.first.click()
        line.press('Alt+PageUp')
        check('Alt+PageUp switches to the previous agent including helpers', page.evaluate("sent.findLast(it => it.t === 'show')?.target") == 'a2')
        line.press('Alt+PageDown')
        check('Alt+PageDown switches back', page.evaluate("sent.findLast(it => it.t === 'show')?.target") == 'a')
        line.press('Alt+ArrowUp')
        selected = page.locator('.chat:visible [aria-current=true]')
        check('Alt+Up selects a row without changing agents or recalling it', selected.all_inner_texts() == ['oldest'] and not value())
        line.press('Alt+ArrowDown')
        check('Alt+Down past the newest clears the selection', not selected.count())
        line.press('Alt+ArrowUp')
        line.press('Enter')
        check('an older owner gets no rewind or prompt', selected.count() == 1 and not page.evaluate("asked.some(([, request]) => request.op === 'rewind') || sent.some(it => it.t === 'prompt')"))
        line.press('x')
        check('editing the draft leaves transcript selection', not selected.count() and value() == 'x')
        line.press('Backspace')

        reply = [{'kind': 'agent', 'id': f'm2.{i}', 'text': text} for i, text in enumerate(('one', 'two'))]
        page.evaluate("rows => hear([{t:'rows', target:'a', at:2, rows}])", reply)
        line.press('Alt+ArrowUp')
        blocks = selected.all_text_contents()
        check('a reply with two blocks has one mark', blocks == ['one', 'two'], blocks)
        line.press('Alt+ArrowUp')
        check('the preceding mark is the question', selected.all_inner_texts() == ['oldest'])
        line.press('Escape')
        page.evaluate("hear([{t:'rows', target:'a', at:2, rows:[]}])")

        line.press_sequentially('see @in')
        page.wait_for_selector('#paths > div')
        check('files are offered after @', page.locator('#paths > div').all_inner_texts() == ['src/ink.rs'], page.locator('#paths > div').all_inner_texts())
        check('the line keeps the keys', page.evaluate('document.activeElement.tagName') == 'TEXTAREA')
        sends = page.evaluate('sent.filter(it => it.t === "prompt").length')
        page.keyboard.press('Enter')
        check('Enter takes it, and sends nothing', value() == 'see @src/ink.rs ' and page.evaluate('sent.filter(it => it.t === "prompt").length') == sends, value())
        line.press_sequentially('and @')
        page.wait_for_selector('#paths > div')
        page.keyboard.press('ArrowDown'); page.keyboard.press('ArrowDown'); page.keyboard.press('Tab')
        check('the arrows choose, and Tab takes', value() == 'see @src/ink.rs and @"two words.md" ', value())
        line.press_sequentially('@src')
        page.wait_for_selector('#paths > div')
        page.keyboard.press('Escape')
        check('Esc closes it', page.locator('#paths').count() == 0 and value().endswith('@src'))
        page.keyboard.press('Control+c')
        check('Ctrl+C empties the line', value() == '', value())
        line.press_sequentially('@sr')
        page.wait_for_selector('#paths > div')
        page.keyboard.press('Enter')
        page.wait_for_function("document.querySelectorAll('#paths > div').length > 0")
        check('a folder is gone into', value() == '@src/', value())
        page.keyboard.press('Escape'); line.fill('')
        line.press_sequentially('me@home.org')
        page.wait_for_timeout(200)
        check('an address is no file', page.locator('#paths').count() == 0)
        line.fill('')
        line.press_sequentially('@slow')
        page.wait_for_selector('#paths > div')
        check('a folder that takes long is asked again', page.evaluate('slow') >= 3)
        page.keyboard.press('Escape'); line.fill('')

        line.press_sequentially('one')
        page.keyboard.press('Control+j')
        line.press_sequentially('two')
        check('Ctrl+J begins a new line', value() == 'one\ntwo', value())
        page.keyboard.press('Control+p')
        check('in the last line Ctrl+P is not yet what was before', value() == 'one\ntwo', value())
        line.fill('')
        line.press_sequentially('mine')
        seen = []
        for _ in range(4):
            page.keyboard.press('Control+p'); seen.append(value())
        check('Ctrl+P goes back: this conversation, then the project, each once', seen[0].startswith('see @src') and seen[1:] == ['oldest', 'said here', 'older\nof two lines'], seen)
        for _ in range(4):
            page.keyboard.press('Control+n')
        check('and Ctrl+N comes back to what was being written', value() == 'mine', value())
        line.fill('')
        page.keyboard.press('ArrowUp')
        check('Up does the same in an empty line', value() == seen[0], value())
        line.fill('')
        chat = lambda *rows: page.evaluate('message => hear([message])', {'t': 'chat', 'target': 'a', 'rows': [{'kind': kind, 'id': str(i), 'text': text} for i, (kind, text) in enumerate(rows)], 'first': 0, 'place': '', 'pending': []})
        world(page, agent('a', 'main', 1, state='Working', turn='t1'), agent('b', 'second', 2))
        for key in ('s', 'Shift+KeyT', 'Shift+KeyA', 'r', 't', 'send'):
            page.keyboard.press('Control+b')
            page.keyboard.press('s' if key == 'send' else key)
            panel = page.locator('.agent-switch, .agent-profile, .new-agent')
            check(f'{key} opens a form', panel.is_visible())
            if key == 'send':
                page.keyboard.press('ArrowDown')
                page.keyboard.press('Enter')
                message = panel.locator('textarea')
                message.fill('one')
                message.press('Shift+Enter')
                check('Shift+Enter makes another line', message.input_value() == 'one\n')
            line.click()
            page.keyboard.press('Escape')
            check(f'Esc in the line closes {key} without stopping or sending', not panel.count() and page.evaluate("sent.every(it => !['stop','prompt'].includes(it.t))"))
        page.evaluate("globalThis.waiting = ['first', 'second']")
        chat(('user', 'go'), ('waiting', 'first'), ('waiting', 'second'))
        page.keyboard.press('ArrowUp')
        page.wait_for_function("() => document.querySelector('#line textarea:not([hidden])').value !== ''")
        check('Up takes back the last one that waits', value() == 'second', value())
        check('and stops nothing', page.evaluate("sent.every(it => it.t !== 'stop')"))
        page.keyboard.press('Escape')
        page.wait_for_function("() => sent.some(it => it.t === 'stop')")
        check('Esc gives the others back, before what is there, and then stops that turn', value() == 'first\n\nsecond' and page.evaluate("sent.findLast(it => it.t === 'stop').turn") == 't1', value())
        line.fill(''); page.evaluate("sent.length = 0; globalThis.waiting = ['late']; globalThis.lag = 1500")
        chat(('user', 'go'), ('waiting', 'late'))
        page.keyboard.press('Escape')
        page.wait_for_function("() => sent.some(it => it.t === 'stop')", timeout=1300)
        check('a slow session does not hold up the stop', value() == '', value())
        page.wait_for_function("() => document.querySelector('#line textarea:not([hidden])').value !== ''")
        check('and its words come back all the same', value() == 'late', value())
        page.evaluate('globalThis.lag = 0')
        chat(('user', 'go'))
        line.fill(''); page.evaluate('sent.length = 0')
        page.keyboard.press('Escape')
        check('with nothing that waits Esc stops at once', page.evaluate("sent.some(it => it.t === 'stop')"))
        world(page, agent('a', 'main', 1), agent('b', 'second', 2))
        line.press_sequentially('a draft')
        page.keyboard.press('ArrowLeft'); page.keyboard.press('ArrowLeft')
        told = page.evaluate("sent.findLast(it => it.t === 'draft')")
        check('Rig is told where the caret is', told['at'] == 5 and told['text'] == 'a draft', told)
        line.fill('')
        again = open_.new_page()
        again.add_init_script(RIG)
        again.goto(page.url)
        again.wait_for_function('() => !!globalThis.hear')
        again.evaluate('messages => hear(messages)', [{'t': 'world', 'nodes': [], 'agents': [agent('a', 'main', 1)], 'companion': None}, {'t': 'drafts', 'drafts': {'a': 'a draft'}, 'carets': {'a': 5}}, {'t': 'chat', 'target': 'a', 'rows': [], 'first': 0, 'place': '', 'pending': []}])
        again.keyboard.type('X')
        check('and a new page goes on there', again.locator('#line textarea:visible').input_value() == 'a draXft', again.locator('#line textarea:visible').input_value())
        again.close()
        # With fingers there is a button to send.
        once = open_.new_page(viewport={'width': 1000, 'height': 560}, has_touch=True)
        once.add_init_script(RIG)
        once.goto(page.url)
        once.wait_for_function('() => !!globalThis.hear')
        world(once, agent('a', 'main', 1, state='Working', turn='t1'), agent('b', 'second', 2))
        once.evaluate('message => hear([message])', {'t': 'chat', 'target': 'a', 'rows': [{'kind': 'user', 'id': 'm1.0', 'text': 'said'}], 'first': 0, 'place': '', 'pending': []})
        its, press, down, up = once.locator('#line textarea:visible'), once.keyboard.press, once.keyboard.down, once.keyboard.up
        held = lambda key, times=4: ([down(key) for _ in range(times)], up(key), once.wait_for_timeout(150))
        prompts, stops = (lambda: once.evaluate(PROMPTS)), (lambda: once.evaluate("sent.filter(it => it.t === 'stop').length"))
        its.click()
        its.fill('for main')
        press('F7')
        once.locator('#line textarea:visible').fill('for second')
        press('F7')
        at = once.locator('#send').bounding_box()
        once.mouse.move(at['x'] + at['width']/2, at['y'] + at['height']/2)
        once.mouse.down()
        press('Control+2')
        once.mouse.up()
        check('a button that was pressed with one agent in sight sends nothing of another', prompts() == [] and its.input_value() == 'for second', (prompts(), its.input_value()))
        press('Control+1')
        check('the first is in sight again', its.input_value() == 'for main', its.input_value())
        press('Control+b'), press('r'), once.keyboard.type('mason')
        held('Enter')
        check('Enter held in a form sends nothing of the line after it', prompts() == [] and its.input_value() == 'for main', (prompts(), its.input_value()))
        press('Control+b'), press('Shift+KeyE')
        once.locator('#confirmation button').first.wait_for()
        its.click()
        held('Escape')
        check('Esc held answers the question and stops nothing', once.locator('#confirmation').is_hidden() and stops() == 0, stops())
        its.click()
        down('Alt'), press('ArrowUp'), press('Enter'), up('Alt')
        press('Control+Enter'), press('Enter')
        chosen = once.locator('.chat:visible [aria-current=true]')
        check('with a message selected Enter sends nothing, whatever else is down', prompts() == [] and chosen.count() == 1 and its.input_value() == 'for main', (prompts(), chosen.count(), its.input_value()))
        press('Escape')
        its.fill('')
        down('Alt'), down('Shift'), held('x'), up('Shift'), up('Alt')
        check('the key that closes, held, closes one agent', once.evaluate("asked.filter(([, it]) => it.action === 'close').length") == 1, once.evaluate("asked.filter(([, it]) => it.action === 'close')"))
        its.click()
        its.fill('')
        held('a')
        held('Backspace', 2)
        check('a letter that is held is written, and taken away', its.input_value() == 'aa', its.input_value())
        held('Enter')
        check('and Enter sends it once', prompts() == ['aa'], prompts())
        once.close()
        fresh = open_.new_page()
        fresh.add_init_script(RIG + 'globalThis.late = 600')
        fresh.goto(page.url)
        fresh.wait_for_function('() => !!globalThis.hear')
        fresh.evaluate('messages => hear(messages)', [{'t': 'world', 'nodes': [], 'agents': [agent('a', 'main', 1), agent('b', 'second', 2)], 'companion': None}, {'t': 'chat', 'target': 'a', 'rows': [], 'first': 0, 'place': '', 'pending': []}])
        box = fresh.locator('#line textarea:visible')
        box.press('ArrowUp')
        check('a quick Up waits for what was written before', box.input_value() == '', box.input_value())
        fresh.wait_for_function("() => document.querySelector('#line textarea:not([hidden])').value !== ''")
        check('and then shows the newest', box.input_value() == 'older\nof two lines', box.input_value())
        fresh.keyboard.press('F7')
        fresh.keyboard.press('F7')
        shown = fresh.evaluate("sent.filter(it => it.t === 'show').map(it => it.target)")
        check('his own keys are there at once with the next agent', shown == ['b', 'a'], shown)
        fresh.close()
        early = open_.new_page()
        early.add_init_script(RIG + 'globalThis.unknown = performance.now() + 1500')
        early.goto(page.url)
        early.wait_for_function('() => !!globalThis.hear')
        early.evaluate('messages => hear(messages)', [{'t': 'world', 'nodes': [], 'agents': [agent('a', 'main', 1)], 'companion': None}, {'t': 'chat', 'target': 'a', 'rows': [], 'first': 0, 'place': '', 'pending': []}])
        box = early.locator('#line textarea:visible')
        box.press_sequentially('@ink')
        check('the window is opened, and its agents are not known yet', early.evaluate('unknown > performance.now()') and early.locator('#paths').count() == 0)
        try:
            early.wait_for_selector('#paths > div', timeout=4000)
            check('files come as soon as they are', True)
        except Exception as error:
            check('files come as soon as they are', False, str(error)[:120])
        early.keyboard.press('Escape'); box.fill(''); early.keyboard.press('ArrowUp')
        early.wait_for_timeout(300)
        check('and so does what was written before', box.input_value() == 'older\nof two lines', box.input_value())
        early.close()
        words(page, line)
        commands(page, line)
        ends(page)
        many = open_.new_page(viewport={'width': 1000, 'height': 560}, has_touch=True)
        many.add_init_script(RIG)
        many.goto(page.url)
        many.wait_for_function('() => !!globalThis.hear')
        world(many, *(agent(f'n{i}', f'an agent with a long name, number {i}', i) for i in range(1, 31)))
        many.evaluate('message => hear([message])', {'t': 'chat', 'target': 'n1', 'rows': [], 'first': 0, 'place': '', 'pending': []})
        row = many.locator('#agents')
        for way, which in (('[', 30), (']', 1)):
            many.keyboard.press('Control+b')
            many.keyboard.press(way)
            here = many.locator('#agents [aria-current=true]')
            check(f'{way} goes round to number {which}', here.inner_text().startswith(f'{which}:'), here.inner_text())
            inside, around = here.bounding_box(), row.bounding_box()
            check(f'of thirty agents the one in sight is in the row that is seen, after {way}', around['y'] <= inside['y'] and inside['y'] + inside['height'] <= around['y'] + around['height'] + 1, (here.inner_text(), inside, around))
        row.evaluate('it => { it.scrollTop = 99 }')
        was = row.evaluate('it => it.scrollTop')
        world(many, *(agent(f'n{i}', f'an agent with a long name, number {i}', i) for i in range(1, 31)))
        many.wait_for_timeout(100)
        check('the row is scrolled by a finger, and news leaves it there', was > 0 and row.evaluate('it => it.scrollTop') == was, (was, row.evaluate('it => it.scrollTop')))
        check('and a name is high enough for a finger', many.locator('#agents button').first.bounding_box()['height'] >= 30)
        waits = lambda does, before=lambda: None: (before(), many.evaluate("import('./asked.js').then(({ asked }) => { window.still = asked() })"), does(), many.evaluate('still()'))[3]
        down, up, press = many.keyboard.down, many.keyboard.up, many.keyboard.press
        tells = lambda what: many.evaluate(what)
        nothing = lambda: None
        check('who touches nothing still waits', waits(nothing))
        check('also while the key that asked is down', waits(nothing, lambda: down('x')))
        check('and when it goes up', waits(lambda: up('x'), lambda: down('x')))
        check('but not when it is held until it repeats', not waits(lambda: down('x'), lambda: down('x')))
        up('x')
        check('not with another key held since before', not waits(nothing, lambda: (down('ArrowLeft'), down('x'), up('x'), many.evaluate('0'), down('ArrowLeft'), down('x'))))
        up('x'), up('ArrowLeft')
        check('with a modifier still down', waits(nothing, lambda: (down('Control'), press('Enter'))))
        up('Control')
        check('not after a key', not waits(lambda: press('ArrowLeft')))
        check('not after a click', not waits(lambda: many.mouse.click(500, 200)))
        check('not after the wheel', not waits(lambda: (many.mouse.wheel(0, 50), many.wait_for_timeout(100))))
        check('not while an input method composes', not waits(nothing, lambda: tells("line.querySelector('textarea:not([hidden])').dispatchEvent(new CompositionEvent('compositionstart', { bubbles: true }))")))
        tells("line.querySelector('textarea:not([hidden])').dispatchEvent(new CompositionEvent('compositionend', { bubbles: true }))")
        check('who is elsewhere still waits', waits(lambda: tells("dispatchEvent(new FocusEvent('blur'))")))
        check('not who comes back to the window', not waits(lambda: tells("dispatchEvent(new FocusEvent('blur')), dispatchEvent(new FocusEvent('focus'))")))
        check('and no focus within the page counts', waits(lambda: tells("document.querySelector('#menu').focus()")))
        many.close()
        touches(open_, page.url)
        oldest(open_, page.url)
        late_branch(open_, page.url)
        quick = open_.new_page()
        quick.add_init_script(RIG + 'globalThis.slowly = 700')
        quick.goto(page.url)
        quick.wait_for_function('() => !!globalThis.hear')
        quick.evaluate('messages => hear(messages)', [{'t': 'world', 'nodes': [], 'agents': [agent('a', 'main', 1)], 'companion': None}, {'t': 'chat', 'target': 'a', 'rows': [], 'first': 0, 'place': '', 'pending': []}])
        box = quick.locator('#line textarea:visible')
        box.press_sequentially('/model x')
        quick.keyboard.press('Enter')
        check('a command before Rig told of any is not said', box.input_value() == '/model x' and not quick.evaluate(PROMPTS))
        quick.wait_for_timeout(1000)
        check('and runs as soon as they are known', quick.evaluate(RUNS) == ['/model x'] and box.input_value() == '', quick.evaluate(RUNS))
        quick.close()
        if out := os.environ.get('SHOTS'):
            line.press_sequentially('/mo')
            page.wait_for_selector('#paths > div')
            page.screenshot(path=f'{out}/slash-{browser.name}.png')
            page.keyboard.press('Control+c')
            line.press_sequentially('look at @')
            page.wait_for_selector('#paths > div')
            page.screenshot(path=f'{out}/line-{browser.name}.png')
        open_.close()
sys.exit(1 if bad else 0)
