"""Run with python3 reading.py in a Playwright environment."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

WEB = Path(__file__).resolve().parent


def chat(page, *rows):
    agent = dict(target='a', node='one', group='session', number=1, name='main', state='Working', busy=True, turn='42')
    page.evaluate('messages => tell(messages)', [
        dict(t='world', agents=[agent], nodes=[dict(name='one')]),
        dict(t='chat', target='a', place='', first=0, pending=[],
             rows=[dict(id=str(i), **row) for i, row in enumerate(rows)]),
    ])


def changes(page):
    def call(tool, status, **args):
        return dict(kind='tool', text='result', call=dict(tool=tool, status=status,
                    arguments=json.dumps(dict(path='a.rs', **args))))

    lines = [f'line {i}' for i in range(701)]
    chat(page, call('write', 'done', content='\n'.join(lines)),
         call('edit', 'failed', edits=[dict(old_text='\n'.join(lines), new_text='last', replace_all=True)]))
    for tool, expected in zip(page.locator('.tool').all(), [
        ['+ ' + line for line in lines], ['- ' + line for line in lines] + ['+ last'],
    ]):
        tool.locator('.head').click()
        drawn = tool.locator('.edits > div > div').evaluate_all("""lines => lines.map(line =>
            JSON.parse(getComputedStyle(line, '::before').content) + ' ' + line.textContent.replace(/\\n$/, ''))""")
        assert drawn == expected
        assert 'proposed' in tool.inner_text()
        assert tool.locator('.edits').evaluate('n => n.scrollHeight <= n.clientHeight')
    assert 'replace_all' in page.locator('.failed').inner_text()


def markdown(page):
    chat(page, dict(kind='agent', text=r"""##### Five
###### Six
> ~~strike~~
> 3. [x] done
>    - [ ] later
>      - **deep**

---
Name | Value
:--- | ---:
`a\|b` | *hello*
<img src=x> | 3

~~~rust
# literal
~~~
"""))
    answer = page.locator('.answer')
    for selector, text in [('h5', 'Five'), ('h6', 'Six'), ('blockquote del', 'strike'),
                           ('ol[start="3"] ul ul strong', 'deep'), ('table td code', 'a|b'),
                           ('td em', 'hello'), ('pre code', '# literal')]:
        assert answer.locator(selector).all_text_contents() == [text], selector
    assert answer.locator('hr').count() == 1 and not answer.locator('img').count()
    assert answer.locator('input:disabled').count() == 2
    assert answer.locator('input:checked').count() == 1


def selection(page):
    first = 'alpha-beta https://example.org/read?x=1 ' + 'wrapped ' * 12 + 'end'
    text = first + '\nlast'
    chat(page, dict(kind='user', text=text))
    user = page.locator('.user')
    user.evaluate('n => n.scrollIntoView()')

    def point(index):
        return user.evaluate("""(n, i) => {
            const r = document.createRange()
            r.setStart(n.firstChild, i)
            r.setEnd(n.firstChild, i + 1)
            const {x, y, height} = r.getBoundingClientRect()
            return [x + 1, y + height / 2]
        }""", index)

    def copied(expected, count):
        assert page.locator('#copied').all_text_contents() == [f'Copied {count} line' + ('s' if count > 1 else '')], expected
        box = page.locator('textarea:visible')
        box.fill('')
        box.press('Control+v')
        assert box.input_value() == expected, (expected, box.input_value())

    for n, i, expected in [(2, 3, 'alpha-beta'), (2, 20, 'https://example.org/read?x=1'),
                           (3, 3, first), (4, 3, text)]:
        page.page.mouse.click(*point(i), click_count=n)
        copied(expected, 2 if n == 4 else 1)
    page.page.mouse.move(*point(1))
    page.page.mouse.down()
    page.page.mouse.move(*point(len(text) - 1), steps=12)
    page.page.mouse.up()
    copied(text[1:-1], 2)


def sticky(page):
    reply = dict(kind='notice', text='more\n' * 80)
    chat(page, dict(kind='user', text='first'), reply,
         dict(kind='user', text='next\nquestion'), reply)
    pin = page.locator('#pinned')
    pin.wait_for(state='visible')
    assert pin.get_attribute('data-prompt') == 'next question'
    prompt = page.locator('.user').last
    prompt.evaluate("n => n.scrollIntoView({block:'start'})")
    page.locator('#log').evaluate('n => n.scrollTop += 8')
    pin.wait_for(state='hidden')
    page.locator('#log').evaluate('n => n.scrollTop -= 300')
    pin.wait_for(state='visible')
    assert pin.get_attribute('data-prompt') == 'first'
    page.locator('#log').evaluate('n => n.scrollTop = 0')
    pin.wait_for(state='hidden')


def title(frame):
    tab = frame.page
    tab.route('**/tab/play.js', lambda route: route.fulfill(path=WEB / 'seam/play.js', headers={'Access-Control-Allow-Origin': '*'}))
    tab.route('**/reader*', lambda route: route.fulfill(content_type='text/html', body='''
        <script src="/tab/frame.js"></script><script>rig.listen(() => {})</script>
    '''))
    tab.evaluate("""async () => {
        const { open } = await import('http://rig.test/tab/page.js')
        window.live = await open('http://rig.test/reader', {})
        window.trial = await open('http://rig.test/reader')
    }""")
    for states, wanted in [(['Idle'], 'idle'), (['Working'], 'working'),
                           (['Working', 'Waiting'], 'needs you'), (['Failed'], 'error'),
                           (['Stopped'], 'idle'), (['Unknown'], 'unknown')]:
        tab.evaluate("""async states => {
            const world = states => [{t: 'world', agents: states.map(state => ({state, number: 1}))}]
            await live.tell(world(states))
            await trial.tell(world(['Working']))
        }""", states)
        assert tab.title() == 'Rig · ' + wanted, (states, tab.title())


with sync_playwright() as pw:
    failures = []
    for engine in [pw.firefox, pw.chromium]:
        browser = engine.launch()
        page = browser.new_page(viewport=dict(width=780, height=620))
        page.set_default_timeout(3000)
        page.on('pageerror', lambda error: failures.append(str(error)))
        page.route('http://rig.test/**', lambda route: route.fulfill(headers={'Access-Control-Allow-Origin': '*'}, path=WEB / route.request.url.split('rig.test/')[1]))
        page.route("**/*.woff2", lambda route: route.fulfill(headers={'Access-Control-Allow-Origin': '*'}, path=WEB / "fonts" / route.request.url.split("/")[-1]))
        page.add_init_script('window.rig = {listen: f => window.tell = f, send() {}}')
        page.set_content('<iframe sandbox="allow-scripts" style="position:fixed;inset:0;border:0;width:100%;height:100%" src="http://rig.test/ui/index.html"></iframe>')
        frame = page.frames[1]
        frame.wait_for_function('typeof tell === "function"')
        for check in [changes, markdown, selection, sticky, title]:
            try:
                check(frame)
                print(engine.name, check.__name__, 'ok')
            except Exception as error:
                failures.append((engine.name, check.__name__, repr(error)))
        browser.close()
    assert not failures, failures
