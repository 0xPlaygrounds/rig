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
        assert tool.locator('.edits > div').all_text_contents() == expected
        assert 'proposed' in tool.inner_text()
        assert tool.locator('.edits').evaluate('n => n.scrollHeight <= n.clientHeight')
    assert 'replace_all' in page.locator('.failed').inner_text()


with sync_playwright() as pw:
    failures = []
    for engine in [pw.firefox, pw.chromium]:
        browser = engine.launch()
        page = browser.new_page(viewport=dict(width=780, height=620))
        page.set_default_timeout(3000)
        page.on('pageerror', lambda error: failures.append(str(error)))
        page.route('http://rig.test/**', lambda route: route.fulfill(path=WEB / route.request.url.split('rig.test/')[1]))
        page.route("**/*.woff2", lambda route: route.fulfill(path=WEB / "fonts" / route.request.url.split("/")[-1]))
        page.add_init_script('window.rig = {listen: f => window.tell = f, send() {}}')
        page.goto('http://rig.test/ui/index.html')
        for check in [changes]:
            try:
                check(page)
                print(engine.name, check.__name__, 'ok')
            except Exception as error:
                failures.append((engine.name, check.__name__, repr(error)))
        browser.close()
    assert not failures, failures
