"""Pictures of the page as it is, in Firefox at 1280x800, with real sessions and made-up work."""
import json
import os
from pathlib import Path
import subprocess as sp
from playwright.sync_api import expect, sync_playwright
import model
from lab import LAB, Machine, wait

OUT = Path(os.environ['GITHUB_WORKSPACE'])/'shots'
OUT.mkdir()
UI = Path(os.environ['GITHUB_WORKSPACE'])/'crates/rig-cli/web/ui/style.css'
TEXTS = {
    'Fix the login page': '''The button did nothing because the form was sent before the check had run. I moved the check into the handler:

```js
form.addEventListener('submit', async event => {
  event.preventDefault()
  const problem = await check(form.email.value)
  if (problem) return show(problem)
  form.submit()
})
```

- A wrong address now says so beside the field.
- Enter works as well as the button.

The eleven tests of the page pass.''',
    'Which books are out of stock?': '''Three of the 48 titles have none left:

1. *The Lighthouse Cookbook*, last sold on Monday
2. *Birds of the North Coast*
3. *A Short History of Bridges*

The second is on order already. Shall I order the other two?''',
    'Plan the vegetable beds for spring': '''Here is a plan for the four beds, so that nothing stands where its family stood last year:

- **North:** peas, then leeks
- **East:** potatoes
- **South:** tomatoes and basil
- **West:** carrots and onions, side by side

Peas can go out in the middle of March.''',
}
COMMANDS = {
    'Run all the tests, then tidy up the basket': './check.sh',
    'Make the page lighter and calmer': './lighter.sh',
}
DONE = {'Make the page lighter and calmer': 'The page has a light version now. It was tried, and the tab offers it to you.'}


class Model(model.Model):
    def do_POST(self):
        size = int(self.headers['Content-Length'])
        if self.path.startswith('/api/show'):
            self.rfile.read(size)
            return self.respond({'capabilities': ['completion', 'tools'], 'model_info': {'general.context_length': 131072}})
        req = json.loads(self.rfile.read(size))
        def text_of(content):
            return content if isinstance(content, str) else ' '.join(item.get('text', '') for item in content)
        said = [text_of(m['content']) for m in req['messages'] if m['role'] == 'user']
        asked = next((text for text in reversed(said) if text in TEXTS or text in COMMANDS), '')
        last = req['messages'][-1]
        finish, message = 'stop', {'role': 'assistant', 'content': TEXTS.get(asked) or DONE.get(asked, 'Done.')}
        if asked in COMMANDS and last['role'] == 'user' and text_of(last['content']) == asked:
            function = {'name': 'shell', 'arguments': json.dumps({'command': COMMANDS[asked]})}
            finish, message = 'tool_calls', {'role': 'assistant', 'content': None, 'tool_calls': [{'index': 0, 'id': 'one', 'type': 'function', 'function': function}]}
        stream = req.get('stream', False)
        choice = {'index': 0, 'delta' if stream else 'message': message, 'finish_reason': finish}
        self.respond({'id': 'c', 'object': 'chat.completion.chunk' if stream else 'chat.completion', 'created': 0, 'model': 'qwen3',
                      'choices': [choice], 'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15}}, stream)


def roster():
    answer = a.ask({'call': dict(node='local', session='', agent='', op='Sessions')})
    return answer.get('Sessions', []) if isinstance(answer, dict) else []


def frame():
    return page.frame_locator('iframe.shown')


def shot(name):
    page.mouse.move(640, 500)
    page.wait_for_timeout(1200)
    page.screenshot(path=OUT/f'{name}.png')
    print('SHOT', name)


def shown():
    return frame().locator('#agents button[aria-current=true] .name')


def begins(folder, prompt, answer=None, name=None):
    before = {row['id'] for row in roster()}
    if not page.locator('#launch').is_visible():
        page.click('#new')
    page.fill('#folder', f'~/work/{folder}')
    page.click('#launch button')
    expect(page.locator('#launch')).to_be_hidden(timeout=450000)
    expect(shown()).to_contain_text(f'{folder} · new', timeout=20000)
    box = frame().locator('textarea:visible')
    box.fill(prompt)
    box.press('Enter')
    if answer:
        frame().locator('#log').get_by_text(answer).first.wait_for(timeout=30000)
    row = next(row for row in roster() if row['id'] not in before)
    if name:
        (a.home/'sessions'/row['id']/'name').write_text(name)


def look(name):
    frame().locator('#agents button').filter(has_text=name).first.click()
    expect(shown()).to_contain_text(name)


def pictures():
    page.goto(Path(a.ask({'open': 'current'})).as_uri(), wait_until='commit')
    page.wait_for_selector('#machine option', state='attached')
    begins('website', 'Fix the login page', 'The eleven tests')
    begins('bookshop', 'Which books are out of stock?', 'order the other two', 'stock list')
    begins('garden', 'Plan the vegetable beds for spring', 'middle of March')
    begins('bookshop', 'Run all the tests, then tidy up the basket', name='basket')
    wait(lambda: (a.work/'bookshop/began').exists())
    expect(frame().locator('#agents')).to_contain_text('basket', timeout=15000)
    expect(frame().locator('#agents')).to_contain_text('Fix the login page', timeout=15000)
    frame().locator('.tool').first.wait_for()
    shot('1-sessions-one-working')
    look('Fix the login page')
    shot('2-a-conversation')

    page.click('#new')
    page.fill('#folder', '~/work/website')
    expect(page.locator('#model option')).to_have_count(3)
    shot('3-new-session-form')
    # The list is drawn by the window system and not in the page, so the screen is taken.
    page.focus('#model')
    page.keyboard.press('Alt+ArrowDown')
    page.wait_for_timeout(1200)
    x, y = page.evaluate('[Math.round(mozInnerScreenX), Math.round(mozInnerScreenY)]')
    sp.run(['import', '-window', 'root', '-crop', f'1280x800+{x}+{y}', '+repage', OUT/'4-new-session-model-list.png'], check=True)
    print('SHOT 4 at', x, y)
    page.keyboard.press('Escape')
    page.fill('#folder', '~/work/webiste')
    page.click('#launch button')
    expect(page.locator('#result')).to_contain_text('There is no folder')
    shot('5-failed-start')
    page.click('#new')

    look('basket')
    page.click('#end')
    expect(page.locator('#bar')).to_contain_text('still working')
    shot('6-end-session-question')
    page.click('#bar button:text("Leave it")')

    look('Plan the vegetable')
    box = frame().locator('textarea:visible')
    box.fill('Make the page lighter and calmer')
    box.press('Enter')
    page.locator('#bar button:text("Change to it")').wait_for(timeout=60000)
    shot('7-changed-page-offered')
    page.click('#bar button:text("Change to it")')
    wait(lambda: frame().locator('body').evaluate('getComputedStyle(document.body).backgroundColor') == 'rgb(250, 247, 240)')
    shot('8-changed-page-in-use')
    look('Fix the login page')
    shot('9-changed-page-conversation')


def script(path, text):
    path.write_text('#!/bin/sh\n' + text)
    path.chmod(0o755)


model.Model = Model
model.serve()
a = Machine('laptop')
# What a person has as their home here is the folder above the machine's own.
for folder in ('website', 'bookshop', 'garden'):
    (a.work/folder).mkdir()
script(a.work/'bookshop/check.sh', 'touch began\necho "basket: 14 passed"\necho "search: 9 passed"\necho "payment: running"\nwhile ! test -f /tmp/shots-release; do sleep .2; done\n')
script(a.work/'garden/lighter.sh', f'''set -e
page="{a.home}/node/page"
mkdir "$page.new"
cp "{UI}" "$page.new/style.css"
cat >> "$page.new/style.css" <<'END'
body {{ background: #faf7f0; color: #2c2a26; }}
button, textarea {{ background: #ffffff; border-color: #d9d2c3; }}
pre, .user {{ background: #efe9db; }}
#agents .status, .thought, .tool, #nodes, #pending, #notices {{ color: #6b665c; }}
#agents [aria-current=true] {{ border-color: #3f7d58; background: #e6f0e8; }}
END
mv "$page.new" "$page"
echo "wrote page/style.css"
''')
for at, name in enumerate(('ollama/qwen3-coder', 'ollama/qwen3.5')):
    old = a.home/f'sessions/170000000{at}-1'
    (old/'files').mkdir(parents=True)
    (old/'saved').touch()
    (old/'files/meta.json').write_text(json.dumps({'title': 'earlier', 'model': name, 'updated': at + 1}))
a.start()
try:
    with sync_playwright() as pw:
        browser = pw.firefox.launch(headless=False)
        page = browser.new_page(viewport={'width': 1280, 'height': 800})
        try:
            pictures()
        except BaseException:
            page.screenshot(path=OUT/'failed.png')
            raise
        browser.close()
finally:
    Path('/tmp/shots-release').touch()
    a.proc.terminate()
    a.proc.wait(5)
