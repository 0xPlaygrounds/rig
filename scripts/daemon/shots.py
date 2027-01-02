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
STEPS = {'Fix the login page': [('shell', {'command': './tests.sh'}), ('read', {'path': 'login.js'}), ('shell', {'command': "sed -i 's/submit()/check()/' login.js"}), ('shell', {'command': './tests.sh'})]}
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
        made = sum(1 for m in req['messages'] if m['role'] == 'assistant' and m.get('tool_calls'))
        if asked in STEPS and made < len(STEPS[asked]):
            tool, args = STEPS[asked][made]
            call = {'index': 0, 'id': f'step{made}', 'type': 'function', 'function': {'name': tool, 'arguments': json.dumps(args)}}
            finish, message = 'tool_calls', {'role': 'assistant', 'content': None, 'tool_calls': [call]}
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
    """At both sizes: a laptop's, and that of a handheld."""
    for wide, high in ((1280, 800), (1000, 560)):
        page.set_viewport_size({'width': wide, 'height': high})
        page.mouse.move(wide/2, high*.6)
        page.wait_for_timeout(1200)
        page.screenshot(path=OUT/f'{name}-{wide}.png')
    page.set_viewport_size({'width': 1280, 'height': 800})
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


STATES = [('website · Fix the login page', 'Working', 'runs shell'), ('stock list', 'Done', 'done'), ('basket', 'Waiting', 'waits for you at the machine'),
          ('garden · new', 'Idle', 'idle'), ('mails', 'Failed', 'failed'), ('attic', 'Stopped', 'stopped'), ('boat · new', 'Starting', 'begins once its tools are ready'),
          ('photos', 'Unknown', 'its machine is not reachable')]


def starts(folder):
    page.click('#new')
    page.fill('#folder', f'~/work/{folder}')
    page.click('#launch button')
    expect(page.locator('#launch')).to_be_hidden(timeout=450000)
    expect(shown()).to_contain_text(f'{folder} · new', timeout=20000)


def pictures():
    page.goto(Path(a.ask({'open': 'current'})).as_uri(), wait_until='commit')
    page.wait_for_selector('#machine option', state='attached')
    page.wait_for_timeout(2500)
    shot('0-no-session')
    begins('website', 'Fix the login page', 'The eleven tests')
    begins('bookshop', 'Which books are out of stock?', 'order the other two', 'stock list')
    begins('garden', 'Plan the vegetable beds for spring', 'middle of March')
    begins('bookshop', 'Run all the tests, then tidy up the basket', name='basket')
    wait(lambda: (a.work/'bookshop/began').exists())
    expect(frame().locator('#agents')).to_contain_text('basket', timeout=15000)
    expect(frame().locator('#agents')).to_contain_text('Fix the login page', timeout=15000)
    frame().locator('.chat:not([hidden]) .tool').first.wait_for()
    shot('2-sessions-one-working')
    starts('website')
    shot('1-empty')
    look('Fix the login page')
    shot('3-code-and-steps')
    look('stock list')
    shot('3b-another-session')
    page.click('#new')
    page.fill('#folder', '~/work/website')
    expect(page.locator('#model option')).to_have_count(3)
    shot('4-new-session')
    page.fill('#folder', '~/work/webiste')
    page.click('#launch button')
    expect(page.locator('#result')).to_contain_text('There is no folder')
    page.click('#new')
    look('basket')
    page.click('#end')
    expect(page.locator('#bar')).to_contain_text('still working')
    shot('5-question')
    page.click('#bar button:text("Leave it")')
    page.evaluate("""async states => {
      const { open } = await import('/page.js')
      const shown = document.querySelector('iframe.shown')
      window.probe = await open(shown.src)
      shown.className = ''
      probe.frame.className = 'shown'
      const agents = states.map(([name, state, status], i) => ({ target: `k${i}`, node: 'laptop', group: `demo ${name}`, session: name, name, state, status, busy: state === 'Working', turn: state === 'Working' ? 'r 1' : null, old: false }))
      await probe.tell([{ t: 'world', nodes: [{ name: 'laptop', why: null }], agents, companion: 'k1' },
        { t: 'chat', target: 'k2', place: '', first: 0, pending: [], rows: [{ id: 'a', kind: 'user', text: 'Tidy up the basket' }, { id: 'b', kind: 'agent', text: 'I have moved the sums into a file of their own.\\n\\n1. Nothing else used them.\\n2. The tests pass.\\n\\nShall I delete the old file too?' }] }])
    }""", STATES)
    shot('6-all-states')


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
script(a.work/'website/tests.sh', 'if test -f tried; then echo "login: 11 passed"; else touch tried; echo "login: 10 passed, 1 failed"; echo "  a wrong address is not told"; exit 1; fi\n')
(a.work/'website/login.js').write_text("form.addEventListener('submit', event => {\n  event.preventDefault()\n  form.submit()\n})\n")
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
