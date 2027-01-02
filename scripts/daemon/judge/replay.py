"""Capture actual browser and session traffic, plus a view at three widths."""
import base64
import json
import sys
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright, expect
from owners import Owner, start, row, picture
import faults

out = Path('target/judge') / sys.argv[1]
out.mkdir()
requests, events, errors = [], [], []


def record(req):
    if req.url.endswith("/call"):
        page.token = req.headers["x-rig-token"]
    data = req.post_data
    if data:
        try: data = json.loads(data)
        except ValueError: pass
    path = urlsplit(req.url).path
    if path in ('/enter','/hello','/prove'):
        data = dict.fromkeys(data,'redacted')
    requests.append([req.method, '/open' if req.url.startswith('file:') else path, data])


def save(name, value):
    (out/name).write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=1)+'\n')


def view(body):
    fields = body.locator('textarea:visible,input:visible,select:visible,button:visible').evaluate_all('''els => els.map(e =>
      [e.localName, e.type, e.ariaLabel, e.title, e.ariaCurrent, e.disabled, e.checked,
       e.value, e.selectionStart, e.selectionEnd, e.matches(':focus')])''')
    return dict(text=body.inner_text(),structure=body.aria_snapshot(),fields=fields)


def capture(name):
    print(name)
    for width,height in [(390,844),(1024,768),(1600,900)]:
        page.set_viewport_size(dict(width=width,height=height))
        page.wait_for_timeout(260)
        stem = f'{name}-{width}'
        body = frame.locator('body')
        save(stem+'.json',view(body))
        if width == 1600 and 'faults' in sys.argv:
            faults.plant(name,body,view)
        page.screenshot(path=out/(stem+'.png'),animations='disabled')
    assert not errors, errors


def see(text):
    expect(frame.locator('body')).to_contain_text(text,timeout=12000)


def history(n):
    owner.scene('idle',[row(i,f'Entry {i}: **fir** and `cedar`') for i in range(n)])
    see(f'Entry {n-1}:')
    # Force layout of the skipped rows before resizing. Otherwise the number
    # of 120px estimates shifts a few fractional baselines by one pixel.
    frame.locator('#log [data-id]').evaluate_all('els => els.forEach(e => e.innerText)')
    page.wait_for_timeout(400)


def scenes():
    see('Ready')
    see('Archive')
    atlas = frame.get_by_role('button', name='Atlas').first
    archive = frame.get_by_role('button', name='Archive').first
    box = frame.locator('#composer textarea:visible')
    box.click()
    page.keyboard.type('cedar')
    page.keyboard.press('ArrowLeft')
    archive.click()
    see('Old owner')
    box.fill('other draft')
    page.keyboard.press('Home')
    expect(frame.locator('#notices')).to_be_empty()
    capture('older')
    atlas.click()
    expect(box).to_have_value('cedar')
    capture('caret')
    page.keyboard.press('End')
    page.keyboard.press('Enter')
    see('done')
    capture('sent')
    expect(frame.locator('#notices')).to_be_empty(timeout=10000)
    history(100)
    capture('history')
    owner.scene('working',[row('thinking','Looking','notice',by='Reasoning')])
    see('Looking')
    expect(frame.get_by_role('button',name='alpha / Atlas (fox), working')).to_be_visible()
    capture('thinking')
    owner.scene('working',[row('thinking','Looking closer','notice',by='Reasoning'),
        row('job','','tool',call=dict(tool='shell',arguments='{"command":"ls"}',status='running'))])
    owner.live = dict(id='job',holds=[],elapsed=4,output='cedar.txt')
    see('cedar.txt')
    capture('shell')
    owner.scene('asking',[row(1,'Choose a tree')])
    owner.question = dict(id='tree',allowed=True,title='Plant',text='Which tree?',free=True,
                          choices=[dict(id='elm',label='Elm')])
    frame.get_by_label('Elm').check()
    frame.get_by_placeholder('Your answer').fill('north')
    capture('form')
    frame.get_by_text('Answer',exact=True).click()
    expect(frame.get_by_label('Elm')).to_have_count(0)
    owner.scene('idle',[row(1,'Team')],True)
    see('Scout')
    capture('helpers')
    owner.scene('idle',[row(1,'Choices')])
    see('Choices')
    page.keyboard.press('Control+b')
    expect(frame.locator('#commands')).to_be_visible()
    page.keyboard.press('m')
    expect(frame.get_by_placeholder('local/cedar')).to_be_visible()
    capture('picker')
    page.keyboard.press('Escape')
    box.press('/')
    frame.locator('#paths:visible').wait_for()
    page.keyboard.type('help')
    page.keyboard.press('Enter')
    option = frame.get_by_role('option',name='Ash')
    expect(option).to_be_visible()
    capture('choice')
    option.click()
    expect(option).not_to_be_visible()
    revision = box.evaluate("async () => await rig.call(null,{op:'settings', revision:'a'})")
    assert revision['revision'] == 'b'
    save('settings.json',revision)
    owner.scene('idle',[row('image','[image]','notice'),row('view','','tool',call=dict(tool='virtual_desktop',arguments='{}',status='done'))])
    owner.image = True
    see('virtual_desktop')
    target = next(body['target'] for _,path,body in requests if path=='/call' and body['request']['op']=='model_options')
    pixels = page.evaluate("""async ([target,token]) => {
        const response = await fetch('desktop', {method:'POST', headers:{'x-rig-token':token},
            body:JSON.stringify({target,after:null})})
        if (!response.ok) throw Error(response.status)
        return [...new Uint8Array(await response.arrayBuffer())]
    }""",[target,page.token])
    assert base64.b64encode(bytes(pixels)) == picture()
    (out/'desktop.png').write_bytes(bytes(pixels))
    expect(frame.get_by_alt_text('Attached picture')).to_be_visible()
    capture('picture')
    owner.scene('stopped',[row(1,'Finished')])
    see('stopped')
    expect(page.locator('#desktop')).to_be_hidden()
    capture('ended')
    owner.scene('working',[row(1,'Still at work')])
    see('Still at work')
    see('working')
    owner.stale = True
    see('not up to date')
    capture('stale')


def border_and_delivery():
    # A broken page cannot own the border's way back.
    page.evaluate("document.body.tabIndex = -1; document.body.focus()")
    page.keyboard.press('Control+b')
    page.keyboard.press('b')
    expect(page.locator('#bar')).to_contain_text('There is no other version')
    page.locator('#bar button').click()
    expect(page.locator('#bar')).to_be_hidden()
    delivered = set(page.evaluate('Array.from(seen)'))
    assert {'answered','chat','pending','painted'} <= delivered, delivered


with sync_playwright() as pw:
    a,b = start()
    owner,old = Owner(a),Owner(b,True)
    browser = pw.chromium.launch()
    page = browser.new_page()
    page.set_default_timeout(11000)
    page.on('request',record)
    page.on('pageerror',lambda e: errors.append(str(e)))
    page.expose_function('observe',events.append)
    page.add_init_script('''globalThis.seen = new Set()
      const post = MessagePort.prototype.postMessage
      MessagePort.prototype.postMessage = function(m,...args) {
        if (m?.t === 'ask') seen.add(m.what)
        if (m?.t === 'tell') for (const message of m.messages) seen.add(message.t)
        if (m?.action || m?.call || m?.fault || m?.then || m?.command || m?.touched) observe(m)
        return post.call(this,m,...args)
      }''')
    page.goto(Path(a.ask({'open':'current'})).as_uri(),wait_until='commit')
    frame = page.frame_locator('iframe.shown')
    try:
        scenes()
        border_and_delivery()
    finally:
        raw = dict(http=requests,page=events,alpha=owner.trace,bravo=old.trace)
        save('raw.json',raw)
        print('errors',errors, 'events',len(events))
        browser.close()
    if 'faults' in sys.argv:
        faults.duplicate(raw)
