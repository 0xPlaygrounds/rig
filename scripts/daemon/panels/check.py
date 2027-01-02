"""Exercise the page's controls with real keys in both browsers."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from playwright.sync_api import sync_playwright, expect
from form import settings, plugins


def pick(page):
    page.evaluate('''async () => {
      const {picker} = await import('./picker.js')
      const root = document.body.appendChild(document.createElement('section'))
      root.className = 'over'
      window.openPick = data => picker(root, data, (items,text) => window.answer = [items,text], () => window.cancelled = true)
      openPick({title:'Models', selected:'0', multiple:true, items:[
        {id:'0',label:'Parent'}, {id:'1',label:'First',parent:'0',detail:[['Price','$3']]},
        {id:'2',label:'Other', checked:true}]})
    }''')
    expect(page.locator('.over input')).to_be_focused()
    key = page.keyboard.press
    key('ArrowRight')
    key('ArrowDown')
    expect(page.locator('.picker .more')).to_contain_text('$3')
    key('Tab')
    key('Enter')
    assert page.evaluate('answer[0].sort()') == ['1', '2']
    page.evaluate("openPick({title:'Login',free_text:true,secret:true,items:[]})")
    expect(page.locator('.picker input')).to_have_attribute('type','password')
    page.keyboard.type('never-echo')
    key('Enter')
    assert page.evaluate('answer') == [[], 'never-echo']
    expect(page.locator('.picker input')).to_have_value('')
    key('Escape')
    assert page.evaluate('cancelled')


def check():
    files = partial(SimpleHTTPRequestHandler, directory='crates/rig-cli/web/ui')
    with ThreadingHTTPServer(('127.0.0.1', 0), files) as server, sync_playwright() as pw:
        Thread(target=server.serve_forever, daemon=True).start()
        for engine in (pw.firefox, pw.chromium):
            browser = engine.launch()
            page = browser.new_page(viewport={'width':1000,'height':560})
            page.add_init_script('window.rig={listen:f=>window.tell=f,send(){}}')
            page.goto(f'http://127.0.0.1:{server.server_port}/')
            pick(page)
            print('PASS',engine.name,'picker',flush=True)
            page.reload()
            settings(page)
            print("PASS", engine.name, "settings", flush=True)
            page.reload()
            plugins(page)
            print("PASS", engine.name, "plugins", flush=True)
            browser.close()
        server.shutdown()


if __name__ == '__main__':
    check()
