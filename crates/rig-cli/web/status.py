"""Exercise all meter fields without depending on a provider that bills by token."""
from pathlib import Path
from playwright.sync_api import sync_playwright


with sync_playwright() as pw:
    for engine in (pw.firefox, pw.chromium):
        with engine.launch() as browser:
            page = browser.new_page()
            page.route('http://rig.test/**', lambda r: r.fulfill(headers={'Access-Control-Allow-Origin': '*'}, path=Path(__file__).parent / 'ui' / 'status.js'))
            page.set_content('''<div id="status"><span id="context"></span></div>''')
            page.evaluate('''async () => {
                const { status } = await import('http://rig.test/status.js')
                const data = {turn:'this turn $1', tokens:'↑17 ↓3', cache:'cache 6', cost:'$5+', budget:'$25 left'}
                const parts = Object.entries(data).map(([name,text]) => ({name,text}))
                const page = {
                    target:'a', agent:{}, $:id => document.getElementById(id),
                    row:(className,textContent) => Object.assign(document.createElement('div'), {className,textContent}),
                    call: async target => ({parts: target === 'a' ? parts : []}),
                }
                const meter = status(page)
                meter.mark()
                window.switchAgent = () => { page.target = 'b'; meter.mark() }
            }''')
            page.locator('[data-part="tokens"]').wait_for(timeout=3000)
            assert page.locator('[data-part]').all_text_contents() == ['this turn $1', '↑17 ↓3', 'cache 6', '$5+', '$25 left']
            page.evaluate('switchAgent()')
            assert page.locator('[data-part]').count() == 0
            print(engine.name, 'meter ok')
