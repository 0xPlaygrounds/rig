"""Exercise all meter fields without depending on a provider that bills by token."""
from pathlib import Path
from playwright.sync_api import sync_playwright


with sync_playwright() as pw:
    for engine in (pw.chromium, pw.firefox):
        with engine.launch() as browser:
            page = browser.new_page()
            page.route('http://rig.test/**', lambda r: r.fulfill(headers={'Access-Control-Allow-Origin': '*'}, path=Path(__file__).parent / 'ui' / 'status.js'))
            page.set_content('''<div id="status"><span id="model"></span><span id="effort"></span><span id="doing"></span><span id="context"></span></div>''')
            page.evaluate('''async () => {
                const { status } = await import('http://rig.test/status.js')
                const data = {turn:'this turn $1', tokens:'↑17 ↓3', cache:'cache 6', cost:'$5+', budget:'$25 left', fast:'fast', cache_retention:'cache 1h', context:'ctx ?/1.0M', custom:'custom value'}
                const parts = Object.entries(data).map(([name,text]) => ({name,text}))
                const page = {
                    target:'a', agent:{session:'agenda', about:{model:'vendor/hosted'}}, $:id => document.getElementById(id),
                    row:(className,textContent) => Object.assign(document.createElement('div'), {className,textContent}),
                    call: async target => ({parts: target === 'a' ? parts : [], directory:'/srv/dir', version:'0.48.0', question: target === 'a' ? '27' : null, hide:['reasoning']}),
                }
                const meter = status(page)
                meter.mark()
                window.switchAgent = () => { page.agent = {}; page.target = 'b'; meter.mark() }
            }''')
            page.locator('[data-part="tokens"]').wait_for(timeout=3000)
            for part in ['this turn $1', '↑17 ↓3', 'cache 6', '$5+', '$25 left', 'fast', 'cache 1h', 'ctx ?/1.0M', 'custom value']:
                assert part in page.locator('[data-part]').all_text_contents(), part
            page.locator('#details').click(timeout=2000)
            for text in ['agenda', 'vendor/hosted', '/srv/dir', '0.48.0', '27']:
                assert text in page.locator('#measures').inner_text(), text
            assert page.locator('#effort').is_hidden()
            assert page.locator('#context').is_hidden()
            page.evaluate('switchAgent()')
            assert page.locator('[data-part]').count() == 0
            page.locator('[data-part="model"]').wait_for(timeout=3000)
            assert '/model' in page.locator('[data-part="model"]').inner_text()
            assert page.locator('#measures').is_hidden()
            print(engine.name, 'meter ok')
