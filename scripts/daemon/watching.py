"""The paired desktop as a person sees it. Run desktop.py with WATCH=1."""
from pathlib import Path
from playwright.sync_api import sync_playwright


def watch(machine):
    failures = []
    with sync_playwright() as pw:
        for engine in [pw.firefox, pw.chromium]:
            with engine.launch() as browser:
                page = browser.new_page(viewport={'width': 1200, 'height': 700})
                page.on('pageerror', lambda why: failures.append(str(why)))
                try:
                    check(machine, page)
                    print('PASS', engine.name, 'paired desktop, layout, hide and resume')
                except Exception as error:
                    failures.append((engine.name, repr(error)))
    assert not failures, failures


def check(machine, page):
    seen = []
    page.on('request', lambda request: seen.append(request.post_data_json) if request.url.endswith('/desktop') else None)
    page.goto(Path(machine.ask({'open': 'current'})).as_uri(), wait_until='commit')
    talk = page.locator('iframe.shown')
    talk.wait_for()
    view = page.locator('#desktop')
    view.wait_for(timeout=10000)
    wide = view.bounding_box()
    assert wide['x'] >= talk.bounding_box()['width'] - 1 and wide['width'] == 600, wide
    assert view.evaluate('n => n.width > 0 && n.getContext("2d").getImageData(0,0,1,1).data[3] === 255')
    page.set_viewport_size({'width': 600, 'height': 900})
    tall = view.bounding_box()
    assert tall['y'] >= talk.bounding_box()['height'] - 1 and tall['height'] == 375, tall
    page.wait_for_timeout(1200)
    assert seen[0]['after'] is None and seen[-1]['after'] is not None, seen
    for visible in [False, True]:
        page.keyboard.press('Control+b')
        page.frame_locator('iframe.shown').locator('#commands').wait_for()
        page.keyboard.press('d')
        view.wait_for(state='visible' if visible else 'hidden', timeout=5000)
        if not visible:
            count = len(seen)
            page.wait_for_timeout(1500)
            assert len(seen) == count, seen
    assert seen[count]['after'] is None, seen
