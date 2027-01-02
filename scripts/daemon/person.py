"""One person in Firefox at 1280 wide, with real sessions of one machine: what begins,
ends and names a session. Each line that passed says so."""
import json
import os
from pathlib import Path
import re
import signal
import subprocess as sp
import time
from playwright.sync_api import expect, sync_playwright
from lab import Machine, wait
from model import COMMAND, models, requests, serve
from view import Terminal

USUAL, OTHER = 'ollama/qwen3', 'ollama/qwen3-coder'


def call(op):
    return a.ask({'call': dict(node='local', session='', agent='', op=op)})


def roster():
    answer = call('Sessions')
    return answer.get('Sessions', []) if isinstance(answer, dict) else []


def asked(text):
    """The last request in which this was said last."""
    return next((at for at in reversed(range(len(requests))) if requests[at][-1] == text), None)


def frame():
    return page.frame_locator('iframe.shown')


def control(name):
    """Find session controls together, even when hidden for a check of where a key went."""
    menu = '[role="dialog"][aria-label="Commands"]'
    if name == 'Machine':
        page.locator(f'{menu}, iframe.shown').first.wait_for(state='attached')
    here = page if page.locator(menu).count() else frame()
    form = here.locator('form[aria-label="New session"]')
    if name == 'Commands':
        return here.locator(menu)
    if name == 'New session':
        return form
    if name == 'Confirmation':
        return here.locator('div[role="status"]' if here is page else '[role="status"][aria-label="Session"]')
    return form.get_by_label(re.compile(rf"^{name}\b"))


def tabs():
    return frame().locator('#agents button .name')


def shown():
    return frame().locator('#agents button[aria-current=true] .name')


def box():
    return frame().locator('textarea:visible')


def says(text):
    box().fill(text)
    box().press('Enter')


def command(key):
    """As the person does it: Ctrl+B, and then the key."""
    page.keyboard.press('Control+b')
    expect(control('Commands')).to_be_visible()
    page.keyboard.press(key)


def has_the_keys(who, after):
    """A bare key lands with `who`: the page, the form, or the list, which takes it and writes nothing."""
    # Long enough for a hand, and no locator, as that would put the focus where it ought to be.
    page.wait_for_timeout(150)
    read = lambda: dict(page=box().input_value(), form=control('Folder').input_value())
    before = read()
    page.keyboard.press('q')
    page.wait_for_timeout(50)
    got = [name for name, text in read().items() if text == before[name] + 'q']
    assert got == ([] if who == 'list' else [who]), (after, 'wanted', who, 'got', got, page.evaluate('document.activeElement.id || document.activeElement.localName'))
    if got:
        page.keyboard.press('Backspace')
    open_now = [control(it).is_visible() for it in ('Commands', 'New session')]
    assert open_now[0] == (who == 'list'), (after, open_now)


def takes():
    """A page that takes the focus, as its script can at any time."""
    box().evaluate('it => it.focus()')


def every_way():
    """Whoever is open has the keys, else the page, by each way in and out, and also when the page takes them."""
    press = page.keyboard.press
    beside = lambda: page.mouse.click(300, 300)
    form = lambda: (press('Control+b'), press('n'))
    again = lambda: (page.reload(), box().wait_for())
    ways = [
        ('the list, Esc', [(lambda: press('Control+b'), 'list'), (lambda: press('Escape'), 'page')]),
        ('the list, Ctrl+B', [(lambda: press('Control+b'), 'list'), (lambda: press('Control+b'), 'page')]),
        ('the list, a click beside it', [(lambda: press('Control+b'), 'list'), (beside, 'page')]),
        # The first one is to go to the session before, and there is only one.
        ('the list, Enter on what cannot be done, then on what can', [(lambda: press('Control+b'), 'list'), (lambda: press('Enter'), 'list'), (lambda: press('0'), 'page')]),
        ('the list, Enter', [(lambda: press('Control+b'), 'list'), (lambda: [press('ArrowDown') for _ in range(5)] + [press('Enter')], 'form'), (lambda: press('Escape'), 'page')]),
        ('the list, a reload', [(lambda: press('Control+b'), 'list'), (again, 'page')]),
        ('the form, Esc', [(form, 'form'), (lambda: press('Escape'), 'page')]),
        ('the form, a click in the page and back', [(form, 'form'), (beside, 'page'), (lambda: page.mouse.click(*middle(control('Folder'))), 'form'), (lambda: press('Escape'), 'page')]),
        ('the form, the list over it', [(form, 'form'), (lambda: press('Control+b'), 'list'), (lambda: press('Escape'), 'form'), (lambda: press('Escape'), 'page')]),
        ('a click in the conversation', [(beside, 'page')]),
        ('the form, a reload', [(form, 'form'), (again, 'page')]),
    ]
    for name, steps in ways:
        for taken in (False, True):
            has_the_keys('page', f'before {name}')
            for at, (does, who) in enumerate(steps):
                does()
                if taken and who != 'page':
                    page.wait_for_timeout(50)
                    takes()
                has_the_keys(who, f'{name}, step {at + 1}{", and the page took them" if taken else ""}')
    print(f'PASS the keys are where they belong, by {len(ways)} ways in and out, each also with a page that takes them')


def on_touch(browser):
    """As on a handheld: the page is as high as its window, though a finger hits more than what is seen."""
    begins('house')
    expect(control('New session')).to_be_hidden(timeout=90000)
    for high in (535, 562, 800):
        context = browser.new_context(viewport=dict(width=1000, height=high), device_scale_factor=2, has_touch=True)
        its = context.new_page()
        its.goto(Path(a.ask({'open': 'current'})).as_uri(), wait_until='commit')
        inner = its.frame_locator('iframe.shown')
        inner.locator('#agents button').first.wait_for()
        inner.locator('#agents button:not([data-state=Unknown])').first.tap()
        its.wait_for_timeout(300)
        for where in (its.locator('html'), inner.locator('html')):
            moved = where.evaluate('it => { const view = it.ownerDocument.defaultView; view.scrollTo(0, 99); it.scrollTop = 99; it.ownerDocument.body.scrollTop = 99; return [view.scrollY, it.scrollTop, it.ownerDocument.body.scrollTop, view.innerWidth - it.clientWidth] }')
            assert moved == [0, 0, 0, 0], (high, moved)
        line, send, reply = inner.locator('textarea:visible'), inner.locator('#send'), inner.locator('.session-command .reply')
        for words in (f'a finger says {high}', f'/srv/touched/{high}'):
            line.fill(words)
            send.tap()
            expect(line).to_have_value('', timeout=3000)
            wait(lambda: any(words in turn[-1] for turn in requests), 15)
        for begun, button in (('/hel', inner.locator('#paths > div').filter(has_text='/help').first), ('/help', send)):
            line.fill(begun)
            button.tap()
            expect(reply).to_contain_text('/model', timeout=15000)
            expect(line).to_have_value('')
            inner.locator('.session-command').get_by_text('Close', exact=True).tap()
            expect(reply).to_have_count(0)
        assert not any('/hel' in turn[-1] for turn in requests), requests
        context.close()
    print('PASS with touch too the page is as high as its window, never scrolls as a whole, and a finger sends words, a path and a command')


def another():
    """One more agent in this session, by its form and bare keys: no name, and the same folder."""
    command('t')
    expect(frame().locator('.new-agent')).to_be_visible()
    page.wait_for_timeout(300)
    page.keyboard.press('Enter')
    expect(frame().locator('.new-agent')).to_have_count(0, timeout=15000)


MISSED = []


def small(what, does, *given):
    """A step that the ones after it do not need. A miss is noted, the page set right, and all goes on."""
    try:
        does(*given)
    except Exception as why:
        MISSED.append(what)
        page.screenshot(path=f'missed-{len(MISSED)}.png')
        print('MISSED', what, '|', ' '.join(str(why).split())[:400], flush=True)
        # Esc only where something is open: in the line it stops the turn.
        for _ in range(3):
            if control('Commands').is_visible() or control('New session').is_visible() or frame().locator('.over').count():
                page.keyboard.press('Escape')
                page.wait_for_timeout(200)
        for it in frame().locator('.over button:text-matches("Close|Cancel")').all():
            it.click()
        box().click()
        box().fill('')


def commands_of_the_session():
    page.keyboard.press('/')
    page.keyboard.type('help')
    expect(frame().locator('#paths')).to_contain_text('/help', timeout=15000)
    page.keyboard.press('Enter')
    reply = frame().locator('.session-command .reply')
    expect(reply).to_contain_text('/model', timeout=15000)
    page.keyboard.press('Escape')
    expect(frame().locator('.session-command')).to_have_count(0)
    print('PASS a command of the session runs from the list, and says what it did')


def fast():
    """A command is one before its list is there too."""
    reply = frame().locator('.session-command .reply')
    for _ in range(12):
        page.wait_for_timeout(30)
        page.keyboard.type('/help')
        page.keyboard.press('Enter')
        expect(reply).to_contain_text('/model', timeout=5000)
        page.keyboard.press('Escape')
        expect(frame().locator('.session-command')).to_have_count(0)
    print('PASS however fast somebody types a command, all of it arrives')


def renames():
    took = []
    for _ in range(10):
        command('r')
        began = time.monotonic()
        # As somebody does who looks. What is typed before is for the message: page-owner.md.
        expect(frame().locator('.over input').first).to_be_focused()
        took.append(round((time.monotonic() - began)*1000))
        page.keyboard.press('Escape')
        expect(frame().locator('.over')).to_have_count(0)
    print('a field opened by a command has the keys after', sorted(took), 'ms', flush=True)
    command('r')
    expect(frame().locator('.over input').first).to_be_focused()
    page.keyboard.type('roofer')
    page.keyboard.press('Enter')
    expect(tabs().first).to_contain_text('roofer', timeout=15000)
    # Until the answer is there the form stays, and has the keys.
    expect(frame().locator('.over')).to_have_count(0, timeout=15000)
    has_the_keys('page', 'after a rename')
    print('PASS a new name is in the row, and the form is closed')


def rename_without_a_pause():
    """What is typed at once after a command that opens a field is for the field, and never a message."""
    asked = len(requests)
    command('r')
    page.keyboard.type('thatcher')
    page.keyboard.press('Enter')
    expect(tabs().filter(has_text='thatcher').first).to_be_visible(timeout=6000)
    expect(frame().locator('.over')).to_have_count(0, timeout=6000)
    assert any(row.get('name') == 'thatcher' for row in roster()), roster()
    assert len(requests) == asked and box().input_value() == '', (requests[asked:], box().input_value())
    print('PASS a name typed without a pause is the name')


def no_name():
    """The rest goes by the names that nobody gave."""
    (a.home/'sessions'/roster()[0]['id']/'name').unlink(missing_ok=True)
    expect(tabs().first).to_contain_text('house · new', timeout=15000)


def quits():
    """/quit in the window is the end of this session, and asks first."""
    page.keyboard.press('/')
    page.keyboard.type('quit')
    expect(frame().locator('#paths')).to_contain_text('/quit', timeout=15000)
    page.keyboard.press('Enter')
    expect(control('Confirmation')).to_contain_text('End the session house')
    control('Confirmation').get_by_role('button', name='Keep it', exact=True).click()
    expect(control('Confirmation')).to_be_hidden()
    assert len(roster()) == 1
    has_the_keys('page', 'after /quit was taken back')
    print('PASS /quit asks by name, and ends nothing by itself')


def news():
    """What comes by itself leaves alone what is open: it stays, with its words, its keys and the agent it is for."""
    press, type_ = page.keyboard.press, page.keyboard.type
    over = lambda name: frame().locator(f'.over{name}')
    open_ = [
        ('the list', lambda: press('Control+b'), lambda: control('Commands'), False),
        ('the form of a new session', lambda: command('n'), lambda: control('New session'), True),
        ('the form of a name', lambda: command('r'), lambda: over('.agent-profile'), True),
        ('the form of a new agent', lambda: command('t'), lambda: over('.new-agent'), True),
        ('the list of agents', lambda: command('T'), lambda: over('.agent-switch'), True),
        ('the question', lambda: command('E'), lambda: control('Confirmation').get_by_role('button', name='End the session', exact=True), False),
    ]
    offers = lambda: control('Confirmation').get_by_role('button', name=re.compile('^Show '))
    told = lambda: frame().locator('#notices').inner_text()
    writes = lambda: frame().locator('body').evaluate("() => document.activeElement.value ?? ''")
    wrong = []
    first, = roster()
    name = a.home/'sessions'/first['id']/'name'
    name.write_text('homestead')
    home = frame().locator('#agents button').filter(has_text='homestead')
    expect(home).to_be_visible(timeout=15000)
    for what, opens, where, field in open_:
        for kind in ('is ready', 'has ended'):
            known = {row['id'] for row in roster()}
            rows = tabs().count()
            held = None
            if kind == 'is ready':
                begins('house')
                # That form is the one that starts it. Any other is open beside it.
                if what == 'the form of a new session':
                    expect(tabs()).to_have_count(rows + 1, timeout=90000)
                    expect(control('New session')).to_be_hidden()
                    home.click()
                    continue
                box().click()
            else:
                # It is held still until something is open, as one is that has much to put away.
                held, = [row['pid'] for row in roster() if row['id'] != first['id']]
                frame().locator('#agents button').filter(has_not_text='homestead').click()
                # Who got there by himself needs no offer any more.
                expect(offers()).to_have_count(0)
                sure = control('Confirmation').get_by_role('button', name='End the session', exact=True)
                # A busy machine may have to be asked again, and the page says so.
                for _ in range(5):
                    command('E')
                    expect(control('Confirmation')).to_contain_text(re.compile('End the session house|Try again'))
                    if sure.is_visible():
                        break
                    page.wait_for_timeout(1500)
                expect(control('Confirmation')).to_contain_text('End the session house')
                os.kill(held, signal.SIGSTOP)
                sure.click()
                home.click()
            opens()
            try:
                expect(where()).to_be_visible(timeout=3000)
                page.wait_for_timeout(200)
                if field:
                    type_('ab')
                    assert writes() == 'ab', f'its field has {writes()!r} before anything came'
                early = {row['id'] for row in roster()} != known
                if held:
                    os.kill(held, signal.SIGCONT)
                    held = None
                wait(lambda: {row['id'] for row in roster()} != known, 60)
                expect(tabs()).to_have_count(rows + (1 if kind == 'is ready' else -1), timeout=10000)
                page.wait_for_timeout(700)
                print(f'{what}, {kind}{", which came early" if early else ""}: {shown().inner_text()!r}', flush=True)
                assert where().is_visible(), 'it is gone'
                assert home.get_attribute('aria-current') == 'true', f'another agent is in sight: {shown().inner_text()}'
                if field:
                    type_('c')
                    assert writes() == 'abc', f'the next letter is not in it: {writes()!r}'
                assert box().input_value() == '', f'the message has {box().input_value()!r}'
            except Exception as why:
                wrong.append(f'{what}, {kind}: {" ".join(str(why).split())[:160]} | bar {control("Confirmation").inner_text()!r}, notices {told()!r}, rows {tabs().all_inner_texts()}')
                print('WRONG', wrong[-1], flush=True)
            if held:
                os.kill(held, signal.SIGCONT)
            # Once it is closed the news is told. Beside a question it is told at once, above the line.
            heard = told()
            keep = control('Confirmation').get_by_role('button', name='Keep it', exact=True)
            if keep.count():
                keep.click()
            elif where().count() and where().is_visible():
                press('Escape')
            expect(where()).to_be_hidden()
            page.wait_for_timeout(700)
            if kind == 'is ready' and 'is ready' not in heard + control('Confirmation').inner_text():
                wrong.append(f'{what}: nobody said that the new one is ready')
                print('WRONG', wrong[-1], flush=True)
            home.click()
            box().fill('')
            if kind == 'has ended':
                expect(tabs()).to_have_count(1, timeout=20000)
    # The form that started one is used for the next before that is ready, opened anew or as it is.
    (a.work/'my-second-folder').mkdir(exist_ok=True)
    for anew in (True, False):
        said, rows = len(requests), tabs().count()
        box().fill('half a tho')
        begins('house')
        if anew:
            press('Escape')
            command('n')
        control('Folder').fill('')
        type_('my-second-')
        expect(tabs()).to_have_count(rows + 1, timeout=90000)
        page.wait_for_timeout(1200)
        type_('folder')
        how = 'opened anew' if anew else 'as it is'
        got = (control('New session').is_visible(), control('Folder').input_value(), home.get_attribute('aria-current'), box().input_value())
        if got != (True, 'my-second-folder', 'true', 'half a tho'):
            wrong.append(f'the form of the next session, {how}: {got}')
            print('WRONG', wrong[-1], flush=True)
        press('Enter')
        expect(tabs()).to_have_count(rows + 2, timeout=90000)
        # This one he waits for.
        expect(shown()).to_contain_text('my-second-folder', timeout=15000)
        assert len(requests) == said, requests[said:]
        home.click()
        box().fill('')
        for row in roster():
            if row['id'] != first['id']:
                sp.run([a.env['CROSS_RIG'], 'node', 'stop', row['id'], '--yes'], env=a.env, check=True, stdout=sp.DEVNULL)
        expect(tabs()).to_have_count(1, timeout=20000)
        # Nor does anybody for what is gone.
        expect(offers()).to_have_count(0)
    name.unlink()
    assert not wrong, wrong
    print('PASS news that comes by itself leaves a list, a form and a question as they are')


def refusals():
    gone = frame().locator('body').evaluate("() => rig.call('k0', { op: 'commands' }).then(() => 'answered', ({ why }) => why)")
    unknown = frame().locator('body').evaluate("() => rig.call(null, { op: 'unheard of' }).then(() => 'answered', ({ why }) => why)")
    assert (gone, unknown) == ('gone', 'invalid'), (gone, unknown)
    print('PASS a page that asks for what is not there hears why')


def middle(what):
    it = what.bounding_box()
    return it['x'] + it['width']/2, it['y'] + it['height']/2


def uncovered(what):
    """The row of names is the last line, and the last agent can be pressed."""
    below = page.locator('iframe.shown').bounding_box()
    assert below['x'] == below['y'] == 0 and below['width'] == 1280 and below['height'] == 800, (what, below)
    row = frame().locator('#agents').bounding_box()
    assert row['y'] + row['height'] >= 799 and row['height'] < 45, (what, row)
    # It fails if anything else would get the click.
    frame().locator('#agents button').last.click()


def begins(folder, model=None):
    if not control('New session').is_visible():
        command('n')
    expect(control('Model').locator('option').first).to_have_text(USUAL)
    control('Folder').fill(folder)
    if model:
        control('Model').select_option(model)
    control('New session').get_by_role('button', name='Start', exact=True).click()


def looks():
    """Of a session that works and is in sight, while the tab asks something."""
    # The page hears of it a moment after the session itself knows.
    expect(frame().locator('#agents button[aria-current=true]')).to_have_attribute('data-state', 'Working', timeout=15000)
    expect(frame().locator('#agents button[aria-current=true] .mark')).to_have_text('●')
    expect(frame().locator('#model')).to_have_text('qwen3')
    expect(frame().locator('#doing')).to_contain_text('running tools…')
    expect(frame().locator('.tool .head').first).to_have_text(f'running: {COMMAND}')
    assert 'alpha' not in ' '.join(tabs().all_inner_texts())
    print('PASS the marks and the line of status, a command reads as one, one machine goes unnamed')


def no_numbers():
    text = ' '.join(tabs().all_inner_texts())
    assert not [row['id'] for row in roster() if row['id'] in text], text


def person():
    page.goto(Path(a.ask({'open': 'current'})).as_uri(), wait_until='commit')
    control('Machine').locator('option').first.wait_for(state='attached')

    begins('huose')
    expect(control('New session').locator('output')).to_contain_text('There is no folder')
    expect(control('New session').locator('output')).to_contain_text('huose')
    assert control('New session').is_visible() and control('Folder').input_value() == 'huose'
    assert not (a.work/'huose').exists() and roster() == []
    print('PASS a wrong folder is said, makes nothing and keeps the form')

    assert control('Model').locator('option:checked').inner_text() == USUAL
    begins('house')
    expect(control('New session').locator('output')).to_contain_text('Starting')
    expect(control('New session')).to_be_hidden(timeout=450000)
    expect(shown()).to_contain_text('house · new', timeout=15000)
    expect(box()).to_be_focused()
    no_numbers()
    print('PASS the form closes and the new session is in sight')
    small('the keys, by every way in and out', every_way)
    small('a command of the session', commands_of_the_session)
    small('a command typed fast', fast)
    small('a rename', renames)
    small('a name typed without a pause after Ctrl+B r', rename_without_a_pause)
    no_name()
    small('refusals', refusals)
    small('/quit', quits)
    small('news that comes by itself', news)

    first, = roster()
    says('PleaseRun the roof')
    wait(lambda: (a.work/'house/began').exists())
    assert models[-1] == 'qwen3', models
    command('x')
    expect(control('Confirmation')).to_contain_text('was not closed')
    control('Confirmation').get_by_role('button', name='All right', exact=True).click()
    command('E')
    expect(control('Confirmation')).to_contain_text('one still works')
    try:
        looks()
    except AssertionError as why:
        MISSED.append('the looks while it works')
        print('MISSED the looks while it works |', ' '.join(str(why).split())[:400], flush=True)
    # Esc in the line answers the question before it stops anything.
    box().click()
    page.keyboard.press('Escape')
    expect(control('Confirmation')).to_be_hidden()
    page.wait_for_timeout(1500)
    assert [agent['state'] for row in roster() for agent in row['agents']] == ['working'], roster()
    another()
    expect(shown()).to_contain_text('new agent', timeout=15000)
    assert len(roster()) == 1 and len(roster()[0]['agents']) == 2
    print('PASS a working agent is not closed, and its session only asks')

    says('paint the door')
    wait(lambda: asked('paint the door') is not None)
    assert not any('roof' in turn for turn in requests[asked('paint the door')]), requests
    expect(shown()).to_contain_text('paint the door', timeout=15000)
    (a.work/'house/release').touch()
    wait(lambda: (a.work/'house/effects').exists())
    wait(lambda: roster()[0].get('first'))
    expect(tabs().first).to_contain_text('house · PleaseRun the roof')
    assert (a.work/'house/effects').read_text().splitlines() == ['done']
    wait(lambda: all(agent['state'] == 'done' for agent in roster()[0]['agents']))
    expect(frame().locator('#agents [data-state=Done]')).to_have_count(2, timeout=15000)
    another()
    expect(tabs()).to_have_count(3, timeout=15000)
    expect(shown()).to_contain_text('new agent', timeout=15000)
    assert control('Confirmation').is_hidden()
    no_numbers()
    print('PASS a new agent has an empty conversation, and nothing is asked while all rests')

    # One closes an agent, and never its session.
    for close in ('F9', 'x'):
        box().fill('not sent')
        page.keyboard.press('F9') if close == 'F9' else command('x')
        expect(control('Confirmation')).to_contain_text('was not sent')
        control('Confirmation').get_by_role('button', name='All right', exact=True).click()
        expect(box()).to_have_value('not sent')
        box().fill('')
    # What stands in the way of ending the session is named, and can be gone to.
    frame().locator('#agents button').first.click()
    box().fill('left behind')
    frame().locator('#agents button').last.click()
    command('E')
    expect(control('Confirmation')).to_contain_text('house · PleaseRun the roof / agent: message (11 characters)')
    control('Confirmation').get_by_role('button', name='Show it', exact=True).click()
    expect(box()).to_have_value('left behind')
    box().fill('')
    frame().locator('#agents button').last.click()
    for left in (2, 1):
        command('x') if left == 2 else page.keyboard.press('F9')
        wait(lambda: len(roster()[0]['agents']) == left)
        expect(tabs()).to_have_count(left, timeout=15000)
    command('x')
    expect(control('Confirmation')).to_contain_text('the last agent')
    control('Confirmation').get_by_role('button', name='All right', exact=True).click()
    assert len(roster()) == 1 and len(roster()[0]['agents']) == 1
    print('PASS x and F9 close the agent in sight and never the session, not with a draft and not the last')

    command('n')
    control('Folder').press('Escape')
    uncovered('the form was closed')
    begins(str(a.work/'house'), OTHER)
    # Somebody who writes meanwhile stays where they write.
    box().click()
    box().fill('half a tho')
    control('Confirmation').get_by_role('button', name='Show it', exact=True).wait_for(timeout=90000)
    assert box().input_value() == 'half a tho'
    expect(control('New session')).to_be_hidden()
    control('Confirmation').get_by_role('button', name='Show it', exact=True).click()
    expect(shown()).to_contain_text('house · new', timeout=15000)
    says('mend the fence')
    wait(lambda: asked('mend the fence') is not None)
    assert models[asked('mend the fence')] == OTHER.split('/')[1], models
    expect(shown()).to_contain_text('house · mend the fence', timeout=15000)
    uncovered('the form is closed')
    print('PASS the chosen model is used, and nobody is taken away from what they write')

    second = next(row for row in roster() if row['id'] != first['id'])
    names = ['house · PleaseRun the roof', 'house · mend the fence']
    status = sp.check_output([a.env['CROSS_RIG'], 'node', 'status'], env=a.env, text=True)
    assert all(name in status for name in names), status
    assert first['id'] not in status and second['id'] not in status, status
    view = Terminal(a, a.work, 'node', 'attach')
    view.until(b'Session number: ')
    assert all(name.encode() in view.data for name in names), view.data
    assert first['id'].encode() not in view.data, view.data
    view.send(b'\x03')
    view.close()
    view = Terminal(a, a.work, 'node', 'attach', names[1])
    view.until(b'fence')
    assert view.close()
    (a.home/'sessions'/second['id']/'name').write_text('fence')
    expect(frame().locator('#agents')).to_contain_text('fence', timeout=15000)
    view = Terminal(a, a.work, 'node', 'attach', 'fence')
    view.until(b'fence')
    assert view.close()
    print('PASS the same names in status and attach, and by name')

    begins('house')
    expect(control('New session')).to_be_hidden(timeout=90000)
    expect(shown()).to_contain_text('house · new', timeout=15000)
    begins('house')
    expect(control('New session')).to_be_hidden(timeout=90000)
    same = [row for row in roster() if not row['first']]
    assert len(same) == 2
    for row in same:
        expect(frame().locator('#agents')).to_contain_text(f"house · new ({row['id']})", timeout=15000)
    print('PASS the number tells two of one name apart')

    for left in (3, 2):
        expect(shown()).to_contain_text('house · new', timeout=15000)
        ends(left)
        if left == 3:
            frame().locator('#agents button').filter(has_text='house · new').first.click()
    expect(shown()).to_contain_text('PleaseRun the roof', timeout=15000)
    print('PASS a session ends once that is confirmed, and another is in sight')

    frame().locator('#agents button').filter(has_text='fence').click()
    (a.work/'house/release').unlink()
    (a.work/'house/began').unlink()
    says('PleaseRun again')
    wait(lambda: (a.work/'house/began').exists())
    command('E')
    expect(control('Confirmation')).to_contain_text('one still works')
    control('Confirmation').get_by_role('button', name='End the session', exact=True).click()
    wait(lambda: len(roster()) == 1)
    expect(shown()).to_contain_text('PleaseRun the roof', timeout=15000)
    print('PASS a working session ends once that is confirmed')

    assert call({'Start': dict(id='bad', folder='house', resume='nobody')}) == 'Starting'
    why = wait(lambda: call({'Started': {'id': 'bad'}}) != 'Starting' and call({'Started': {'id': 'bad'}}), 120)
    assert why.get('Failed'), why
    settings = a.home/'settings.toml'
    before = settings.read_text()
    settings.write_text('not = [toml')
    command('n')
    control('Folder').fill('house')
    control('New session').get_by_role('button', name='Start', exact=True).click()
    box().click()
    expect(control('New session').locator('output')).to_contain_text('Not started.', timeout=15000)
    expect(box()).to_be_focused()
    assert control('New session').is_visible()
    settings.write_text(before)
    print('PASS a start that fails says why:', why, control('New session').locator('output').inner_text())

    picks(first)


def pick():
    return a.ask({'pick': True})


def ends(left):
    command('E')
    expect(control('Confirmation')).to_contain_text('End the session')
    assert len(roster()) == left + 1
    control('Confirmation').get_by_role('button', name='End the session', exact=True).click()
    wait(lambda: len(roster()) == left)


def picks(first):
    """The first agent is picked by itself, and only such a pick goes on once its session has ended."""
    gone = 'cannot be reached now'
    assert pick()['target']['session'] == first['id'] and pick()['revision'] == 1, pick()
    # It is open still, with what it knew while the settings were broken.
    control('Folder').press('Escape')
    expect(control('New session')).to_be_hidden()
    # The form of the next one hears last that it is there, so that the end of this one is told with it.
    def late(route):
        answer = route.fetch()
        if '"made"' in answer.text():
            time.sleep(3)
        route.fulfill(response=answer)
    # What was written to it long ago and never sent is in its way.
    expect(box()).to_have_value('half a tho')
    command('E')
    expect(control('Confirmation')).to_contain_text('house · PleaseRun the roof: message (10 characters)')
    control('Confirmation').get_by_text('Keep it', exact=True).click()
    assert len(roster()) == 1
    box().fill('')
    ends(0)
    page.route('**/call', late)
    begins('house')
    expect(control('New session')).to_be_hidden(timeout=90000)
    page.unroute_all(behavior='wait')
    second, = roster()
    expect(frame().locator('#agents button').filter(has_text='house · new')).to_have_attribute('aria-current', 'true', timeout=15000)
    expect(control('Confirmation')).not_to_contain_text('Show it')
    wait(lambda: pick()['target']['session'] == second['id'], 10)
    expect(frame().locator('#agents button').first).to_have_attribute('title', re.compile(r'\(fox\)'), timeout=15000)
    expect(frame().locator('#nodes')).not_to_contain_text(gone)
    print('PASS a pick that nobody made goes on to the next agent')
    begins('house')
    expect(control('New session')).to_be_hidden(timeout=90000)
    # An agent that is gone stays as long as it has a draft.
    expect(tabs().filter(has_text='house · new')).to_have_count(2, timeout=15000)
    third = next(row for row in roster() if row['id'] != second['id'])
    expect(shown()).to_contain_text(third['id'], timeout=15000)
    frame().locator('#talk').click()
    wait(lambda: pick()['target']['session'] == third['id'], 10)
    ends(1)
    expect(frame().locator('#agents [data-state=Unknown][title*="(fox)"]')).to_have_attribute('title', re.compile('no longer there'), timeout=15000)
    page.wait_for_timeout(5000)
    assert pick()['target']['session'] == third['id'], pick()
    print('PASS a pick that the person made stays')
    frame().locator('#agents button[data-state=Idle]').click()
    ends(0)


serve()
a = Machine('alpha')
(a.work/'house').mkdir()
# One that is over and had another model.
old = a.home/'sessions/1700000000-1'
(old/'files').mkdir(parents=True)
(old/'saved').touch()
(old/'files/meta.json').write_text(json.dumps({'title': 'old', 'model': OTHER, 'updated': 1}))
a.start()
try:
    with sync_playwright() as pw:
        browser = getattr(pw, os.environ.get('BROWSER', 'firefox')).launch()
        page = browser.new_page(viewport={'width': 1280, 'height': 800})
        page.on('pageerror', lambda why: print('browser error', why))
        try:
            person()
            # It opens the page anew, which takes the place of this one.
            small('touch', on_touch, browser)
        except BaseException:
            page.screenshot(path='page.png')
            print('commands:', control('Commands').is_visible(), '| bar:', control('Confirmation').inner_text())
            print('agents:', tabs().all_inner_texts(), roster())
            raise
        browser.close()
finally:
    a.proc.terminate()
    a.proc.wait(5)
print('ALL THROUGH', f'but {len(MISSED)} small: {MISSED}' if MISSED else 'and nothing missed')
raise SystemExit(2 if MISSED else 0)
