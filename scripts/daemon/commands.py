"""Window calls against a local owner and one reached through the paired link."""
import json
import os
import subprocess as sp
from lab import LAB, Machine, pair, wait
from pathlib import Path
from model import offers, requests, serve


def window(machine, run, session, new):
    from playwright.sync_api import sync_playwright, expect
    log = LAB/'notified'
    log.write_text('')
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=['--no-sandbox'])
        page = browser.new_page()
        page.goto(Path(a.ask({'open': 'current'})).as_uri(), wait_until='commit')
        frame = page.frame_locator('iframe.shown')
        # An agent of the other machine that ended stays while it is in sight.
        tabs = frame.locator(f'#agents button[title^="{machine.name} /"]')
        expect(tabs).to_have_count(2, timeout=20000)
        tabs.filter(has_text='billing api').click()
        background = tabs.filter(has_text='Flour Mill')
        def ask():
            assert 'ok' in run('call', session, new, body=dict(op='run', line='/fruit'))
            expect(background).to_have_attribute('data-state', 'Waiting', timeout=10000)
            page.wait_for_timeout(1500)
        ask()
        assert log.read_text().count('asks') == 1, log.read_text()
        page.reload(wait_until='commit')
        expect(background).to_have_attribute('data-state', 'Waiting', timeout=10000)
        assert log.read_text().count('asks') == 1, log.read_text()
        def answer():
            q = run('call', session, new, body=dict(op='question'))['ok']['question']
            assert 'ok' in run('call', session, new, body=dict(op='answer', question=q['id'], choices=['a']))
            expect(background).not_to_have_attribute('data-state', 'Waiting', timeout=10000)
        answer()
        folder = machine.work/'demo'/'other folder'
        (folder/'release').unlink()
        run('send', session, 'PleaseRun a second time', new)
        expect(background).to_have_attribute('data-state', 'Working', timeout=15000)
        wait(lambda: len((folder/'began').read_text().splitlines()) == 2, 15)
        queued = run('call', session, body=dict(op='run', line='/update'))
        assert 'rig updates and restarts once' in str(queued), queued
        cancelled = run('call', session, body=dict(op='run', line='/update cancel'))
        assert 'Queued update cancelled.' in str(cancelled), cancelled
        print('PASS', machine.name, 'queued and cancelled /update during held work', flush=True)
        (folder/'release').touch()
        expect(background).to_have_attribute('data-state', 'Done', timeout=15000)
        page.wait_for_timeout(1500)
        assert log.read_text().count('finished') == 1, log.read_text()
        with (machine.home/'settings.toml').open('a') as config:
            config.write('\n[multiplexer]\nnotify = false\n')
        ask()
        assert log.read_text().count('asks') == 1, log.read_text()
        answer()
        for index in range(18):
            result = run('call', session, body=dict(op='create_agent', name=f'Bakery helper {index}', folder=''))
            assert result.get('ok'), result
        expect(tabs).to_have_count(20, timeout=15000)
        def choose(key, name):
            frame.locator('#line textarea:visible').press('Control+b')
            expect(frame.locator('#commands')).to_be_visible()
            page.keyboard.press(key)
            panel = frame.locator('.agent-switch')
            expect(panel).to_be_visible()
            panel.locator('input').fill(name)
            panel.locator('input').press('Enter')
            shown = frame.locator('#agents [aria-current=true]')
            expect(shown).to_contain_text(name)
            expect(shown).to_be_in_viewport(ratio=0.95)
        choose('A', 'Bakery helper 17')
        choose('T', 'billing api')
        line = frame.locator('#line textarea:visible')
        line.fill('draft for billing')
        line.press('Control+b')
        expect(frame.locator('#commands')).to_be_visible()
        page.keyboard.press('s')
        panel = frame.locator('.agent-switch')
        expect(panel).to_be_visible()
        panel.locator('input').fill(machine.name + ' Flour Mill')
        panel.locator('input').press('Enter')
        message = panel.locator('textarea')
        work = f'Deliver bread for {machine.name}'
        message.fill(work)
        message.press('Enter')
        wait(lambda: any(work in turn[-1] and 'PleaseRun in your folder' in turn[0] for turn in requests), 15)
        expect(frame.locator('#agents [aria-current=true]')).to_contain_text('billing api')
        expect(line).to_have_value('draft for billing')
        print('PASS', machine.name, 'sent to another agent without switching or replacing the draft', flush=True)
        print('PASS', machine.name, 'Ctrl+B A and T select visible agents among twenty', flush=True)
        line.fill('')
        def slash(name):
            line.press_sequentially('/'+name)
            expect(frame.locator('#paths > [aria-selected=true]')).to_contain_text('/'+name, timeout=10000)
            line.press('Enter')

        for words, refused in ((f'/home/{machine.name} is a folder', False), (f'/hepl {machine.name}', True)):
            line.press_sequentially(words)
            expect(frame.locator('#paths')).to_have_count(0)
            expect(line).to_have_value(words)
            line.press('Enter')
            if refused:
                expect(frame.locator('#notices')).to_contain_text('Unknown command /hepl.')
                expect(line).to_have_value(words)
                assert not any(words in turn[-1] for turn in requests), requests
                line.press('Enter')
            expect(line).to_have_value('')
            wait(lambda: any(words in turn[-1] for turn in requests), 15)
        print('PASS', machine.name, 'what begins with / and is no command reaches the agent as written', flush=True)
        slash('help')
        panel = frame.locator('.session-command')
        expect(panel.locator('.reply')).to_contain_text('/fruit')
        panel.get_by_text('Close', exact=True).click()
        slash('fruit')
        question = frame.locator('.session-question')
        expect(question).to_contain_text('Which fruit?')
        question.get_by_text('Pear', exact=True).click()
        reply = question.get_by_placeholder('Your answer')
        reply.fill('with sugar')
        background.click()
        expect(question).not_to_be_visible()
        tabs.filter(has_text='billing api').click()
        expect(reply).to_have_value('with sugar')
        page.reload(wait_until='commit')
        expect(reply).to_have_value('with sugar', timeout=15000)
        expect(question.locator('input[value=p]')).to_be_checked()
        slash('quit')
        expect(frame.locator('#confirmation')).to_contain_text('answer (10 characters, 1 choice)')
        frame.locator('#confirmation').get_by_text('Keep it', exact=True).click()
        question.get_by_text('Answer', exact=True).click()
        expect(question).not_to_be_visible()
        slash('picked')
        expect(panel.locator('.reply')).to_contain_text('p: with sugar')
        panel.get_by_text('Close', exact=True).click()
        def key(k):
            line.press('Control+b')
            expect(frame.locator('#commands')).to_be_visible()
            page.keyboard.press(k)
        def models():
            slash('model')
            menu = frame.locator('.session-picker')
            expect(menu).to_be_visible()
            return menu
        models().locator('input').press('Escape')
        expect(frame.locator('.session-picker')).not_to_be_visible()
        menu = models()
        menu.get_by_role('option').filter(has_text='ollama/qwen3 ').first.click()
        expect(menu).not_to_be_visible()
        wait(lambda: run('call', session, body=dict(op='model_options'))['ok']['model'] == 'ollama/qwen3', 10)
        print('PASS', machine.name, 'cancel then choose a model from a live slash picker', flush=True)
        line.fill('keep this text')
        key('w')
        menu = frame.locator('.session-picker')
        expect(menu).to_be_visible()
        menu.get_by_role('option').filter(has_text='bakery').first.click()
        terminal = frame.locator('.held-terminal')
        expect(terminal).to_be_visible()
        terminal.press('h')
        terminal.press('i')
        terminal.press('Enter')
        expect(terminal).to_contain_text('hi')
        attachment = run('call', session, body=dict(op='terminal'))['ok']['terminal']
        assert attachment['name'] == 'bakery'
        assert 'error' in run('call', session, body=dict(op='terminal_key', id='expired', key='z'))
        terminal.press('Control+b')
        expect(frame.locator('#commands')).to_be_visible()
        page.keyboard.press('W')
        expect(terminal).not_to_be_visible()
        assert 'error' in run('call', session, body=dict(op='terminal_paste', id=attachment['id'], text='late'))
        expect(line).to_have_value('keep this text')
        line.fill('')
        print('PASS', machine.name, 'held terminal input and return to draft', flush=True)
        line.press_sequentially('/agents --all')
        line.press('Enter')
        menu = frame.locator('.session-picker')
        expect(menu).to_be_visible()
        menu.get_by_role('option').filter(has_text='Flour Mill').first.click()
        expect(frame.locator('#agents [aria-current=true]')).to_contain_text('Flour Mill')
        choose('T', 'billing api')
        print('PASS', machine.name, 'an /agents --all selection changes the displayed agent', flush=True)
        key('r')
        name = frame.get_by_label('Rename agent', exact=True)
        name.fill('Flour Office')
        name.press('Enter')
        expect(frame.locator('.agent-profile')).not_to_be_visible()
        expect(tabs.filter(has_text='Flour Office')).to_have_count(1)
        key('m')
        model = frame.locator('.agent-profile').get_by_label('Model', exact=True)
        model.fill('ollama/qwen3')
        model.press('Enter')
        expect(frame.locator('.agent-profile')).not_to_be_visible()
        key('t')
        frame.get_by_label('New agent name').fill('Window baker')
        folder = frame.get_by_label('Working directory')
        folder.fill('other folder')
        folder.press('Enter')
        expect(frame.locator('#agents [aria-current=true]')).to_contain_text('Window baker', timeout=15000)
        print('PASS', machine.name, 'Chromium /help, question, answer, rename, model, named agent', flush=True)
        previous = run('list')[0]
        key('R')
        wait(lambda: any(s['id'] == session and s['pid'] != previous['pid'] for s in run('list')), 90)
        print('PASS', machine.name, 'Ctrl+B R reloads in the same session', flush=True)
        browser.close()
        print('PASS', machine.name, 'one notification for an unseen question and a completed turn, none when disabled', flush=True)



def types(machine, run, session, agent):
    """The line to write in, in the window itself: files, words that wait, and the caret."""
    from playwright.sync_api import sync_playwright, expect
    demo = machine.work/'demo'
    # What came before this can have renamed it.
    name = next(it['title'] for it in run('list')[0]['agents'] if it['agent'] == agent)
    with sync_playwright() as pw:
        for browser in (pw.chromium.launch(args=['--no-sandbox']), pw.firefox.launch()):
            (demo/'release').unlink(missing_ok=True)
            (demo/'effects').unlink(missing_ok=True)
            page = browser.new_page()
            page.on('console', lambda told: print('page:', told.text[:300], flush=True))
            page.goto(Path(a.ask({'open': 'current'})).as_uri(), wait_until='commit')
            frame = page.frame_locator('iframe.shown')
            # One of the other machine that ended can still be there, and has the same name.
            tab = frame.locator(f'#agents button[title^="{machine.name} /"]').filter(has_text=name)
            tab.click(timeout=20000)
            line = frame.locator('#line textarea:visible')
            files = frame.locator('#paths > div')
            line.press_sequentially('see @ink')
            expect(files).to_have_text(['src/ink.rs'], timeout=10000)
            page.keyboard.press('Enter')
            expect(line).to_have_value('see @src/ink.rs ')
            page.keyboard.press('Control+c')
            expect(line).to_have_value('')
            run('send', session, 'PleaseRun and wait', agent)
            expect(tab).to_have_attribute('data-state', 'Working', timeout=15000)
            waiting = frame.locator('.user .by', has_text='waiting')
            for text in ('the first', 'the second'):
                line.press_sequentially(text)
                page.keyboard.press('Tab')
                expect(line).to_have_value('')
            expect(waiting).to_have_count(2, timeout=10000)
            page.keyboard.press('ArrowUp')
            expect(line).to_have_value('the second', timeout=5000)
            expect(waiting).to_have_count(1, timeout=10000)
            page.keyboard.press('Escape')
            expect(line).to_have_value('the first\n\nthe second', timeout=5000)
            expect(waiting).to_have_count(0, timeout=10000)
            expect(tab).not_to_have_attribute('data-state', 'Working', timeout=15000)
            # No model got them, nor does one with the next message.
            expect(frame.locator('#log .user', has_text='the first')).to_have_count(0)
            expect(frame.locator('#log .user', has_text='the second')).to_have_count(0)
            page.keyboard.press('Control+c')
            dropped = f'never mind {browser.browser_type.name}'
            line.press_sequentially(dropped)
            page.keyboard.press('Control+c')
            page.keyboard.press('Control+p')
            expect(line).to_have_value(dropped)
            page.keyboard.press('Control+c')
            page.wait_for_timeout(700)
            page.reload(wait_until='commit')
            expect(line).to_have_value('', timeout=20000)
            # As in the terminal what was said in this conversation comes first, and then the project.
            found = []
            for _ in range(12):
                line.press('Control+p')
                page.wait_for_timeout(300)
                found.append(line.input_value())
            assert dropped in found, found
            line.fill('')
            # Somebody takes one back and is with the next agent before it has come.
            run('send', session, 'PleaseRun and wait', agent)
            expect(tab).to_have_attribute('data-state', 'Working', timeout=15000)
            line.press_sequentially('only for this one')
            page.keyboard.press('Tab')
            expect(waiting).to_have_count(1, timeout=10000)
            page.keyboard.press('ArrowUp')
            page.keyboard.press('F7')
            expect(tab).not_to_have_attribute('aria-current', 'true')
            wait(lambda: 'only for this one' in [it.get('draft') for it in json.loads((a.home/'node/tab').read_text())['desk']['all'].values()], 10)
            tab.click()
            expect(line).to_have_value('only for this one')
            page.keyboard.press('Control+c')
            page.keyboard.press('Escape')
            expect(tab).not_to_have_attribute('data-state', 'Working', timeout=15000)
            line.press_sequentially('a draft')
            page.keyboard.press('ArrowLeft')
            page.keyboard.press('ArrowLeft')
            page.wait_for_timeout(1000)
            page.reload(wait_until='commit')
            expect(line).to_have_value('a draft', timeout=20000)
            line.focus()
            page.keyboard.type('X')
            expect(line).to_have_value('a draXft')
            page.keyboard.press('Control+c')
            page.wait_for_timeout(700)
            browser.close()
    print('PASS', machine.name, 'files, words that wait, and the caret, in the window', flush=True)


def ending(machine, run):
    """Clear each kind of draft, end normally, then explicitly keep words from two agents."""
    from playwright.sync_api import sync_playwright, expect

    def start():
        token = run('start', 'demo')['start']
        return wait(lambda: next((s['id'] for s in run('list') if s['start'] == token), None), 90)

    with sync_playwright() as pw:
        for engine in (pw.chromium, pw.firefox):
            browser = engine.launch()
            page = browser.new_page()
            frame = page.frame_locator('iframe.shown')
            tabs = frame.locator(f'#agents button[title^="{machine.name} /"]:not([data-state=Unknown])')
            line = frame.locator('#line textarea:visible')
            reply = frame.get_by_placeholder('Your answer')
            bar = frame.locator('#confirmation')
            key = page.keyboard.press

            def command(letter):
                line.press('Control+b')
                key(letter)

            def attach():
                with page.expect_file_chooser() as picker:
                    frame.get_by_label('Attach files').click()
                picker.value.set_files([dict(name='note.txt', mimeType='text/plain', buffer=b'tea')])
                expect(frame.locator('#attached button')).to_have_count(1)

            def fruit():
                line.fill('/fruit')
                line.press('Enter')
                expect(reply).to_be_visible(timeout=10000)

            message = f'before ending {engine.name}'
            answer = f'fruit for {engine.name}'
            for anyway in (False, True):
                start()
                page.goto(Path(a.ask({'open': 'current'})).as_uri(), wait_until='commit')
                # The session before it may be in the row for a moment yet.
                expect(tabs).to_have_count(1, timeout=15000)
                tabs.first.click(timeout=15000)
                command('t')
                page.keyboard.type('Copper')
                key('Enter')
                expect(tabs.filter(has_text='Copper')).to_have_attribute('aria-current', 'true', timeout=15000)
                line.fill(message)
                key('F9')
                expect(bar).to_contain_text('was not sent')
                bar.get_by_text('All right').click()
                if not anyway:
                    line.fill('')
                    key('F9')
                    expect(tabs).to_have_count(1, timeout=15000)
                tabs.first.click()
                fruit()
                reply.fill(answer)
                attach()
                command('E')
                expect(bar).to_contain_text(f'answer ({len(answer)} characters')
                expect(bar).to_contain_text('1 file')
                if anyway:
                    expect(bar).to_contain_text(f'Copper: message ({len(message)} characters)')
                    bar.get_by_text('End it anyway', exact=True).click()
                else:
                    # The old confirmation cannot authorize a different set of drafts.
                    reply.fill('')
                    bar.get_by_text('End it anyway', exact=True).click()
                    expect(bar).to_contain_text('1 file')
                    expect(bar).not_to_contain_text('answer (')
                    bar.get_by_text('Keep it', exact=True).click()
                    frame.locator('#attached button').click()
                    command('E')
                    bar.get_by_text('End the session', exact=True).click()
                wait(lambda: not run('list'), 15)
            session = start()
            history = run('call', session, body=dict(op='writing'))['ok']['before']
            assert message in history and answer in history, history
            run('stop', session, '--yes')
            wait(lambda: not run('list'))
            print('PASS', machine.name, engine.name, 'end after clearing, end anyway, both drafts in project history', flush=True)
            browser.close()


def scenario():
    sp.run(['cargo', 'build', '--locked', '-p', 'rig-workspaces', '--no-default-features', '--bin', 'rig-hold'], check=True)
    fixture = LAB/'questions'
    fixture.mkdir()
    harness = Path.cwd()/'crates/rig-harness'
    (fixture/'Cargo.toml').write_text(f'''[package]
name = "questions"
version = "0.1.0"
edition = "2024"
[lib]
path = "questions.rs"
[dependencies]
bevy_ecs = "=0.20.1"
rig-harness = {{ path = "{harness}" }}
''')
    (fixture/'questions.rs').write_bytes(Path(__file__).with_name('questions.rs').read_bytes())
    for owner in (a, b):
        settings = owner.home/'settings.toml'
        settings.write_text(settings.read_text().replace('enable = [', 'enable = ["rig_basics::agent_picker::AgentPickerPlugin", "rig_basics::orchestrator::OrchestratorPlugin", '))
        with (owner.home/'settings.toml').open('a') as settings:
            settings.write(f'\n[[plugins.extra]]\ncrate = "questions"\npath = "{fixture}"\nplugin = "questions::Questions"\n')
            settings.write(f'\n[[plugins.extra]]\ncrate = "rig-workspaces"\npath = "{Path.cwd()}/plugins/rig-workspaces"\nplugin = "rig_workspaces::WorkspacesPlugin"\n')
        sp.run([Path.cwd()/'target/debug/rig-hold', 'start', 'bakery', '--', '/bin/cat'], cwd=owner.work, env=owner.env, check=True)
        sp.run([owner.env['CROSS_RIG'], 'build'], cwd=owner.work, env=owner.env, check=True)
    pair(a, b)
    peer = a.ask({'status': True})['peers'][0][0]
    request = dict(node=peer, session='', agent='', op='Sessions')
    wait(lambda: a.ask({'call': request}) == {'Sessions': []})
    failed = []
    for machine in ((b,) if "ONLY" in os.environ else (a, b)):
        (machine.work/'demo').mkdir()
        args = [] if machine is a else ['--node', 'bravo']

        def run(*words, body=None):
            command = [a.env['CROSS_RIG'], 'node', 'json', *args, *words]
            return json.loads(sp.check_output(command, env=a.env, text=True,
                                              input=json.dumps(body), timeout=20))

        token = run('start', 'demo')['start']
        row = wait(lambda: next((s for s in run('list') if s['start'] == token), None), 90)

        def call(op, **fields):
            return run('call', row['id'], body=dict(op=op, **fields))

        try:
            controls = call('run', line='/controls screen on')
            assert 'unavailable' in str(controls), controls
            assert 'unavailable' in str(call('run', line='/controls'))
            probe = f'Inspect screen grants on {machine.name}'
            run('send', row['id'], probe)
            tools = wait(lambda: next((v for k, v in offers.items() if probe in k), None), 15)
            assert not tools.intersection({'look', 'type_text', 'press_keys', 'switch_agent'}), tools
            assert 'this screen: off' in str(call('run', line='/controls screen off'))
            print('PASS', machine.name, 'screen grant reports unavailable in a held terminal', flush=True)
            listing = call('commands')
            assert any(c['name'] == '/help' and c['help'] for c in listing.get('ok', {}).get('commands', [])), listing
            answer = call('run', line='/help')
            assert any('/help' in note for note in answer['ok']['notices']), answer
            assert call('run', line='ordinary words')['error']['why'] == 'invalid'
            assert call('run', line='/missing-command')['error']['why'] == 'invalid'
            print('PASS', machine.name, 'session commands and notices', flush=True)
            (machine.work/'demo/two words.md').write_text('')
            (machine.work/'demo/src').mkdir()
            (machine.work/'demo/src/ink.rs').write_text('')
            found = wait(lambda: (said := call('complete', text='see @ink')['ok'])['items'] and said)
            assert [it['text'] for it in found['items']] == ['@src/ink.rs'] and found['start'] == 4, found
            quoted = call('complete', text='@two')['ok']['items']
            assert [it['text'] for it in quoted] == ['@"two words.md"'], quoted
            tree = call('tree')['ok']['agents']
            assert len(tree) == 1 and tree[0]['of'] is None and tree[0]['background'] is False, tree
            writing = call('writing')['ok']
            assert writing['before'] == [] and isinstance(writing['keys'], dict), writing
            print('PASS', machine.name, 'files, helpers and what the line goes by', flush=True)
            assert 'ok' in call('run', line='/model')
            picker = call('picker')['ok']['picker']
            assert picker['title'] == 'Model'
            assert all('command' not in item for item in picker['items'])
            which = dict(id=picker['id'], revision=picker['revision'])
            assert call('choose', **which, items=['bad'])['error']['why'] == 'invalid'
            assert call('cancel', id=picker['id'], revision='old')['error']['why'] == 'gone'
            assert call('cancel', **which) == {'ok': {}}
            assert 'ok' in call('run', line='/model')
            second = call('picker')['ok']['picker']
            assert call('cancel', **which)['error']['why'] == 'gone'
            item = next(i for i in second['items'] if i['label'].startswith('ollama/qwen3-coder '))
            assert call('choose', id=second['id'], revision=second['revision'], items=[item['id']]) == {'ok': {}}
            assert call('picker')['ok']['picker'] is None
            assert call('model_options')['ok']['model'] == 'ollama/qwen3-coder'
            print('PASS', machine.name, 'live model picker, cancel and stale selection', flush=True)
            assert 'ok' in call('run', line='/fruit')
            result = call('question')
            assert 'ok' in result, result
            question = result['ok']['question']
            assert question['title'] == 'Which fruit?' and question['text'] == 'For the pie'
            def answer(id, choice):
                return call('answer', question=id, choices=[choice], text='with cream')
            assert answer('expired', 'p')['error']['why'] == 'gone'
            assert answer(question['id'], 'unknown')['error']['why'] == 'invalid'
            assert 'ok' in answer(question['id'], 'p')
            assert answer(question['id'], 'a')['error']['why'] == 'gone'
            assert call('run', line='/picked')['ok']['notices'] == ['p: with cream']
            assert 'ok' in call('run', line='/held-fruit')
            approval = call('question')['ok']['question']
            assert not approval['allowed']
            fields = dict(question=approval['id'], choices=[approval['choices'][0]['id']])
            assert call('answer', **fields)['error']['why'] == 'refused'
            with (machine.home/'settings.toml').open('a') as settings:
                settings.write('\n[page]\ntool_approvals = true\n')
            assert call('question')['ok']['question']['allowed']
            assert 'ok' in call('answer', **fields)
            print('PASS', machine.name, 'only the live question, once; approval gated', flush=True)
            result = call('rename', name='billing api')
            assert 'ok' in result, result
            assert call('rename', name='888')['error']['why'] == 'invalid'
            assert run('list')[0]['agents'][0]['title'] == 'billing api'
            assert 'ok' in call('rename', name='kitchen', session=True)
            wait(lambda: run('list')[0]['name'] == 'kitchen', 5)
            assert 'ok' in call('model', model='ollama/qwen3-coder')
            assert call('model', effort='not-an-effort')['error']['why'] == 'invalid'
            changes = call('model_options')['ok']
            assert changes['model'] == 'ollama/qwen3-coder', changes
            if changes['efforts']:
                assert 'ok' in call('model', effort=changes['efforts'][0]['name'])
            print('PASS', machine.name, 'agent and session names, model and effort', flush=True)
            folder = machine.work/'demo'/'other folder'
            folder.mkdir()
            (folder/'release').touch()
            result = call('create_agent', name='Flour Mill', folder='other folder')
            assert 'ok' in result, result
            assert result['ok']['made']
            new = wait(lambda: next((r for r in run('list')[0]['agents'] if r['title'] == 'Flour Mill'), None), 10)
            assert new['agent'] != row['agents'][0]['agent']
            run('send', row['id'], 'PleaseRun in your folder', new['agent'])
            wait(lambda: (folder/'effects').exists(), 15)
            assert (folder/'began').read_text().splitlines() == [str(folder)]
            assert not (folder.parent/'began').exists()
            assert 'error' in call('create_agent', name='bad', folder='missing')
            assert len(run('list')[0]['agents']) == 2
            print('PASS', machine.name, 'named agent, own working directory', flush=True)
            window(machine, run, row['id'], new['agent'])
            types(machine, run, row['id'], row['agents'][0]['agent'])
        except (AssertionError, sp.CalledProcessError) as error:
            failed.append((machine.name, str(error)))
        finally:
            run('stop', row['id'], '--yes')
            wait(lambda: not run('list'))
        ending(machine, run)
    assert not failed, failed


serve()
a, b = Machine('alpha'), Machine('bravo')
notify = LAB/'notify-send'
notify.write_text(f'#!/bin/sh\necho "$*" >> "{LAB}/notified"\n')
notify.chmod(0o700)
a.env['PATH'] = f"{LAB}:{a.env['PATH']}"
a.start()
b.start()
try:
    scenario()
finally:
    for m in (a, b):
        m.proc.terminate()
        m.proc.wait(5)
