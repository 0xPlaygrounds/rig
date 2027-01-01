"""The same Firefox tab throughout a held Rig's reload and hard restart."""

from contextlib import ExitStack, closing
from pathlib import Path
import shutil
import time

from driver import Driver, log, until
from firefox import Tab
from lifecycle import requests, start_model


def launcher_of(pid):
    # The holding launcher execs the new file in place. Its PID alone cannot
    # distinguish the old launcher from the one just installed.
    status = Path(f'/proc/{pid}/status').read_text().splitlines()
    parent = next(line.split()[1] for line in status if line.startswith('PPid:'))
    return Path(f'/proc/{parent}/exe')


def check(machine, screen, tab, port):
    tab.watch({'node': machine.name, 'name': 'main'})
    handle = tab.browser.current_window_handle
    tab.type('FirstSeed')
    answer = 'FAKE-MODEL turns: FirstSeed'
    until('first turn in the tab', lambda: answer in tab.text())
    screen.expect(answer)
    tab.type('HalfTyped', key=None)
    assert tab.draft() == 'HalfTyped'
    started = time.monotonic()
    screen.type('/reload')
    until('reload banner', lambda: 'Rig is restarting' in tab.banner(), 10)
    log('reload notice seconds', round(time.monotonic() - started, 3))
    assert tab.draft() == 'HalfTyped' and answer in tab.text()
    machine.ready(previous=machine.pid)
    ready = time.monotonic()
    until('reload returns', lambda: not tab.banner() and answer in tab.text(), 10)
    log('reload ready to tab seconds', round(time.monotonic() - ready, 3))
    assert tab.browser.current_window_handle == handle and tab.draft() == 'HalfTyped'
    started = time.monotonic()
    machine.crash()
    until('SIGKILL banner', lambda: 'Rig is restarting' in tab.banner(), 10)
    log('kill notice seconds', round(time.monotonic() - started, 3))
    assert tab.draft() == 'HalfTyped' and answer in tab.text()
    screen.finish(success=False)
    tab.type('Offline')
    until('offline message in tab', lambda: 'HalfTypedOffline' in tab.text())
    assert len(requests(port)) == 1
    started = time.monotonic()
    screen = machine.start()
    until('tab connected without a click', lambda: not tab.banner(), 10)
    log('start -r to tab seconds', round(time.monotonic() - started, 3))
    until('new answer in same tab', lambda: answer + ' | HalfTypedOffline' in tab.text())
    screen.expect(r'FAKE-MODEL turns: FirstSeed \| HalfTypedOffline')
    time.sleep(3)
    assert tab.browser.current_window_handle == handle
    assert tab.draft() == ''
    assert [q['chat'] for q in requests(port) if 'chat' in q] == [
        ['FirstSeed'], ['FirstSeed', 'HalfTypedOffline']]
    log('PASS Firefox kept history and draft; one offline submission, one model reply')

    # Reinstall this checkout only, not a registry version or a different branch.
    tab.type('AfterUpdate', key=None)
    before = machine.launcher.stat().st_ino
    launcher = launcher_of(machine.pid)
    assert launcher.samefile(machine.launcher)
    original = machine.pid
    started = time.monotonic()
    result = machine.cli('update', timeout=450, ok=False)
    if result.returncode:
        raise RuntimeError(result.stdout[-2000:])
    installed = machine.launcher.stat().st_ino
    assert before != installed
    log('update seconds', round(time.monotonic() - started, 3), 'installed inode', installed,
        'running inode', launcher.stat().st_ino, 'status before /reload', machine.status())
    assert tab.draft() == 'AfterUpdate'
    tab.browser.switch_to.default_content()
    # Record even a notice shorter than a WebDriver round trip. Observe only
    # the drawn status bar, never the page's internal connection state.
    tab.browser.execute_script("""
        const bar = document.getElementById('bar')
        window.notices = []
        new MutationObserver(() => {
            if (!bar.hidden) window.notices.push(bar.innerText)
        }).observe(bar, {childList: true, attributes: true})
    """)
    started = time.monotonic()
    screen.type('/reload')
    try:
        until('old agent exited', lambda: not Path(f'/proc/{original}').exists(), 300)
        log('update /reload to process exit seconds', round(time.monotonic() - started, 3))
        machine.ready(previous=original, screen=screen)
        active = launcher_of(machine.pid)
        log('updated launcher', active, 'inode', active.stat().st_ino, 'agent', original, '->', machine.pid)
        assert active.samefile(machine.launcher)
        until('new launcher returns', lambda: not tab.banner() and answer in tab.text(), 10)
    except Exception:
        log('update terminal:', screen.text().strip()[-2600:])
        log('update build:', (machine.home / 'build.log').read_text(errors='replace')[-1600:])
        log('update status:', machine.status())
        raise
    finally:
        tab.browser.switch_to.default_content()
        notices = tab.browser.execute_script('return window.notices')
        log('update notices:', notices)
    assert tab.browser.current_window_handle == handle and tab.draft() == 'AfterUpdate'
    tab.type('')
    until('updated agent replies', lambda: answer + ' | HalfTypedOffline | AfterUpdate' in tab.text())
    assert [q['chat'] for q in requests(port) if 'chat' in q][-1] == [
        'FirstSeed', 'HalfTypedOffline', 'AfterUpdate']
    assert notices and any('Rig is restarting' in notice for notice in notices)
    log('PASS offline rig update from same checkout and reload, Firefox kept draft and chat')


with ExitStack() as stack:
    model = start_model(stack, 11434)
    driver = stack.enter_context(closing(Driver()))
    machine = driver.machine('alpha', model)
    install = machine.home.parent / 'bin'
    install.mkdir()
    shutil.copy2(machine.launcher, install / 'rig')
    machine.launcher = install / 'rig'
    machine.env.update(CARGO_PROFILE_RELEASE_LTO='off', CARGO_PROFILE_RELEASE_OPT_LEVEL='0')
    screen = machine.start()
    tab = Tab(machine)
    stack.callback(tab.detach)
    try:
        check(machine, screen, tab, 11434)
    finally:
        log('Firefox text:', tab.text())
