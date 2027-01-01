"""Launcher and terminal checks independent of the remote-window interpreter.

Uses the repository's version-switch fixture, not a simulated Rig or adapter.
A held model request here is not evidence of a held tool or a remote window.
"""

from contextlib import ExitStack, closing
import json
import os
import signal
import time
import socket
import subprocess as sp
import sys

from driver import Driver, LAB, ROOT, Terminal, connected, log, pair, until


def listening(port):
    with socket.socket() as sock:
        return sock.connect_ex(('127.0.0.1', port)) == 0


def start_model(stack, port):
    model = sp.Popen([sys.executable, '-I', ROOT / 'scripts/version-switch-model.py',
                      str(port), LAB / f'{port}.jsonl', LAB / f'{port}.release'])
    stack.callback(model.wait, timeout=10)
    stack.callback(model.terminate)
    until('local model', lambda: listening(port), 10)
    return {'OLLAMA_API_BASE_URL': f'http://127.0.0.1:{port}'}


def requests(port):
    file = LAB / f'{port}.jsonl'
    return [json.loads(line) for line in file.read_text().splitlines()] if file.exists() else []


def timeline(start, *machines):
    for machine in machines:
        path = LAB / (machine.name + '.trace')
        for line in path.read_text().splitlines():
            when, pid, event = line.split()
            if float(when) >= start:
                log(f'{machine.name} PID={pid} {event} +{float(when)-start:.3f}s')


def outage(driver, a, b, awake_tab, asleep=False):
    began = time.time()
    driver.cut(True)
    down = time.time()
    noticed = {}
    back = {}
    if asleep:
        os.kill(b.pid, signal.SIGSTOP)
    try:
        def lost():
            for machine, peer in [(a, b), (b, a)]:
                if asleep and machine == b:
                    continue
                if machine.name not in noticed and f'{peer.name}: disconnected,' in machine.status():
                    noticed[machine.name] = round(time.time() - down, 3)
            return len(noticed) == (1 if asleep else 2)
        until('outgoing connections lost', lost, 120)
        if asleep:
            until('Firefox reconnecting notice', lambda: 'reconnecting' in awake_tab.text(), 5)
            log('Firefox during sleep:', awake_tab.text())
            time.sleep(max(0, 12 - (time.time() - down)))
    finally:
        driver.cut(False)
        healed = time.time()
        if asleep:
            os.kill(b.pid, signal.SIGCONT)
        log('asleep', asleep, 'first disconnected from cut', noticed, 'relay blocked seconds', round(healed-down, 3))

    def restored():
        for machine, peer in [(a, b), (b, a)]:
            if machine.name not in back and f'{peer.name}: connected,' in machine.status():
                # A sleeping side may keep its connection. Require a real reply.
                events = (LAB / (machine.name + '.trace')).read_text().splitlines()
                if any(line.endswith('read-reply') and float(line.split()[0]) >= healed for line in events):
                    back[machine.name] = round(time.time() - healed, 3)
        return len(back) == 2
    try:
        until('both tabs read again', restored, 120)
        until('Firefox clears notice', lambda: 'reconnecting' not in awake_tab.text(), 5)
    finally:
        timeline(began, a, b)
        log('both directions usable from heal', back)
    log('within targets', max(noticed.values()) <= 5 and max(back.values()) <= 1)


def run(driver, a, b):
    left = a.start()
    right = b.start()
    assert a.pid != b.pid and a.session != b.session
    try:
        for screen, port, word in [(left, 11434, 'AlphaSeed'), (right, 11435, 'BravoSeed')]:
            screen.type(word)
            screen.expect('FAKE-MODEL turns: ' + word)
            assert [q['chat'] for q in requests(port) if 'chat' in q] == [[word]]
        log('PASS two real terminals, one request each, separate local endpoints')
        attempt = a.cli('-r', a.session, '-p', 'ForbiddenSeed', ok=False, timeout=30)
        assert attempt.returncode and 'open in another rig' in attempt.stdout, attempt.stdout
        assert len(requests(11434)) == 1
        log('PASS another launcher cannot claim the session')
        pair(a, b)
        log('PASS real invite/pair, matching names and words, connected both ways')
        from firefox import Tab
        with ExitStack() as tabs:
            watching = {}
            for machine, peer, seed in [(a, b, 'BravoSeed'), (b, a, 'AlphaSeed')]:
                tab = Tab(machine)
                tabs.callback(tab.detach)
                watching[machine] = tab
                tab.watch({'node': peer.name, 'name': 'main'})
                until('peer history in tab', lambda: seed in tab.text())
            outage(driver, a, b, watching[a])
            outage(driver, a, b, watching[a], asleep=True)
        began = time.time()
        left.type('/reload')
        a.ready(previous=a.pid)
        connected(a, b)
        for machine in (a, b):
            path = LAB / (machine.name + '.trace')
            until('new link after reload', lambda: any(
                line.endswith('peer-admitted') and float(line.split()[0]) >= began
                for line in path.read_text().splitlines()))
        timeline(began, a, b)
        log('reload to fresh links seconds', round(time.time() - began, 3))
        left.type('AfterReload')
        left.expect('FAKE-MODEL turns: AlphaSeed \\| AfterReload')
        assert requests(11434)[-1]['chat'] == ['AlphaSeed', 'AfterReload']
        log('PASS reload changed process, kept session, terminal and links')
        right.type('[hold] BravoBusy')
        until('held request', lambda: any(q.get('held') for q in requests(11435)))
        refused = b.cli('node', 'stop', ok=False, timeout=5)
        assert refused.returncode and '--yes' in refused.stdout, refused.stdout
        log('PASS scripted busy stop promptly refused')
        right.detach()
        (LAB / '11435.release').touch()
        until('detached work finished', lambda: driver.at_work() == 0)
        right = Terminal(b, 'node', 'attach')
        right.expect('FAKE-MODEL turns: BravoSeed \\| \\[hold\\] BravoBusy')
        assert len(requests(11435)) == 2
        log('PASS detach and reattach while model was busy')
        b.crash()
        right.finish(success=False)
        right = b.start()
        connected(a, b)
        right.expect('FAKE-MODEL turns: BravoSeed')
        assert len(requests(11435)) == 2
        log('PASS SIGKILL of real agent, -r claims same session, reconnects')
        driver.act({'do': 'unpair', 'node': b.name})
        assert 'bravo:' not in a.status() and 'alpha:' not in b.status()
        b.stop()
        right.finish(success=False)
        right = b.start()
        assert 'alpha:' not in b.status()
        pair(a, b)
        log('PASS real unpair persists through restart; same keys pair again')
        for machine in [a, b]:
            result = machine.cli('node', 'stop', timeout=35)
            assert 'It is stopped.' in result.stdout
        log('PASS noninteractive idle stop')
    except Exception:
        for screen in [left, right]:
            log(screen.machine.name, screen.machine.status())
            try:
                log(screen.text().strip()[-3000:])
            except sp.CalledProcessError:
                pass
        raise


if __name__ == '__main__':
    with ExitStack() as stack:
        models = [start_model(stack, port) for port in (11434, 11435)]
        driver = stack.enter_context(closing(Driver()))
        machines = [driver.machine(name, model) for name, model in zip(('alpha', 'bravo'), models)]
        for machine in machines:
            machine.env['E2E_TRACE'] = str(LAB / (machine.name + '.trace'))
        run(driver, *machines)
