"""Crash before tools arrive, and revoke a machine whose chat is on screen."""

from contextlib import ExitStack, closing
import json
import sys
import time

from driver import Driver, connected, log, pair, until
from firefox import Tab, UNREACHABLE
from lifecycle import requests, start_model


def stall_tools(b):
    # Keep the server in initialization until its owner dies. EOF from the
    # owner also ends this child if the launcher did not stop its group first.
    wait = 'import pathlib, sys; sys.stdin.readline(); pathlib.Path("initializing").touch(); sys.stdin.read()'
    slow = dict(command=sys.executable, args=['-c', wait], cwd=str(b.cwd))
    config = b.home / 'mcp.json'
    config.write_text(json.dumps({'mcpServers': {'slowtools': slow}}))
    settings = b.home / 'settings.toml'
    settings.write_text(settings.read_text().replace(
        'enable = [', 'enable = ["rig_mcp_client::mcp::McpPlugin", ') +
        '\n[mcp]\nconnect_timeout_secs = 120\n')


def starting(a, b, tab, server):
    until('MCP initialize received', (b.cwd / 'initializing').exists)
    until('starting agent shown', lambda: 'slowtools' in tab.text())
    tab.type('BeforeTools')
    # A local pending echo is not evidence of acceptance by the server.
    until('message in the server chat', lambda: tab.in_chat('BeforeTools'))
    assert 'slowtools' in tab.text() and not requests(11437)
    log('accepted during MCP initialization:', tab.text())
    saved = b.home / 'sessions' / b.session / 'saved'
    assert saved.exists(), 'accepted message but session cannot be resumed by id'
    b.crash()
    server.finish(success=False)
    (b.home / 'mcp.json').write_text('{"mcpServers": {}}')
    began = time.monotonic()
    resumed = b.start()
    log('METRIC restart', round(time.monotonic() - began, 3))
    connected(a, b)
    until('restored waiting message', lambda: 'BeforeTools' in tab.text()
          and 'goes with your next message' in tab.text())
    time.sleep(2)
    assert not requests(11437)
    tab.type('ContinueNow')
    resumed.expect('FAKE-MODEL turns: .*ContinueNow')
    until('reply in Firefox', lambda: 'FAKE-MODEL turns:' in tab.text())
    time.sleep(2)
    chats = [q['chat'] for q in requests(11437) if 'chat' in q]
    assert len(chats) == 1 and ' '.join(chats[0]).count('BeforeTools') == 1, chats
    log('PASS accepted during MCP startup, kept through SIGKILL, delivered once on next turn', chats)


def unpair(a, b, tab, server):
    tab.type('OnlyOnBravo')
    server.expect('FAKE-MODEL turns: OnlyOnBravo')
    until('remote chat drawn', lambda: 'FAKE-MODEL turns: OnlyOnBravo' in tab.text())
    tab.type('PrivateDraft', key=None)
    handle = tab.browser.current_window_handle
    a.cli('node', 'unpair', b.name)
    until('revoked agent removed', lambda: 'bravo /' not in tab.text())
    until('revoked history cleared', lambda: 'OnlyOnBravo' not in tab.text())
    assert tab.browser.current_window_handle == handle
    until('orphaned chat identified', lambda: 'no longer there' in tab.text())
    assert tab.draft() == 'PrivateDraft'
    assert UNREACHABLE not in tab.text(), 'unpair warned about a companion never picked'
    tab.watch({'node': a.name, 'name': 'main'})
    assert 'OnlyOnBravo' not in tab.text() and tab.draft() == ''
    tab.type('OnlyOnAlpha')
    until('local agent usable', lambda: 'FAKE-MODEL turns: OnlyOnAlpha' in tab.text())
    assert UNREACHABLE not in tab.text()
    log('PASS no unreachable companion notice without a pick before or after unpair')
    # Keep a copyable draft so the old entry has to remain on screen even
    # after the same machines have made a new pairing.
    b.cli('node', 'unpair', a.name)
    pair(a, b)
    tab.watch({'node': b.name, 'name': 'main'})
    until('new pairing shows the remote conversation', lambda: 'OnlyOnBravo' in tab.text())
    assert tab.draft() == '' and 'no longer there' in tab.text()
    assert UNREACHABLE not in tab.text()
    log('PASS fresh pairing selected beside the retained draft:', tab.text())
    assert [q['chat'] for q in requests(11436) if 'chat' in q] == [['OnlyOnAlpha']]
    assert [q['chat'] for q in requests(11437) if 'chat' in q] == [['OnlyOnBravo']]
    log('PASS unpair cleared selected remote history without transferring its draft')


with ExitStack() as stack:
    models = [start_model(stack, port) for port in (11436, 11437)]
    driver = stack.enter_context(closing(Driver()))
    a, b = [driver.machine(name, model) for name, model in zip(('alpha', 'bravo'), models)]
    a.start().detach()
    if sys.argv[1] in ('starting', 'reload'):
        stall_tools(b)
        b.build_plugins()
    config = b.home / 'mcp.json'
    if sys.argv[1] == 'reload':
        stalled = config.read_text()
        config.write_text('{"mcpServers": {}}')
    server = b.start()
    pair(a, b)
    tab = Tab(a)
    stack.callback(tab.detach)
    tab.watch({'node': b.name, 'name': 'main'})
    assert UNREACHABLE not in tab.text(), 'warned before any companion selection'
    try:
        if sys.argv[1] == 'reload':
            config.write_text(stalled)
            server.type('/reload')
            b.ready(previous=b.pid, screen=server)
            connected(a, b)
            # The empty pre-reload agent can remain listed beside its replacement.
            tab.watch({'node': b.name, 'name': 'main'}, showing='slowtools')
        {'starting': starting, 'reload': starting, 'unpair': unpair}[sys.argv[1]](a, b, tab, server)
    finally:
        log('last Firefox:', tab.text())
