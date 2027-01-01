"""Measure one real Rig's relay traffic, paired to one then five other Rigs."""

from contextlib import ExitStack, closing
import re
import subprocess as sp
import time
from urllib.parse import urlsplit

from driver import Driver, connected, log, pair
from lifecycle import start_model


def ports(pid, relay):
    sockets = sp.check_output(['sudo', '-n', 'ss', '-Hntp', 'state', 'established',
                               'dport', '=', f':{relay}'], text=True)
    # Both ends are IPv4 loopback. Depending on iproute2, a state column
    # may precede the queue lengths, so take the first endpoint, not a column.
    return {match[1] for line in sockets.splitlines() if f'pid={pid},' in line
            if (match := re.search(r'127\.0\.0\.1:(\d+)', line))}


def measure(hub, peers, relay):
    for peer in peers:
        connected(hub, peer)
    time.sleep(6)
    local = ports(hub.pid, relay)
    if not local:
        raise RuntimeError(f'no relay socket for PID {hub.pid}')
    # Count both directions on OUTPUT. These are loopback packets; counting
    # INPUT as well would double charge the same packet.
    tag = f'rig-idle-{hub.pid}'
    iptables = ['sudo', '-n', 'iptables']
    with ExitStack() as cleanup:
        for port in local:
            for src, dst in [(port, relay), (relay, port)]:
                rule = ['OUTPUT', '-o', 'lo', '-p', 'tcp', '--sport', src, '--dport', dst,
                        '-m', 'comment', '--comment', tag]
                sp.run([*iptables, '-I', *rule], check=True)
                cleanup.callback(sp.run, [*iptables, '-D', *rule], check=True)
        start = time.monotonic()
        time.sleep(60)
        output = sp.check_output([*iptables, '-nvxL', 'OUTPUT'], text=True)
        elapsed = time.monotonic() - start
        rows = [line.split() for line in output.splitlines() if tag in line]
        assert len(rows) == 2 * len(local)
        packets = sum(int(row[0]) for row in rows)
        size = sum(int(row[1]) for row in rows)
        assert size > 0 and ports(hub.pid, relay) == local
        log('hub relay IPv4 totals', 'peers', len(peers), 'elapsed', round(elapsed, 3),
            'packets', packets, 'bytes', size, 'bytes/hour', round(size * 3600 / elapsed))
    for peer in peers:
        connected(hub, peer)


with ExitStack() as stack:
    model = start_model(stack, 11434)
    driver = stack.enter_context(closing(Driver()))
    relay = str(urlsplit(driver.relay).port)
    hub = driver.machine('alpha', model)
    hub.start().detach()
    peers = []
    for name in ('bravo', 'charlie', 'delta', 'echo', 'foxtrot'):
        peer = driver.machine(name, model)
        peer.start().detach()
        pair(hub, peer)
        peers.append(peer)
        if len(peers) in (1, 5):
            measure(hub, peers, relay)
