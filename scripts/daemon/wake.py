"""Two loopback NAT mappings that change while both daemons remain alive."""
from pathlib import Path
import selectors
import socket
import subprocess
import threading
import time
from lab import wait


class Mappings:
    def __init__(self, machines, ports):
        self.counts = [0, 0]
        self.done = threading.Event()
        self.selector = selectors.DefaultSelector()
        self.sockets = []
        self.private = [('127.0.0.1', int(m.env['CROSS_PORT'])) for m in machines]
        for i, port in enumerate(ports):
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.bind(('127.0.0.1', port))
            self.selector.register(sock, selectors.EVENT_READ, i)
            self.sockets.append(sock)
        self.thread = threading.Thread(target=self.forward, daemon=True)
        self.thread.start()
        for m, port in zip(machines, ports):
            path = Path(m.env['CROSS_LOOKUP']) / m.name
            old = ':' + m.env['CROSS_PORT']
            text = (m.home / m.name).read_text()
            assert old in text, text
            path.write_text(text.replace(old, ':' + str(port)))

    def forward(self):
        while not self.done.is_set():
            for key, _ in self.selector.select(.05):
                dst = key.data
                src = 1 - dst
                payload, sender = key.fileobj.recvfrom(65536)
                if sender == self.private[src]:
                    self.sockets[src].sendto(payload, self.private[dst])
                    self.counts[dst] += 1

    def close(self):
        self.done.set()
        self.thread.join()
        self.selector.close()
        for sock in self.sockets:
            sock.close()
        print('forwarded UDP datagrams per destination', self.counts)
        assert all(self.counts)


def wake(a, b, read):
    # Iroh can exchange private candidates over the connection. On this single
    # runner those would be routable, unlike the two sides of a NAT.
    ports = ':'.join(m.env['CROSS_PORT'] for m in (a, b))
    assert ports == '42104:42105'
    rule = ['OUTPUT', '-o', 'lo', '-p', 'udp', '--sport', ports, '--dport', ports, '-j', 'DROP']
    subprocess.run(['sudo', 'iptables', '-I', *rule], check=True)
    try:
        remap(a, b, read)
    finally:
        subprocess.run(['sudo', 'iptables', '-D', *rule], check=True)


def remap(a, b, read):
    machines = (a, b)
    # Each replacement starts with only its own private record. Publish both
    # external mappings only after both endpoints have bound their sockets.
    for m in machines:
        m.proc.kill()
    for m in machines:
        assert m.proc.wait(5) == -9
        (Path(m.env['CROSS_LOOKUP']) / m.name).unlink()
        m.env['CROSS_PRIVATE'] = str(m.home)
    a.start()
    b.start()
    def connected():
        # A read can succeed on an incoming link before the reverse dial completes.
        status = [m.ask({'status': True}) for m in machines]
        return status if all(': connected,' in row['status'] for row in status) else None
    old = Mappings(machines, (42106, 42107))
    try:
        wait(read, 60)
        before = wait(connected, 60)
    finally:
        old.close()
    assert not read(), 'traffic bypassed the dead mappings'
    start = time.monotonic()
    new = Mappings(machines, (42108, 42109))
    try:
        wait(read, 60)
        after = wait(connected, 60)
        assert before == after, (before, after)
    finally:
        new.close()
    print('PASS live UDP remap, unchanged daemons, seconds', time.monotonic()-start)
