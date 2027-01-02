"""Measure an idle owner's direct listing and the whole desk refresh under CPU load."""
from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import time
from lab import Machine, wait
from model import serve


def call(op, session='', agent=''):
    return m.ask({'call':dict(node='local', session=session, agent=agent, op=op)})


def measure(size, clients, count):
    def sample(i):
        direct = i % 2 == 0
        begin = time.monotonic()
        reply = call('List', row['id']) if direct else call('Sessions')
        elapsed = (time.monotonic()-begin)*1000
        listing = reply['Agents'] if direct else reply['Sessions'][0]
        assert len(listing['agents']) == size
        return direct, elapsed, bool(listing.get('why'))
    with ThreadPoolExecutor(clients) as pool:
        results = list(pool.map(sample, range(2*count)))
    for direct in (True, False):
        times = sorted(ms for d,ms,_ in results if d == direct)
        print('agents',size,'clients',clients,'direct' if direct else 'desk',count,
              'p50 p99 max ms',*[round(times[i],1) for i in (count//2,count*99//100-1,-1)],
              'over500',sum(ms>=500 for ms in times), 'warnings',sum(w for d,_,w in results if d==direct),
              'load',round(os.getloadavg()[0],1),flush=True)


serve()
m = Machine('alpha')
m.start()
load = []
try:
    assert call({'Start':dict(id='idle',folder=str(m.work),resume=None)}) == 'Starting'
    row = wait(lambda: next(iter(call('Sessions')['Sessions']),None),90)
    load = [subprocess.Popen(['python3','-c','while True: pass']) for _ in range(22)]
    measure(1,1,200)
    measure(1,4,400)
    for i in range(19):
        made = call({'NewAgent':dict(id=f'new-{i}')},row['id'],row['agents'][0]['agent'])
        assert 'Agent' in made, made
    measure(20,1,200)
    measure(20,4,400)
finally:
    for proc in load:
        proc.terminate()
    for proc in load:
        proc.wait()
    m.proc.terminate()
    m.proc.wait(5)
