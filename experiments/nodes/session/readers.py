"""Build matched test binaries and run the frozen blocks in disposable Linux CI."""

import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import tempfile


OWNER = Path('src/owner.rs')
PINS = {'front': '323136d2608d69cec6d604680abb539bbc467e0c',
        'projected': 'd40c03d13dbafa1856270280db6bdcd1567bf457'}


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'owner probe not unique: {old}')
    return text.replace(old, new)


def variant(text, arm, clock):
    if arm == 'projected':
        line = 'agents.insert((peer, target), View { plugins, events });'
        text = replace(text, line, 'super::tests::readers::published(&events);\n                ' + line)
    if clock == 'native':
        return text
    # Keep the next deadline across reads. Charge ticks to elapsed periods,
    # not reads; skip missed deadlines instead of adding catch-up ticks.
    text = replace(text, 'loop {\n            let item', '''let period = Duration::from_millis(5);
        let mut due = std::time::Instant::now() + period;
        loop {
            let item''')
    text = replace(text, 'recv_timeout(Duration::from_millis(5))',
                   'recv_timeout(due.saturating_duration_since(std::time::Instant::now()))')
    if arm == 'front':
        text = replace(text, 'if !mutation && !session.log.running()',
                       'if !mutation && (!session.log.running() || std::time::Instant::now() < due)')
    return replace(text, 'session.tick()?;', '''session.tick()?;
            while due <= std::time::Instant::now() {
                due += period;
            }''')


def build(path):
    cargo = ['cargo', 'test', '--locked', '--lib', '--no-run', '--message-format=json']
    proc = subprocess.run(cargo, text=True, stdout=subprocess.PIPE)
    binaries = []
    for line in proc.stdout.splitlines():
        item = json.loads(line)
        if item['reason'] == 'compiler-message':
            print(item['message']['rendered'], file=sys.stderr)
        if (item['reason'] == 'compiler-artifact' and item.get('executable')
                and item['profile']['test'] and item['target']['name'] == 'rig_nodes_session'):
            binaries.append(item['executable'])
    proc.check_returncode()
    binary, = binaries
    shutil.copy2(binary, path)


def cell(binary, readers):
    args = [binary, '--ignored', '--exact', 'tests::readers::reader_trial', '--nocapture']
    with tempfile.TemporaryFile() as log:
        with subprocess.Popen(args, env=dict(os.environ, READERS=str(readers)), stdout=log) as p:
            signal.signal(signal.SIGALRM, lambda *_: p.kill())
            signal.alarm(15)
            try:
                _, status, usage = os.wait4(p.pid, 0)
                p.returncode = os.waitstatus_to_exitcode(status)
            finally:
                signal.alarm(0)
        log.seek(0)
        text = log.read().decode()
    if p.returncode or 'READERS ' not in text:
        raise RuntimeError(f'cell failed ({p.returncode}): {text}')
    data = json.loads(text.split('READERS ', 1)[1].splitlines()[0])
    data['cpu_us'] = round((usage.ru_utime + usage.ru_stime) * 1e6)
    data['peak_kib'] = usage.ru_maxrss
    return data


def run(projected, seed, tmp):
    if os.getenv('GITHUB_ACTIONS') != 'true' or seed not in (35516, 35517):
        raise ValueError('dedicated CI checkout and frozen seed required')
    paths = {'front': OWNER, 'projected': projected}
    hashes = {arm: output('git', 'hash-object', path) for arm, path in paths.items()}
    if hashes != PINS:
        raise ValueError(f'review both owners before changing pins: {hashes}')
    source = {arm: path.read_text() for arm, path in paths.items()}
    print(json.dumps(dict(seed=seed, owners=hashes, sha=output('git', 'rev-parse', 'HEAD'),
                          rust=output('rustc', '-Vv'), run=os.getenv('GITHUB_RUN_ID'),
                          runner=os.getenv('RUNNER_NAME'),
                          lock=hashlib.sha256(Path('Cargo.lock').read_bytes()).hexdigest())), flush=True)
    cells = [(clock, n) for clock in ('native', 'neutral') for n in (0, 1, 8)]
    try:
        for clock in ('native', 'neutral'):
            for arm, text in source.items():
                OWNER.write_text(variant(text, arm, clock))
                print(clock, arm, output('git', 'hash-object', OWNER), file=sys.stderr)
                build(tmp / f'{clock}-{arm}')
    finally:
        OWNER.write_text(source['front'])
    rng = random.Random(seed)
    for block in range(3):
        rng.shuffle(cells)
        for clock, n in cells:
            for arm in rng.sample(list(source), 2):
                print(f'block={block} clock={clock} readers={n} arm={arm}', file=sys.stderr, flush=True)
                data = cell(tmp / f'{clock}-{arm}', n)
                if (data['publications'] > 0) != (arm == 'projected'):
                    raise ValueError('wrong publication path')
                print(json.dumps(dict(block=block, clock=clock, arm=arm, **data)), flush=True)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as directory:
        run(Path(sys.argv[1]), int(sys.argv[2]), Path(directory))
