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


def batch(text):
    prefix, _ = text.split('        loop {\n            let item')
    return prefix.replace('RecvTimeoutError', 'TryRecvError') + '''        let period = Duration::from_millis(5);
        let mut due = std::time::Instant::now() + period;
        loop {
            if !session.log.running() {
                let Ok(item) = self.0.recv() else { return Ok(()) };
                let read = matches!(item.request.op, rig_nodes_transport::Op::Read { .. });
                let _ = item.reply.send(session.request(item.peer, item.request));
                if !read {
                    session.tick()?;
                }
                due = std::time::Instant::now() + period;
                continue;
            }
            std::thread::sleep(due.saturating_duration_since(std::time::Instant::now()));
            for _ in 0..32 {
                match self.0.try_recv() {
                    Ok(item) => {
                        let _ = item.reply.send(session.request(item.peer, item.request));
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => return Ok(()),
                }
            }
            session.tick()?;
            while due <= std::time::Instant::now() {
                due += period;
            }
        }
    }
}
'''


def projection(text, reuse):
    mark = 'let keys: Vec<_> = session.grants.keys().cloned().collect();'
    text = replace(text, mark, 'super::tests::fanout::publish();\n        ' + mark)
    line = 'agents.insert((peer, target), View { plugins, events });'
    text = replace(text, line, 'super::tests::fanout::copied(&events, true);\n                ' + line)
    if not reuse:
        return text
    text = replace(text, 'events: Vec<Event>,', 'events: Arc<Vec<Event>>,')
    text = replace(text, 'events: view.events.clone(),', 'events: (*view.events).clone(),')
    text = replace(text, 'View { plugins, events }', 'View { plugins, events: Arc::new(events) }')
    text = replace(text, mark, '''let previous = output.borrow().clone();
        ''' + mark)
    line = 'let target = session.log.target(&agent);'
    return replace(text, line, line + '''
            let key = (peer.clone(), target.clone());
            if let Some(old) = previous.as_ref().and_then(|p| p.agents.get(&key)) {
                let after = Some(old.events.len() as u64);
                let read = Request { target: target.clone(), op: Op::Read { after } };
                let Reply::Delta { through, events } = session.request(peer.clone(), read) else {
                    continue;
                };
                if events.is_empty() && Some(through) == after {
                    let Some(&(entity, _)) = session.grants.get(&(peer.clone(), agent)) else { continue };
                    let world = session.world_mut();
                    let mut tools = world.query::<&rig_harness::prelude::ToolDef>();
                    let Some(access) = world.get::<rig_harness::prelude::ToolAccess>(entity) else { continue };
                    let mut plugins: Vec<_> = tools.iter(world).map(|t| t.0.name.as_str())
                        .filter(|name| access.allows(name)).map(str::to_owned).collect();
                    plugins.sort();
                    agents.insert(key, View { plugins, events: old.events.clone() });
                    continue;
                }
                super::tests::fanout::copied(&events, false);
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


def cell(binary, active, load):
    args = [binary, '--ignored', '--exact', 'tests::fanout::trial', '--nocapture']
    with tempfile.TemporaryFile() as log:
        with subprocess.Popen(args, env=dict(os.environ, ACTIVE=str(active), LOAD=load), stdout=log) as p:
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
    if os.getenv('GITHUB_ACTIONS') != 'true' or seed not in (2035516, 2035517):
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
    cells = [(active, load) for active in (1, 5) for load in ('none', 'steady', 'burst')]
    arms = dict(front=source['front'], batch=batch(source['front']),
                projected=projection(source['projected'], False), reuse=projection(source['projected'], True))
    Path('variants').mkdir()
    try:
        for arm, text in arms.items():
            OWNER.write_text(text)
            shutil.copy2(OWNER, f'variants/{arm}.rs')
            print(arm, output('git', 'hash-object', OWNER), file=sys.stderr)
            build(tmp / arm)
    finally:
        OWNER.write_text(source['front'])
    for arm in arms:
        args = [tmp / arm, '--exact', '--ignored', 'tests::fanout::parity', '--nocapture']
        result = subprocess.run(args, check=True, timeout=15, text=True, stdout=subprocess.PIPE)
        print(arm, result.stdout, file=sys.stderr)
        if '1 passed' not in result.stdout:
            raise ValueError('parity not exercised')
    rng = random.Random(seed)
    failures = 0
    for block in range(3):
        rng.shuffle(cells)
        for active, load in cells:
            for arm in rng.sample(list(arms), 4):
                print(f'block={block} active={active} load={load} arm={arm}', file=sys.stderr, flush=True)
                try:
                    data = cell(tmp / arm, active, load)
                    if (data['publications'] > 0) != (arm in ('projected', 'reuse')):
                        raise ValueError('wrong publication path')
                except (RuntimeError, ValueError) as error:
                    data = dict(error=str(error))
                    failures += 1
                print(json.dumps(dict(block=block, active=active, load=load, arm=arm, **data)), flush=True)
    if failures:
        raise RuntimeError(f'{failures} failed processes')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as directory:
        run(Path(sys.argv[1]), int(sys.argv[2]), Path(directory))
