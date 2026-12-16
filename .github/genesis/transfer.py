"""Compile each consumer as a separate library against one pinned product."""
import re
import shutil
import sys
from pathlib import Path

src = Path(__file__).resolve().parent
product, work = (Path(arg).resolve() for arg in sys.argv[1:])
work.mkdir()
for name in ('Cargo.lock', 'rust-toolchain.toml'):
    shutil.copyfile(product / name, work / name)
core = product / 'crates/rig-core'
agent = product / 'crates/rig-agent'
for family, arms in [('one', 'coral fern grove hazel'), ('two', 'acorn ember basil drake repair')]:
    for arm in arms.split():
        name = f'exercise-{arm}'
        folder = work / name
        (folder / 'src').mkdir(parents=True)
        (folder / 'tests').mkdir()
        source = src / family / f'{arm}.rs.in'
        agent_dep = ''
        if 'rig_agent' in source.read_text():
            agent_dep = f'rig-agent = {{ path = "{agent}", default-features = false }}\n'
        shutil.copyfile(source, folder / 'src/lib.rs')
        shutil.copyfile(src / family / 'oracle.rs.in', folder / 'tests/oracle.rs')
        if arm != 'repair':
            shutil.copyfile(src / family / 'change.rs.in', folder / 'tests/change.rs')
            (folder / 'tests/counter').mkdir()
            shutil.copyfile(src / 'counter.rs.in', folder / 'tests/counter/mod.rs')
            for suite in ['oracle', 'change']:
                body = (folder / f'tests/{suite}.rs').read_text()
                scripts = re.findall(r'^(?:async )?fn ((?:bell|oracle|change)_\w+)\(\)', body, re.M)
                scripts = [s for s in scripts if not s.endswith('_control')]
                table = ''.join(f'    ("{s}", {s}),\n' for s in scripts)
                instrument = (src / 'price.rs.in').read_text()
                (folder / f'tests/price_{suite}.rs').write_text(
                    body + '\n' + instrument + '\nconst TRANSFER_SCRIPTS: &[(&str, fn())] = &[\n' + table + '];\n')
        (folder / 'Cargo.toml').write_text(f'''[package]
name = "{name}"
version = "0.0.0"
edition = "2024"
publish = false
[lib]
name = "client"
[dependencies]
rig-core = {{ path = "{core}", default-features = false }}
{agent_dep}futures = "=0.3.34"
serde = {{ version = "=1.0.229", features = ["derive", "rc"] }}
serde_json = {{ version = "=1.0.154", features = ["float_roundtrip"] }}
[dev-dependencies]
rig-core = {{ path = "{core}", default-features = false, features = ["test-utils"] }}
http = "1"
tokio = {{ version = "1", features = ["rt", "macros", "time"] }}
''')
(work / 'Cargo.toml').write_text('[workspace]\nresolver = "3"\nmembers = ["exercise-*"]\n')
