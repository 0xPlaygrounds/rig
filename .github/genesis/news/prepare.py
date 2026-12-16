"""Materialize the same native observer separately from each consumer."""
import shutil
import sys
from pathlib import Path

src = Path(__file__).resolve().parent
root = src.parents[2]
work = Path(sys.argv[1]).resolve()
work.mkdir()
shutil.copyfile(root / 'Cargo.lock', work / 'Cargo.lock')
shutil.copyfile(root / 'rust-toolchain.toml', work / 'rust-toolchain.toml')
core = root / 'crates/rig-core'
agent = root / 'crates/rig-agent'


def crate(directory, name, library, dependencies):
    path = work / directory
    (path / 'src').mkdir(parents=True)
    shutil.copyfile(library, path / 'src/lib.rs')
    (path / 'Cargo.toml').write_text(f'''[package]
name = "{directory}"
version = "0.0.0"
edition = "2024"
publish = false
[lib]
name = "{name}"
[dependencies]
rig-core = {{ path = "{core}", default-features = false }}
{dependencies}
''')
    return path


serde = 'serde = { version = "=1.0.229", features = ["derive", "rc"] }\n'
futures = 'futures = "=0.3.34"\n'
json = 'serde_json = { version = "=1.0.154", features = ["float_roundtrip"] }\n'


def app(arm, generation):
    files = src / arm / generation
    dependencies = json
    if arm in ('stable', 'core') or generation in ('intake', 'joint'):
        dependencies += futures + serde
    if arm == 'stable':
        dependencies += f'rig-agent = {{ path = "{agent}", default-features = false }}\n'
    elif arm in ('lens', 'turn'):
        version = 'next' if generation == 'intake' else generation
        key = f'kernel-{arm}-{version}'
        if generation == version:
            crate(key, 'kernel', files / 'kernel.rs.in', futures + serde + (json if version == 'joint' else ''))
        dependencies += f'kernel = {{ path = "../{key}", package = "{key}" }}\n'
    dependencies += f'''[dev-dependencies]
rig-core = {{ path = "{core}", default-features = false, features = ["test-utils"] }}
futures = "=0.3.34"
http = "1"
tokio = {{ version = "1", features = ["rt", "time"] }}'''
    package = crate(f'news-{arm}-{generation}', 'news', files / 'news.rs.in', dependencies)
    probes = ['review', 'footprint', 'queue-oracle', 'resources']
    shutil.copyfile(files / 'queue.rs.in', package / 'src/queue.rs')
    if generation in ('intake', 'joint'):
        shutil.copyfile(files / 'intake.rs.in', package / 'src/intake.rs')
        probes.append('intake-oracle')
    (package / 'tests').mkdir()
    (package / 'tests/review.rs').write_text('\n'.join(
        (src / f'{probe}.rs.in').read_text() for probe in probes))


for arm in ['stable', 'core', 'turn', 'lens']:
    app(arm, 'next')
    app(arm, 'intake')
    app(arm, 'joint')
app('stable', 'early')
(work / 'Cargo.toml').write_text('[workspace]\nresolver = "3"\nmembers = ["news-*", "kernel-*"]\n')
