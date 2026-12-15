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
    client = src / arm
    files = client / 'next' if generation == 'next' else client
    dependencies = json
    if arm == 'core' or generation == 'changed':
        dependencies += futures + serde
    elif arm == 'stable':
        dependencies += futures
        if generation == 'next':
            dependencies += serde
    if arm == 'stable':
        dependencies += f'rig-agent = {{ path = "{agent}", default-features = false }}\n'
    elif arm in ('lens', 'turn'):
        key = f'kernel-{arm}' + ('-next' if generation == 'next' else '')
        if generation != 'changed':
            crate(key, 'kernel', files / 'kernel.rs.in', futures + serde)
        dependencies += f'kernel = {{ path = "../{key}", package = "{key}" }}\n'
    dependencies += f'''[dev-dependencies]
rig-core = {{ path = "{core}", default-features = false, features = ["test-utils"] }}
futures = "=0.3.34"
http = "1"
tokio = {{ version = "1", features = ["rt", "time"] }}'''
    source = files / ('first.rs.in' if generation == 'first' else 'news.rs.in')
    package = crate(f'news-{arm}-{generation}', 'news', source, dependencies)
    probes = ['review', 'footprint']
    if generation != 'first':
        shutil.copyfile(files / 'queue.rs.in', package / 'src/queue.rs')
        probes.append('queue-oracle')
    (package / 'tests').mkdir()
    (package / 'tests/review.rs').write_text('\n'.join(
        (src / f'{probe}.rs.in').read_text() for probe in probes))


for arm in ['stable', 'core', 'turn', 'lens']:
    for generation in ['first', 'changed', 'next']:
        app(arm, generation)
(work / 'Cargo.toml').write_text('[workspace]\nresolver = "3"\nmembers = ["news-*", "kernel-*"]\n')
