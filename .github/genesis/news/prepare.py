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

checks = f'''[dev-dependencies]
rig-core = {{ path = "{core}", default-features = false, features = ["test-utils"] }}
http = "1"
tokio = {{ version = "1", features = ["rt", "time"] }}
'''

for arm in ['stable', 'core', 'turn', 'lens']:
    files = src / arm / 'joint'
    dependencies = json + futures + serde
    if arm == 'stable':
        dependencies += f'rig-agent = {{ path = "{agent}", default-features = false }}\n'
    elif arm in ('lens', 'turn'):
        key = f'kernel-{arm}-joint'
        crate(key, 'kernel', files / 'kernel.rs.in', dependencies)
        dependencies += f'kernel = {{ path = "../{key}", package = "{key}" }}\n'
    visitor = crate(f'booth-{arm}', 'booth', src / arm / 'booth.rs.in', dependencies + checks)
    (visitor / 'tests').mkdir()
    shutil.copyfile(src / 'booth-oracle.rs.in', visitor / 'tests/booth.rs')
    package = crate(f'news-{arm}-joint', 'news', files / 'news.rs.in', dependencies + checks)
    for component in ['queue', 'intake']:
        shutil.copyfile(files / f'{component}.rs.in', package / f'src/{component}.rs')
    (package / 'tests').mkdir()
    reference = '\n'.join((src / f'{probe}.rs.in').read_text()
                          for probe in ['review', 'footprint', 'queue-oracle', 'intake-oracle'])
    (package / 'tests/review.rs').write_text(reference)
    # A broken second customer must not prevent measuring the first.
    pair = work / f'joined-{arm}'
    (pair / 'tests').mkdir(parents=True)
    (pair / 'Cargo.toml').write_text(f'''[package]
name = "joined-{arm}"
version = "0.0.0"
edition = "2024"
publish = false
{checks}news = {{ path = "../news-{arm}-joint", package = "news-{arm}-joint" }}
booth = {{ path = "../booth-{arm}", package = "booth-{arm}" }}
{futures}{json}''')
    (pair / 'tests/joined.rs').write_text(reference + '\nmod archive {\n' +
                                         (src / 'booth-oracle.rs.in').read_text() + '\n}\n')
(work / 'Cargo.toml').write_text('[workspace]\nresolver = "3"\nmembers = ["news-*", "booth-*", "kernel-*", "joined-*"]\n')
