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
for arm in ['stable', 'core', 'turn', 'lens']:
    participant = src / arm
    dependencies = json + futures + serde
    if arm == 'stable':
        dependencies += f'rig-agent = {{ path = "{agent}", default-features = false }}\n'
    elif arm in ('lens', 'turn'):
        crate(f'kernel-{arm}', 'kernel', participant / 'kernel.rs.in', futures + serde)
        dependencies += f'kernel = {{ path = "../kernel-{arm}", package = "kernel-{arm}" }}\n'
    dependencies += f'''[dev-dependencies]
rig-core = {{ path = "{core}", default-features = false, features = ["test-utils"] }}
futures = "=0.3.34"
http = "1"
tokio = {{ version = "1", features = ["rt", "time"] }}'''
    package = crate(f'news-{arm}', 'news', participant / 'news.rs.in', dependencies)
    shutil.copyfile(participant / 'queue.rs.in', package / 'src/queue.rs')
    (package / 'tests').mkdir()
    (package / 'tests/review.rs').write_text(
        (src / 'review.rs.in').read_text() + '\n' + (src / 'queue-oracle.rs.in').read_text())
(work / 'Cargo.toml').write_text('[workspace]\nresolver = "3"\nmembers = ["news-*", "kernel-*"]\n')
