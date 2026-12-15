"""Materialize the reviewed pilot crates outside the checkout. No Rust generation."""
import json
import shutil
import sys
from pathlib import Path

source = Path(__file__).resolve().parent
root = source.parents[1]
study = Path(sys.argv[1]).resolve()
study.mkdir()
shutil.copyfile(root / 'Cargo.lock', study / 'Cargo.lock')
packages = []
versions = {
    'futures': '"=0.3.34"',
    'serde': '{ version = "=1.0.229", features = ["derive", "rc"] }',
    'serde_json': '"=1.0.154"',
    'thiserror': '"=2.0.21"',
}


def install(folder, path, template):
    target = study / folder / path
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(template, target)


def package(folder, crate, deps, template, extra=''):
    packages.append(folder)
    install(folder, 'src/lib.rs', template)
    manifest = f'''[package]
name = "{folder}"
version = "0.0.0"
edition = "2024"
publish = false
[lib]
name = "{crate}"
[dependencies]
'''
    manifest += ''.join(f'{name} = {versions[name]}\n' for name in deps)
    (study / folder / 'Cargo.toml').write_text(manifest + extra)


fixture = source / 'fixture'
package('venue', 'venue', ['futures'], fixture / 'venue.rs.in')
for arm, deps in json.loads((source / 'arms.json').read_text()).items():
    code = source / 'arms' / arm
    extra = 'venue = { path = "../venue" }\n'
    if arm in ('oak', 'ash'):
        for name in deps['rig']:
            path = root / 'crates' / name
            features = ', features = ["test-utils"]' if arm == 'oak' else ''
            extra += f'{name} = {{ path = "{path}", default-features = false{features} }}\n'
    elif arm != 'bare':
        package('kernel-' + arm, 'kernel', deps['kernel'], code / 'lib.rs.in')
        extra += f'kernel = {{ package = "kernel-{arm}", path = "../kernel-{arm}" }}\n'
    folder = 'writer-' + arm
    package(folder, 'writer', deps['writer'], code / 'writer.rs.in', extra)
    if 'futures' not in deps['writer']:
        with (study / folder / 'Cargo.toml').open('a') as f:
            f.write('[dev-dependencies]\nfutures = "=0.3.34"\n')
    install(folder, 'tests/pilot.rs', fixture / 'pilot.rs.in')
    install(folder, 'tests/cost.rs', fixture / 'cost.rs.in')
    if (code / 'minimize.rs.in').exists():
        install(folder, 'tests/minimize.rs', code / 'minimize.rs.in')
(study / 'Cargo.toml').write_text('[workspace]\nresolver = "3"\nmembers = ' + json.dumps(packages) + '\n')
