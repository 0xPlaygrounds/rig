"""Materialize reviewed crates outside the checkout. No Rust generation."""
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
    if 'rig' in deps:
        for name in deps['rig']:
            path = root / 'crates' / name
            extra += f'{name} = {{ path = "{path}", default-features = false }}\n'
    elif 'kernel' in deps:
        package('kernel-' + arm, 'kernel', deps['kernel'], code / 'lib.rs.in')
        extra += f'kernel = {{ package = "kernel-{arm}", path = "../kernel-{arm}" }}\n'
    folder = 'writer-' + arm
    package(folder, 'writer', deps['writer'], code / 'writer.rs.in', extra)
    if 'futures' not in deps['writer']:
        with (study / folder / 'Cargo.toml').open('a') as f:
            f.write('[dev-dependencies]\nfutures = "=0.3.34"\n')
    install(folder, 'tests/pilot.rs', fixture / 'pilot.rs.in')
    install(folder, 'tests/cost.rs', fixture / 'cost.rs.in')
    install(folder, 'tests/counter/mod.rs', fixture / 'counter.rs.in')
package('office', 'office', ['futures', 'serde'], fixture / 'office.rs.in')
for arm, parts in json.loads((source / 'extensions.json').read_text()).items():
    for stage, dependencies in parts.items():
        folder = f'{stage}-{arm}'
        links = 'venue = { path = "../venue" }\n' if stage not in ('dialect', 'dispute') or 'writer' in dependencies else ''
        if stage in ('action', 'combined', 'recall'):
            links += 'office = { path = "../office" }\n'
        for name in dependencies:
            if name in ('kernel', 'writer', 'race', 'action', 'combined', 'dialect', 'dispute'):
                links += f'{name} = {{ package = "{name}-{arm}", path = "../{name}-{arm}" }}\n'
            elif name in ('rig-agent', 'rig-core') and arm in ('rig', 'local'):
                path = root / 'crates' / name
                links += f'{name} = {{ path = "{path}", default-features = false }}\n'
            else:
                links += f'{name} = {versions[name]}\n'
        links += '[dev-dependencies]\n'
        for name in (['futures'] if stage in ('race', 'dialect', 'dispute') else ['futures', 'serde', 'serde_json']):
            if name not in dependencies:
                links += f'{name} = {versions[name]}\n'
        package(folder, stage, [], source / 'arms' / arm / f'{stage}.rs.in', links)
        install(folder, 'tests/contract.rs', fixture / f'{stage}.rs.in')
        if stage == 'combined':
            install(folder, 'tests/traffic.rs', fixture / 'traffic.rs.in')
            install(folder, 'tests/counter/mod.rs', fixture / 'counter.rs.in')
        if stage == 'dispute':
            install(folder, 'tests/migration.rs', fixture / 'migration.rs.in')

    folder = 'desk-' + arm
    packages.append(folder)
    install(folder, 'src/main.rs', fixture / 'console.rs.in')
    (study / folder / 'Cargo.toml').write_text(f'''[package]
name = "{folder}"
version = "0.0.0"
edition = "2024"
publish = false
[dependencies]
futures = "=0.3.34"
serde_json = "=1.0.154"
venue = {{ path = "../venue" }}
writer = {{ package = "writer-{arm}", path = "../writer-{arm}" }}
dialect = {{ package = "dialect-{arm}", path = "../dialect-{arm}" }}
dispute = {{ package = "dispute-{arm}", path = "../dispute-{arm}" }}
''')
(study / 'Cargo.toml').write_text('[workspace]\nresolver = "3"\nmembers = ' + json.dumps(packages) + '\n')
