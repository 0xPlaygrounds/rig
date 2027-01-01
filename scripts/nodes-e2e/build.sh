#!/usr/bin/env bash
# CI only. Keep the seed build and the test-only dependency override disposable.
set -euo pipefail
: "${LAB:?}" "${GITHUB_WORKSPACE:?}"
export RUSTFLAGS='-Copt-level=0 -Cdebuginfo=0'
cargo build --locked -p rig --bin rig
cargo build --locked -p rig-nodes --features pairing --example e2e_relay
cp target/debug/rig target/debug/examples/e2e_relay "$LAB/"
mkdir "$LAB/cargo" "$LAB/.cargo"
registry="${CARGO_HOME:-$HOME/.cargo}/registry"
ln -s "$registry" "$LAB/cargo/registry"
cp -r "$registry"/src/*/iroh-1.7.0 "$LAB/iroh"
python3 - "$LAB/iroh" <<'PY'
from pathlib import Path
import sys
root = Path(sys.argv[1])
preset = root / 'src/endpoint/presets.rs'
s = preset.read_text()
a = s.index('impl Preset for N0 {')
b = s.index('\n}', a) + 2
preset.write_text(s[:a] + Path('scripts/nodes-e2e/private.rs').read_text() + s[b:])
manifest = root / 'Cargo.toml'
s = manifest.read_text()
assert s.count('tls-ring = [') == 1
manifest.write_text(s.replace('tls-ring = [', 'tls-ring = ["iroh-relay/test-utils",'))
PY
python3 scripts/nodes-e2e/trace.py
# Only builds under LAB use the private relay. cargo install runs in the
# checkout, with the same Cargo home and no dependency override.
printf '[patch.crates-io]\niroh = { path = "%s/iroh" }\n' "$LAB" > "$LAB/.cargo/config.toml"
home="$LAB/seed"
mkdir -p "$home/rig" "$home/work"
cat > "$home/rig/settings.toml" <<SETTINGS
[model]
default = "ollama/qwen3"
[compaction]
keep_recent_tokens = 0
[plugins]
enable = ["rig_node::RigNodePlugin"]
SETTINGS
(cd "$home/work" && env -i PATH="$PATH" HOME="$home" RIG_HOME="$home/rig" \
  RIG_SOURCE="$GITHUB_WORKSPACE" CARGO_HOME="$LAB/cargo" RUSTFLAGS="$RUSTFLAGS" \
  RUSTUP_HOME="${RUSTUP_HOME:-$HOME/.rustup}" CARGO_INCREMENTAL=0 "$LAB/rig" build) || {
    tail -90 "$home/rig/build.log"; exit 1;
}
grep 'Compiling iroh v1.7.0' "$home/rig/build.log" || true
grep -A2 '^name = "iroh"' "$home/rig/project/Cargo.lock" | grep -q '^source =' && exit 1
test -f "$home/rig/project/Cargo.lock"
