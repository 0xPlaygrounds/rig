#!/usr/bin/env bash
set -euo pipefail
: "${LAB:?}" "${GITHUB_WORKSPACE:?}" "${GITHUB_ACTIONS:?}"
export RUSTFLAGS='-Copt-level=0 -Cdebuginfo=0'
RUSTFLAGS='-Copt-level=2 -Cdebuginfo=0' cargo build --locked -p rig-computer-use \
  --features companion --example companion --target-dir target/fast
cp target/fast/debug/examples/companion "$LAB/"
cargo build --locked -p rig --no-default-features --features cli --bin rig
cargo build --locked -p rig-nodes --features pairing,test-utils --example router
cp target/debug/rig target/debug/examples/router "$LAB/"
mkdir -p "$LAB/cargo" "$LAB/lookup" "$LAB/seed/rig" "$LAB/seed/work"
ln -s "${CARGO_HOME:-$HOME/.cargo}/registry" "$LAB/cargo/registry"
cat >"$LAB/seed/rig/settings.toml" <<SETTINGS
[model]
default = "ollama/qwen3"
[plugins]
enable = ["rig_node::RigNodePlugin", "rig_computer_use::ComputerPlugin"]
SETTINGS
(cd "$LAB/seed/work" && env -i PATH="$PATH" HOME="$LAB/seed" RIG_HOME="$LAB/seed/rig" \
  RIG_SOURCE="$GITHUB_WORKSPACE" CARGO_HOME="$LAB/cargo" RUSTFLAGS="$RUSTFLAGS" \
  RUSTUP_HOME="${RUSTUP_HOME:-$HOME/.rustup}" CARGO_INCREMENTAL=0 "$LAB/rig" build) || {
    tail -90 "$LAB/seed/rig/build.log"; exit 1;
}
