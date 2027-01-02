#!/usr/bin/env bash
set -euo pipefail
: "${LAB:?}" "${GITHUB_WORKSPACE:?}" "${GITHUB_ACTIONS:?}"
export RUSTFLAGS='-Copt-level=0 -Cdebuginfo=0'
plugins='"rig_node::RigNodePlugin"'
features=cli,rig-cli/isolated-node
if [ -n "${PACKED:-}" ]; then
    features=$features,rig-cli/prebuilt-agent
    plugins="$plugins, \"rig_basics::fast::FastPlugin\""
fi
if [ -n "${HELPERS:-}" ]; then
    plugins="$plugins, \"rig_basics::subagents::SubagentsPlugin\""
fi
if [ -n "${VIRTUAL:-}" ]; then
    plugins="$plugins, \"rig_computer_use::VirtualDesktopPlugin\""
fi
if [ -n "${COMPANION:-}" ]; then
  plugins="$plugins, \"rig_computer_use::ComputerPlugin\""
  cp Cargo.lock plugins/rig-voice/Cargo.lock
  RUSTFLAGS='-Copt-level=2 -Cdebuginfo=0' cargo build \
    --manifest-path plugins/rig-voice/companion/Cargo.toml --features trial --target-dir target/fast
  cp target/fast/debug/rig-companion "$LAB/"
fi
cargo build --locked -p rig --no-default-features --features "$features" --bin rig
cp target/debug/rig "$LAB/"
mkdir -p "$LAB/cargo" "$LAB/lookup" "$LAB/seed/rig" "$LAB/seed/work"
ln -s "${CARGO_HOME:-$HOME/.cargo}/registry" "$LAB/cargo/registry"
cat >"$LAB/seed/rig/settings.toml" <<SETTINGS
[model]
default = "ollama/qwen3"
[plugins]
enable = [$plugins]
SETTINGS
(cd "$LAB/seed/work" && env -i PATH="$PATH" HOME="$LAB/seed" RIG_HOME="$LAB/seed/rig" \
  RIG_SOURCE="$GITHUB_WORKSPACE" CARGO_HOME="$LAB/cargo" RUSTFLAGS="$RUSTFLAGS" \
  RUSTUP_HOME="${RUSTUP_HOME:-$HOME/.rustup}" CARGO_INCREMENTAL=0 "$LAB/rig" build) || {
    tail -90 "$LAB/seed/rig/build.log"; exit 1;
}
