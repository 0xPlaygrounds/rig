#!/bin/bash
# Generate the combined plugin build in a disposable home, without a login or any user sessions.
set -euo pipefail
: "${GITHUB_ACTIONS:?}" "${GITHUB_WORKSPACE:?}"
export LAB=$(mktemp -d /tmp/b.XXXXXXXX)
export RUSTFLAGS='-Copt-level=0 -Cdebuginfo=0' CARGO_INCREMENTAL=0
cargo build --locked -p rig --no-default-features --features cli,rig-cli/isolated-node,rig-cli/prebuilt-agent --bin rig
cp target/debug/rig "$LAB/"
mkdir -p "$LAB"/{cargo,lookup,seed/{work,rig}}
ln -s "${CARGO_HOME:-$HOME/.cargo}/registry" "$LAB/cargo/registry"
mkdir -p target/bridge-agent
ln -s "$PWD/target/bridge-agent" "$LAB/seed/rig/target"
cat > "$LAB/seed/rig/settings.toml" <<SETTINGS
[model]
default = "claude-code/claude-test"
[plugins]
enable = ["rig_node::RigNodePlugin", "rig_bridge::BridgePlugin", "rig_basics::subagents::SubagentsPlugin", "rig_plugins::watch::WatchPlugin", "rig_computer_use::ComputerPlugin", "rig_computer_use::VirtualDesktopPlugin", "rig_basics::telemetry::effect_log::EffectLogPlugin", "rig_tui::WindowPlugin", "rig_computer_use::FoxPlugin", "rig_basics::fast::FastPlugin"]
[[plugins.extra]]
crate = "rig-voice"
plugin = "rig_voice::VoicePlugin"
path = "$PWD/plugins/rig-voice"
[[plugins.extra]]
crate = "rig-workspaces"
plugin = "rig_workspaces::WorkspacesPlugin"
path = "$PWD/plugins/rig-workspaces"
SETTINGS
if [[ -n ${NO_PATTERN_KILL:-} ]]; then
    cat >> "$LAB/seed/rig/settings.toml" <<SETTINGS
[[plugins.extra]]
crate = "no-pattern-kill"
plugin = "no_pattern_kill::NoPatternKillPlugin"
path = "$NO_PATTERN_KILL"
SETTINGS
fi
(cd "$LAB/seed/work" && env -i PATH="$PATH" HOME="$LAB/seed" RIG_HOME="$LAB/seed/rig" \
  RIG_SOURCE="$GITHUB_WORKSPACE" CARGO_HOME="$LAB/cargo" RUSTFLAGS="$RUSTFLAGS" \
  RUSTUP_HOME="${RUSTUP_HOME:-$HOME/.rustup}" CARGO_INCREMENTAL=0 "$LAB/rig" plugin check --build)

# lab.py copies this directory to /tmp, often on a different filesystem from Cargo.
mv "$LAB/seed/rig/target" "$LAB/seed/rig/built"
mkdir -p "$LAB/seed/rig/target/debug"
python3 -u scripts/daemon/bridge.py
