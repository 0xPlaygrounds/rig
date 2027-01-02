#!/bin/bash
set -euo pipefail
: "${GITHUB_ACTIONS:?}" "${RUNNER_TEMP:?}"
role=$1
package=$PWD/package
mkdir -p -m700 "$package/home/target/debug"
chmod 700 "$package" "$package/home"
install -m755 scripts/daemon/desktop/run "$package/run"
cd product
export RIG_SOURCE=$PWD RIG_HOME="$RUNNER_TEMP/agent"
mkdir -m700 "$RIG_HOME"
export RUSTFLAGS='-Copt-level=0 -Cdebuginfo=0' CARGO_PROFILE_DEV_DEBUG=0
cargo build --locked -p rig --no-default-features --features cli,rig-cli/prebuilt-agent --bin rig
strip -o "$package/rig" target/debug/rig
cat > "$RIG_HOME/settings.toml" <<'TOML'
[model]
default = "chatgpt/gpt-6.2-sol"
[plugins]
enable = [
    "rig_node::RigNodePlugin",
    "rig_basics::subagents::SubagentsPlugin",
    "rig_plugins::watch::WatchPlugin",
    "rig_basics::fast::FastPlugin",
TOML
case "$role" in
    laptop) printf '    "rig_computer_use::ComputerPlugin",\n    "rig_computer_use::VirtualDesktopPlugin",\n' >> "$RIG_HOME/settings.toml" ;;
    thor) ;;
    *) exit 1 ;;
esac
cat >> "$RIG_HOME/settings.toml" <<'TOML'
]
[voice]
provider = "pipeline"
[voice.stt]
base_url = "http://127.0.0.1:8000/v1"
model = "Systran/faster-whisper-base.en"
[voice.tts]
base_url = "http://127.0.0.1:8000/v1"
model = "speaches-ai/piper-en_US-hfc_female-medium"
voice = "hfc_female"
speed = 1.35
TOML
"$package/rig" build
strip -o "$package/home/target/debug/rig-harness-agent" "$RIG_HOME/target/debug/rig-harness-agent"
chmod 755 "$package/rig" "$package/home/target/debug/rig-harness-agent"
cp "$RIG_HOME/settings.toml" "$package/home/"
git rev-parse HEAD > "$package/commit"
echo "$role" > "$package/role"
