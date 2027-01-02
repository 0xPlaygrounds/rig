#!/bin/bash
set -euo pipefail
: "${GITHUB_ACTIONS:?}"
source_dir=$1
trial=$2
tools=$PWD/scripts/daemon/trial
mkdir -p "$trial"/{prebuilt,home/target/debug,work,runtime}
chmod 700 "$trial" "$trial"/{home,work,runtime}
cd "$source_dir"
export RIG_SOURCE=$PWD RIG_HOME="$RUNNER_TEMP/build-$3"
mkdir -p "$RIG_HOME"
features=cli
if [[ $3 == laptop || $3 == host ]]; then
    features=cli,rig-cli/isolated-node
    echo "$3" >"$trial/role"
fi
cargo build --locked -p rig --no-default-features --features "$features" --bin rig
cp target/debug/rig "$trial/"
printf '[model]\ndefault = "ollama/qwen3"\n' >"$RIG_HOME/settings.toml"
if test -f "$trial/role"; then
    # The 30-second stamp should finish in the turn that requested it.
    printf '[tools]\npatience_secs = 120\n' >>"$RIG_HOME/settings.toml"
fi
if test "$3" != plain; then
    mkdir -m 700 "$trial/work/third"
    printf '[plugins]\nenable = ["rig_node::RigNodePlugin"]\n' >>"$RIG_HOME/settings.toml"
fi
if test -f "$trial/role"; then
    mkdir -m 700 "$trial/work/$3" "$trial/work/fresh"
    if test "$3" = laptop; then
        printf 'disable = ["rig_basics::coding_tools::ShellTool"]\n' >>"$RIG_HOME/settings.toml"
    fi
fi
"$trial/rig" build
cp "$RIG_HOME/settings.toml" "$trial/home/"
cp "$RIG_HOME/target/debug/rig-harness-agent" "$trial/home/target/debug/"
strip "$trial/rig" "$trial/home/target/debug/rig-harness-agent"
(cd "$RIG_HOME/project" && CARGO_TERM_COLOR=never cargo tree --prefix none --format '{p}') >"$trial/prebuilt/tree"
cat >"$trial/prebuilt/cargo" <<'EOF'
#!/bin/sh
set -eu
case "$*" in
 'tree --prefix none --format {p}') cat "$(dirname "$0")/tree" ;;
 'build --package rig-harness-agent') test -x ../target/debug/rig-harness-agent ;;
 *) echo 'Frozen trial, cannot run Cargo' >&2; exit 1 ;;
esac
EOF
git rev-parse HEAD >"$trial/commit"
git archive --prefix=source/ HEAD | tar -x -C "$trial"
cp "$tools/run" "$trial/"
if test -f "$trial/role"; then
    cp "$tools/paired.py" "$trial/model.py"
else
    cp "$tools/model.py" "$trial/"
fi
cat >"$trial/prebuilt/xdg-open" <<'EOF'
#!/bin/sh
printf 'file://%s\n' "$1"
if [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then
    export XDG_RUNTIME_DIR="$TRIAL_DISPLAY_RUNTIME"
    exec /usr/bin/xdg-open "$1"
fi
EOF
chmod +x "$trial/prebuilt/xdg-open"
chmod +x "$trial/run" "$trial/prebuilt/cargo"
file "$trial/rig" "$trial/home/target/debug/rig-harness-agent"
