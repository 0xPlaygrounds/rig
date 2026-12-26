#!/bin/bash
# Builds the launcher and the agent as a user does. Writes what starts it to $REAL/env.
set -ex
export REAL=$RUNNER_TEMP/real; mkdir -p $REAL/project $REAL/home/plugins
# As in a user's shell: other flags rebuild everything.
echo "unset $(env | grep -oE '^(CARGO|RUST)[A-Z_]*' | grep -v '_HOME$' | tr '\n' ' ')" >$REAL/env
cat >>$REAL/env <<X
export CARGO_HOME=${CARGO_HOME:-$HOME/.cargo} RUSTUP_HOME=${RUSTUP_HOME:-$HOME/.rustup}
export RIG_HOME=$REAL/home RIG_SOURCE=$PWD LLAMACPP_API_BASE_URL=http://127.0.0.1:8080/v1 PATH=$PATH
X
time cargo build --locked --bin rig; cp target/debug/rig $REAL/rig
. $REAL/env
nohup python3 .github/real/server.py $REAL/requests >$REAL/server.log 2>&1 &
rsync -rlc --exclude target --exclude Cargo.lock plugins/rig-voice/ $RIG_HOME/plugins/rig-voice/
printf '[model]\ndefault = "llamacpp/LLaMA_CPP"\n' >$RIG_HOME/settings.toml
$REAL/rig plugin add rig_voice::VoicePlugin --path $RIG_HOME/plugins/rig-voice --crate rig-voice
for p in rig_tui::WindowPlugin rig_computer_use::ComputerPlugin rig_computer_use::FoxPlugin; do $REAL/rig plugin enable $p; done
cat $RIG_HOME/settings.toml
time $REAL/rig build || { find $RIG_HOME -name '*.log' | xargs tail -n 80; exit 1; }
ls -la $RIG_HOME/bin
