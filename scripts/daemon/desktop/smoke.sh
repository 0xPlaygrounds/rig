#!/bin/bash
set -euo pipefail
export HOME=$(mktemp -d) XDG_RUNTIME_DIR=$(mktemp -d) WLR_BACKENDS=headless WLR_LIBINPUT_NO_DEVICES=1 WLR_RENDERER=pixman
unset DISPLAY WAYLAND_DISPLAY XDG_DATA_HOME
mkdir "$HOME/real work"
tar xzf "$1" -C "$HOME"
run="$HOME/run"
cd "$HOME/real work"
"$run" install-menu
desktop-file-validate "$HOME"/.local/share/applications/rig-trial-*.desktop
printf 'xwayland disable\noutput HEADLESS-1 resolution 960x600\ndefault_border none\n' > "$HOME/sway.conf"
sway -c "$HOME/sway.conf" > "$HOME/sway.log" 2>&1 &
sway=$!
trap 'kill "$sway" || true' EXIT
until compgen -G "$XDG_RUNTIME_DIR/sway-ipc.*.sock" >/dev/null && compgen -G "$XDG_RUNTIME_DIR/wayland-*" >/dev/null; do kill -0 "$sway"; sleep .1; done
export SWAYSOCK=$(echo "$XDG_RUNTIME_DIR"/sway-ipc.*.sock)
export WAYLAND_DISPLAY=$(basename "$(find "$XDG_RUNTIME_DIR" -type s -name 'wayland-*' -print -quit)")
"$run" window &
window=$!
for i in {1..60}; do
    kill -0 "$window"
    if swaymsg -r -t get_tree | jq -e '.. | objects | select(.app_id? == "rig-window" and .rect.width == 960 and .rect.height == 600)' >/dev/null; then break; fi
    sleep 1
done
swaymsg -r -t get_tree | jq -e '.. | objects | select(.app_id? == "rig-window") | .rect | select(.width == 960 and .height == 600)'
test -S "$HOME/home/node/control.sock"
test ! -e "$HOME/home/scripted-url"
"$run" window
for i in {1..45}; do
    if "$run" node json list | jq -e 'length == 1' >/dev/null; then break; fi
    sleep 1
done
"$run" node json list | jq -e 'length == 1 and (.[0].agents | length > 0) and .[0].folder == env.HOME'
swaymsg -q '[app_id="rig-window"] kill'
wait "$window"
"$run" stop-all
echo 'PASS desktop launchers, 960x600 Rig, node socket, prebuilt session and shutdown without a model request'
