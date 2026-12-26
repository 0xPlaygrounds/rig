#!/usr/bin/env bash
# CI only. Use the same window_smoke binary in a PTY and on the isolated
# Sway display set up by window.yaml. No launcher, saved sessions or model.
set -euo pipefail
binary=$(realpath "$1")

wait_for() {
  for _ in $(seq 100); do
    if "$@"; then return; fi
    sleep 0.2
  done
  echo "Timed out: $*" >&2
  return 1
}

focused() {
  swaymsg -t get_tree | jq -e '[.. | objects | select(.focused and .name == "rig")] | length == 1' >/dev/null
}

# Each probe runs in its own directory, with a fresh Rig home and tmux socket.
probe() (
  device=$1 word=$2 command=$3
  echo "--- $device /$word"
  cd "$(mktemp -d)"
  export HOME=$PWD RIG_HOME=$PWD/rig COMMAND_SEARCH_LOG=$PWD/events
  mkdir rig
  touch events
  seen() { grep -Fxq -- "$1" events; }
  mux() { tmux -u -S "$PWD/mux" -f /dev/null "$@"; }
  menu() { mux capture-pane -pt search | grep -F 'Help matches' >/dev/null; }
  if [ "$device" = pty ]; then
    trap 'cat events; mux kill-server || true' EXIT
    mux new-session -d -s search -x 100 -y 30 -c "$PWD" \
      env -i PATH="$PATH" TERM=screen-256color LANG=C.UTF-8 HOME="$HOME" \
      RIG_HOME="$RIG_HOME" COMMAND_SEARCH_LOG="$COMMAND_SEARCH_LOG" "$binary"
    wait_for seen 'editor:'
    mux send-keys -t search -l "/$word"
    wait_for seen "menu:$word=>$command"
    wait_for menu
    mux capture-pane -pt search | tee screen
    grep -F "/$command" screen | grep -F "$word"
    if [ "$word" = lighthouse ]; then
      mux send-keys -t search Tab
      wait_for seen 'editor:/lantern '
      if grep -E '^(sent|ran):' events; then exit 1; fi
    fi
    mux send-keys -t search Enter
  else
    timeout 60s "$binary" --window </dev/null &
    app=$!
    trap 'cat events; kill "$app" || true; wait "$app" || true' EXIT
    wait_for focused
    wait_for seen 'editor:'
    # Keep a single virtual keyboard attached through the entire sequence.
    keys=()
    if [ "$word" = lighthouse ]; then keys=(-k Tab -s 1500); fi
    wtype -s 1500 -d 150 "/$word" -s 3500 "${keys[@]}" -k Return -s 500 &
    keyboard=$!
    wait_for seen "menu:$word=>$command"
    sleep 0.6
    grim "$RUNNER_TEMP/help-$word.png"
    wait "$keyboard"
  fi

  if [ "$word" = lighthouse ]; then
    wait_for seen 'sent:/lantern '
    # A suggestion, an insertion, then exactly one submission and handler.
    grep -E '^(menu:lighthouse|editor:/lantern|sent:|ran:)' events | uniq >actual
    printf '%s\n' 'menu:lighthouse=>lantern' 'editor:/lantern ' 'ran:lantern' 'sent:/lantern ' | diff -u - actual
    test "$(grep -c '^ran:' events)" = 1
  else
    wait_for seen 'recalled:/free:Unknown command /free.'
    if grep -E '^(ran:|editor:/compact)' events; then exit 1; fi
    seen 'sent:/free'
  fi
  test "$(grep -c '^sent:' events)" = 1
  echo "PASS: $device /$word"
)

for device in pty window; do
  probe "$device" lighthouse lantern
  probe "$device" free compact
done
