#!/usr/bin/env bash
# Types into the window_smoke example through a real device and checks what
# the shared editor did. CI only; needs tmux, or sway, swaymsg, jq and wtype.
#
#   command_search_smoke.sh pty candidate|base BINARY
#   command_search_smoke.sh window candidate BINARY
set -euo pipefail

device=$1
build=$2
binary=$(realpath "$3")
case "$device:$build" in
  pty:candidate | pty:base | window:candidate) ;;
  *) echo "unknown run $device:$build" >&2; exit 2 ;;
esac

root=$(mktemp -d)
events=
app=
compositor=
export TMUX_TMPDIR=$root
unset TMUX

mux() { tmux -u -L search -f /dev/null "$@"; }
screen() { mux capture-pane -p -t search; }

finish() {
  status=$?
  trap - EXIT
  if [ "$status" -ne 0 ]; then
    echo "--- events at failure"
    cat "$events" 2>/dev/null || true
    [ "$device" = window ] || screen 2>/dev/null || true
    cat "$root"/*/stderr 2>/dev/null || true
  fi
  mux kill-server 2>/dev/null || true
  [ -z "$app" ] || kill "$app" 2>/dev/null || true
  [ -z "$compositor" ] || kill "$compositor" 2>/dev/null || true
  exit "$status"
}
trap finish EXIT

fail() { echo "FAIL ($device, $build): $*" >&2; exit 1; }

# Runs a command until it succeeds, for at most 20 seconds.
wait_for() {
  for _ in $(seq 100); do
    if "$@"; then return; fi
    sleep 0.2
  done
  fail "timed out: $*"
}

seen() { grep -Fxq -- "$1" "$events" 2>/dev/null; }
count() { grep -Fxc -- "$1" "$events" || true; }
line() { grep -Fxn -m1 -- "$1" "$events" | cut -d: -f1; }
shows() { screen | grep -F -- "$1" >/dev/null; }
none_ran() { if grep '^ran:' "$events"; then fail "a command ran"; fi; }
editor_is() {
  last=$(grep '^editor:' "$events" | tail -n 1)
  [ "$last" = "editor:$1" ] || fail "editor has '$last', expected '$1'"
}

# Every run has its own home, project and event log.
new_run() {
  run=$root/$1
  events=$run/events
  mkdir -p "$run/home" "$run/rig" "$run/project"
}

start_pty() {
  new_run "$1"
  mux new-session -d -s search -x 100 -y 30 -c "$run/project" \
    env -i PATH="$PATH" TERM=screen-256color LANG=C.UTF-8 \
    HOME="$run/home" RIG_HOME="$run/rig" COMMAND_SEARCH_LOG="$events" "$binary"
  wait_for seen 'editor:'
  # The terminal's answers to startup queries are read before the first key.
  sleep 1
}

# One key at a time, each seen by the editor before the next.
type_pty() {
  typed=
  for ((i = 0; i < ${#1}; i++)); do
    typed+=${1:i:1}
    mux send-keys -t search -l -- "${1:i:1}"
    wait_for seen "editor:$typed"
  done
}

stop_pty() {
  mux has-session -t search || fail "the app exited early"
  echo "--- $device $build events: $run"
  cat "$events"
  mux kill-server
}

# Name completion opened on this same probe, so a missing help menu on the
# base is not a probe that sees no menus.
pty() {
  start_pty lighthouse
  type_pty /lighthouse
  wait_for seen 'menu:l=>lantern'
  if [ "$build" = candidate ]; then
    wait_for seen 'menu:lighthouse=>lantern'
    wait_for shows 'Inspect the lighthouse log'
    shows '/lantern' || fail "the menu does not show /lantern"
    echo '--- candidate menu for /lighthouse'
    screen
    none_ran
    mux send-keys -t search Tab
    wait_for seen 'editor:/lantern '
    sleep 1
    editor_is '/lantern '
    none_ran
    mux send-keys -t search Enter
    wait_for seen 'ran:lantern'
    sleep 1
    check_lantern
  else
    sleep 1
    if seen 'menu:lighthouse=>lantern'; then fail "the base searches help"; fi
    if shows 'Inspect the lighthouse log'; then fail "the base shows a help match"; fi
    mux send-keys -t search Tab
    sleep 1
    editor_is /lighthouse
    mux send-keys -t search Enter
    wait_for seen 'recalled:/lighthouse:Unknown command /lighthouse.'
    none_ran
  fi
  stop_pty

  start_pty free
  type_pty /free
  wait_for seen 'menu:=>compact,lantern'
  if [ "$build" = candidate ]; then
    wait_for seen 'menu:free=>compact'
    wait_for shows 'Summarize older messages to free context'
    echo '--- candidate menu for /free'
    screen
  else
    sleep 1
    if seen 'menu:free=>compact'; then fail "the base searches help"; fi
  fi
  mux send-keys -t search Enter
  wait_for seen 'recalled:/free:Unknown command /free.'
  sleep 1
  check_free
  stop_pty
}

check_lantern() {
  [ "$(count 'ran:lantern')" = 1 ] || fail "/lantern did not run exactly once"
  [ "$(grep -c '^ran:' "$events")" = 1 ] || fail "another command ran"
  [ "$(count 'sent:/lantern ')" = 1 ] || fail "/lantern was not sent exactly once"
  [ "$(grep -c '^sent:' "$events")" = 1 ] || fail "something else was sent"
}

# Enter on a help match sends what was typed and nothing else.
check_free() {
  none_ran
  [ "$(count 'sent:/free')" = 1 ] || fail "/free was not sent exactly once"
  [ "$(grep -c '^sent:' "$events")" = 1 ] || fail "something else was sent"
  if grep -F 'editor:/compact' "$events"; then fail "Enter completed /compact"; fi
  editor_is /free
}

sway_ready() {
  kill -0 "$compositor" || fail "sway exited"
  compgen -G "$XDG_RUNTIME_DIR/sway-ipc.*.sock" >/dev/null &&
    find "$XDG_RUNTIME_DIR" -type s -name 'wayland-*' | grep . >/dev/null
}

start_sway() {
  export XDG_RUNTIME_DIR=$root/runtime
  mkdir -m 700 "$XDG_RUNTIME_DIR"
  export WLR_BACKENDS=headless WLR_LIBINPUT_NO_DEVICES=1 WLR_RENDERER=pixman
  unset DISPLAY WAYLAND_DISPLAY SWAYSOCK
  echo 'xwayland disable' >"$root/sway.conf"
  sway -c "$root/sway.conf" &
  compositor=$!
  wait_for sway_ready
  SWAYSOCK=$(compgen -G "$XDG_RUNTIME_DIR/sway-ipc.*.sock")
  WAYLAND_DISPLAY=$(basename "$(find "$XDG_RUNTIME_DIR" -type s -name 'wayland-*' -print -quit)")
  export SWAYSOCK WAYLAND_DISPLAY
}

focused() {
  kill -0 "$app" || fail "the window exited"
  swaymsg -t get_tree |
    jq -e '[.. | objects | select(.focused == true and .name == "rig")] | length == 1' >/dev/null
}

no_window() {
  swaymsg -t get_tree | jq -e '[.. | objects | select(.name == "rig")] | length == 0' >/dev/null
}

start_window() {
  new_run "$1"
  (
    cd "$run/project"
    exec env HOME="$run/home" RIG_HOME="$run/rig" COMMAND_SEARCH_LOG="$events" \
      timeout 90s "$binary" --window </dev/null >"$run/stdout" 2>"$run/stderr"
  ) &
  app=$!
  wait_for focused
  wait_for seen 'editor:'
}

stop_window() {
  kill -0 "$app" || fail "the window exited early"
  echo "--- $device $build events: $run"
  cat "$events"
  kill "$app"
  wait "$app" || true
  app=
  wait_for no_window
}

# One wtype per run: its virtual keyboard leaves with it. The first wait lets
# the client bind the keyboard, as in the hello smoke.
window() {
  start_sway
  start_window lighthouse
  wtype -s 1500 -d 150 /lighthouse -s 3500 -k Tab -s 2000 -k Return -s 1000 &
  keyboard=$!
  wait_for seen 'menu:lighthouse=>lantern'
  sleep 0.6
  grim "$RUNNER_TEMP/help-matches.png"
  wait "$keyboard"
  wait_for seen 'ran:lantern'
  sleep 1
  seen 'menu:lighthouse=>lantern' || fail "no help match was listed"
  seen 'editor:/lantern ' || fail "Tab did not insert /lantern"
  [ "$(line 'menu:lighthouse=>lantern')" -lt "$(line 'editor:/lantern ')" ] ||
    fail "/lantern was inserted before it was listed"
  [ "$(line 'editor:/lantern ')" -lt "$(line 'ran:lantern')" ] ||
    fail "/lantern ran before Tab inserted it"
  check_lantern
  stop_window

  start_window free
  wtype -s 1500 -d 150 /free -s 2000 -k Return -s 1000
  wait_for seen 'recalled:/free:Unknown command /free.'
  sleep 1
  seen 'menu:free=>compact' || fail "no help match was listed"
  check_free
  stop_window
}

"$device"
echo "PASS: $device $build"
