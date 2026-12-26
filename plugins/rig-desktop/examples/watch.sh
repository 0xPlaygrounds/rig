#!/usr/bin/env bash
# Runs the `watch` example ($1) on a headless compositor and takes pictures of it ($2-N.png). Fails
# unless the agent's desktop, known by the colour of its window's title, is in the right half of
# Rig's window, and gone from the process list once Rig is killed.
set -euo pipefail
export XDG_RUNTIME_DIR=$(mktemp -d) RIG_HOME=$(mktemp -d)
unset DISPLAY WAYLAND_DISPLAY
printf 'output HEADLESS-1 mode 1512x982\ndefault_border none\nxwayland disable\n' >"$RIG_HOME/sway.conf"
WLR_BACKENDS=headless WLR_LIBINPUT_NO_DEVICES=1 WLR_RENDERER=pixman sway -c "$RIG_HOME/sway.conf" >"$RIG_HOME/sway.log" 2>&1 &
compositor=$!
trap 'kill "$compositor" 2>/dev/null || true' EXIT
until display=$(find "$XDG_RUNTIME_DIR" -maxdepth 1 -type s -name 'wayland-*' | grep .); do
  kill -0 "$compositor"
  sleep 0.1
done
export WAYLAND_DISPLAY=$(basename "$display")
"$1" --window </dev/null >"$2.log" 2>&1 &
rig=$!
seen=
for n in $(seq 1 24); do
  sleep 1
  kill -0 "$rig" || { cat "$2.log"; exit 1; }
  grim -t ppm "$2.ppm"
  if python3 -I - "$2.ppm" <<'P'
import sys
data = open(sys.argv[1], "rb").read()
_, size, _, pixels = data.split(b"\n", 3)
width, height = map(int, size.split())
right = (pixels[(y * width + x) * 3:][:3] for y in range(0, height, 3) for x in range(width // 2, width, 3))
title = (0x28, 0x55, 0x77)  # sway's own, give or take the scaling
sys.exit(sum(all(abs(a - b) < 4 for a, b in zip(pixel, title)) for pixel in right) < 50)
P
  then
    seen=$((${seen:-0} + 1))
    grim "$2-$seen.png"
    [ "$seen" -ge 5 ] && break
  fi
done
grim "$2-last.png"
[ -n "$seen" ] || { echo "the desktop never showed"; cat "$2.log"; exit 1; }
kill -KILL "$rig"
sleep 1
if pgrep -a foot; then echo "the desktop outlived Rig"; exit 1; fi
echo "the desktop was seen $seen times and ended with Rig"
