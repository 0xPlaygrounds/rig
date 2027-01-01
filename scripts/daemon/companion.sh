#!/usr/bin/env bash
# A headless desktop of its own, and the companion's driver on it.
set -euo pipefail
: "${LAB:?}" "${GITHUB_ACTIONS:?}"
export XDG_RUNTIME_DIR=$(mktemp -d /tmp/x.XXXXXXXX)
export WLR_BACKENDS=headless WLR_LIBINPUT_NO_DEVICES=1 WLR_RENDERER=pixman
unset DISPLAY WAYLAND_DISPLAY
printf 'xwayland disable\noutput * bg #203040 solid_color\n' >"$LAB/sway.conf"
sway -c "$LAB/sway.conf" >"$LAB/sway.log" 2>&1 &
trap 'kill %1 || true' EXIT
until compgen -G "$XDG_RUNTIME_DIR/sway-ipc.*.sock" >/dev/null && compgen -G "$XDG_RUNTIME_DIR/wayland-*" >/dev/null; do
  kill -0 %1; sleep .1
done
export SWAYSOCK=$(echo "$XDG_RUNTIME_DIR"/sway-ipc.*.sock)
export WAYLAND_DISPLAY=$(basename "$(find "$XDG_RUNTIME_DIR" -type s -name 'wayland-*' -print -quit)")
export COMPANION_SIGNS="$LAB/signs"
timeout 1500 python3 -u scripts/daemon/companion.py
