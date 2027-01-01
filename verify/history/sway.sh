# A headless desktop for the window histories. Source it.
export XDG_RUNTIME_DIR=$(mktemp -d)
export WLR_BACKENDS=headless WLR_LIBINPUT_NO_DEVICES=1 WLR_RENDERER=pixman
unset DISPLAY WAYLAND_DISPLAY
echo 'xwayland disable' >"$RUNNER_TEMP/sway.conf"
sway -c "$RUNNER_TEMP/sway.conf" >"$RUNNER_TEMP/sway.log" 2>&1 &
until compgen -G "$XDG_RUNTIME_DIR/sway-ipc.*.sock" >/dev/null && compgen -G "$XDG_RUNTIME_DIR/wayland-*" >/dev/null; do sleep .1; done
export SWAYSOCK=$(echo "$XDG_RUNTIME_DIR"/sway-ipc.*.sock)
export WAYLAND_DISPLAY=$(basename "$(find "$XDG_RUNTIME_DIR" -type s -name 'wayland-*' -print -quit)")
