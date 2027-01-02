#!/bin/bash
# A Wayland desktop without a screen, of 1280x800 or SIZE, with one window on it: desk.sh NAME PROGRAM STEPS...
# A step is `wait SECONDS`, `shot FILE`, `type WORDS`, `key NAME`, `click X Y` or `run COMMAND`.
set -u
name=$1 program=$2; shift 2
export XDG_RUNTIME_DIR=$(mktemp -d) WLR_BACKENDS=headless WLR_LIBINPUT_NO_DEVICES=1
[ -e /dev/dri/renderD128 ] && export WLR_RENDERER=gles2 || export WLR_RENDERER=pixman
unset DISPLAY WAYLAND_DISPLAY
printf "output HEADLESS-1 resolution ${SIZE:-1280x800}\ndefault_border none\nfocus_follows_mouse no\n" > "$XDG_RUNTIME_DIR/conf"
dbus-run-session sway -c "$XDG_RUNTIME_DIR/conf" > "/tmp/$name-sway.log" 2>&1 &
until ls "$XDG_RUNTIME_DIR"/wayland-? >/dev/null 2>&1 && ls "$XDG_RUNTIME_DIR"/sway-ipc.*.sock >/dev/null 2>&1; do sleep .1; done
export WAYLAND_DISPLAY=$(basename "$(ls -d "$XDG_RUNTIME_DIR"/wayland-? | head -1)") SWAYSOCK=$(ls "$XDG_RUNTIME_DIR"/sway-ipc.*.sock)
mkdir -p target/shots
# A desktop without devices gives its windows no keyboard. This one is there all the time, and does nothing.
(while :; do wtype -s 100000; done) & keyboard=$!
python3 window/demo/demo.py $program > "/tmp/$name.log" 2>&1 &
demo=$!
for step in "$@"; do
  set -- $step
  case $1 in
    wait) sleep "$2" ;;
    shot) grim "target/shots/$name-$2.png" && echo "shot $2" ;;
    type) shift; wtype -s 600 -d 30 "$*" -s 200 ;;
    key) shift; wtype -s 600 "$@" -s 200 ;;
    click) wlrctl pointer move -5000 -5000; wlrctl pointer move "$2" "$3"; sleep .1; wlrctl pointer click left ;;
    # The process of the page: of those that the zygotes made the one that has worked most.
    crash) kill -9 "$(ps -eo pid,time,rss,args --sort=-rss | grep 'type=zygote' | grep -v grep | sed -n 2p | awk '{print $1}')" ;;
    run) shift; eval "$*" ;;
  esac
done
swaymsg -t get_tree | grep -o '"app_id": "[^"]*"\|"name": "Rig[^"]*"' | sort -u
kill -0 $demo 2>/dev/null && echo "still runs" || echo "it ended"
swaymsg -q '[title=".*"] kill'; sleep 2; kill $demo 2>/dev/null
echo "--- what it said"; tail -n 25 "/tmp/$name.log"; grep -i "error" "/tmp/$name-sway.log" | tail -n 4
kill $keyboard
swaymsg -q exit
