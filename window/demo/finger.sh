#!/bin/bash
# finger.py on a KWin without a screen: finger.sh WINDOW. Needs kwin_wayland, the protocols of Plasma and pywayland.
set -u
cd "$(dirname "$0")"
export FINGER=$(mktemp -d) XDG_RUNTIME_DIR=$(mktemp -d) KWIN_WAYLAND_NO_PERMISSION_CHECKS=1 KWIN_COMPOSE=${KWIN_COMPOSE-Q} QT_QPA_PLATFORM=
unset DISPLAY WAYLAND_DISPLAY
mkdir "$FINGER/proto"; touch "$FINGER/keyboard"
python3 -m pywayland.scanner -o "$FINGER/proto" -i /usr/share/wayland/wayland.xml $(find /usr/share -name fake-input.xml | head -1) \
  $(find /usr/share -name input-method-unstable-v1.xml | head -1) || exit 1
printf '#!/bin/sh\nexec %s %s 2>>%s\n' "$(command -v python3)" "$PWD/finger-keyboard.py" "$FINGER/keyboard.log" >"$FINGER/keys.sh"; chmod +x "$FINGER/keys.sh"
[ -z "${KEYBOARD:-}" ] || printf '#!/bin/sh\nexport QT_QPA_PLATFORM=wayland QT_WAYLAND_SHELL_INTEGRATION=\nexec %s >>%s 2>&1\n' "$KEYBOARD" "$FINGER/keyboard.log" >"$FINGER/keys.sh"
rm -rf home
export WINDOW=$1
dbus-run-session bash -c '
  kwin_wayland --virtual --width 1280 --height 800 --no-lockscreen --socket wayland-rig --inputmethod "$FINGER/keys.sh" >"$FINGER/kwin.log" 2>&1 & kwin=$!
  for i in $(seq 100); do [ -S "$XDG_RUNTIME_DIR/wayland-rig" ] && break; sleep .1; done; sleep 2
  # Newer ones paint nothing without a graphics card, and then no window gets a frame.
  gdbus call --session -d org.kde.KWin -o /KWin -m org.kde.KWin.supportInformation | grep -q "Compositing is not active" && { echo "this KWin does not paint"; kill $kwin; exit 3; }
  WAYLAND_DISPLAY=wayland-rig timeout 240 python3 -u finger.py "$WINDOW"; code=$?
  kill $kwin; exit $code'
code=$?
echo "--- keyboard"; tail -5 "$FINGER/keyboard.log" 2>/dev/null; echo "--- kwin"; tail -${KWIN_LINES:-8} "$FINGER/kwin.log"
cp "$FINGER/window.log" "../../target/window-${NAME:-own}.log"; cp "$FINGER/keyboard" "../../target/keyboard-${NAME:-own}.log"
echo "--- text-input of the window"; grep -o "zwp_text_input[a-z_0-9]*[@#][0-9]*\.[a-z_]*([^)]*)" "$FINGER/window.log" | sed 's/[@#][0-9]*//' | uniq -c | head -40
grep "global(.*text_input\|bind(.*text_input" "$FINGER/window.log" | cut -c1-160
exit $code
