#!/usr/bin/env bash
set -euo pipefail
: "${LAB:?}"
# A timed-out story can leave its held Rigs and tmux server behind.
shared=$LAB
export LAB="$shared/$1"
if [[ $1 == story ]]; then
  LAB="$shared/$(basename "$2" .json)-$3"
fi
export LAB="${LAB}${TRIAL:-}"
mkdir "$LAB"
for item in rig e2e_relay cargo port seed; do
  ln -s "$shared/$item" "$LAB/$item"
done
case $1 in
  idle) python3 -u scripts/nodes-e2e/idle.py ;;
  candidate) xvfb-run -a -s '-screen 0 1600x1200x24' python3 -u scripts/nodes-e2e/lifecycle.py ;;
  before|detach|crash|after) target/debug/windows "$1" ;;
  starting|reload|unpair) xvfb-run -a -s '-screen 0 1600x1200x24' python3 -u scripts/nodes-e2e/boundaries.py "$1" ;;
  voice) xvfb-run -a -s '-screen 0 1600x1200x24' python3 -u scripts/nodes-e2e/voice.py ;;
  restart) xvfb-run -a -s '-screen 0 1600x1200x24' python3 -u scripts/nodes-e2e/restart.py ;;
  story) xvfb-run -a -s '-screen 0 1600x1200x24' target/debug/story "$2" "$3" python3 scripts/nodes-e2e/driver.py ;;
  controls|blink|history|joined|reported|compacted|removed|repaired)
    xvfb-run -a -s '-screen 0 1600x1200x24' target/debug/windows "$1" ;;
  *) exit 2 ;;
esac
