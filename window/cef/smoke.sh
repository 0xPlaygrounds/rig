#!/bin/sh
# Does Chromium start on this machine? No window is opened. Run it in the packed folder.
cd "$(dirname "$0")"
echo "page size $(getconf PAGESIZE), $(uname -m)"
bad=0
for i in 1 2 3; do timeout 60 ./rig-window-cef --smoke; code=$?; echo "exit $code"; [ $code = 0 ] || bad=1; done
exit $bad
