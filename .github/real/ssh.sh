#!/bin/bash
# The launcher over SSH, with someone at the screen.
sudo sqlite3 "/Library/Application Support/com.apple.TCC/TCC.db" "select service, client, auth_value from access" | grep -E "Terminal|ScreenCapture|Accessib"
. $REAL/env; mkdir -p $RIG_DESKTOP_SEEN
go=". $REAL/env; cd $REAL/project"; term="export TERM=xterm-256color; stty rows 40 cols 120"
agents() { ps -axo pid,ppid,etime,command | grep -E "$REAL/(rig|home/run)" | grep -vE "grep|ssh |bash"; }
echo "=== rig --window over ssh"; $RIG_SSH -tt "$go; $REAL/rig --window; echo code \$?" </dev/null 2>&1 | tail -20
echo "=== bare rig over ssh, ended with Ctrl+D"
( sleep 20; printf 'typed over ssh'; sleep 1; printf '\r'; sleep 8; printf '\x04'; sleep 30 ) | $RIG_SSH -tt "$term; $go; $REAL/rig; echo; echo code \$?" >$REAL/bare.out 2>&1 & ssh=$!
sleep 18; screencapture -x $RIG_DESKTOP_SEEN/60-bare-over-ssh.png; agents
sleep 25; echo "after Ctrl+D:"; agents; kill $ssh 2>/dev/null
echo "alternate screen asked for: $(grep -c $'\x1b\[?1049h' $REAL/bare.out)"; tail -c 300 $REAL/bare.out | cat -v
echo "=== bare rig over ssh, its connection cut"
sleep 200 | $RIG_SSH -tt "$term; $go; $REAL/rig" >$REAL/cut.out 2>&1 & ssh=$!
sleep 18; agents; kill -9 $ssh; for s in 2 5 10 15; do sleep $s; echo "$s s more:"; agents; done
exit 0
