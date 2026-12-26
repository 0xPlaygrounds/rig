#!/bin/bash
# The launcher over SSH, with someone at the screen.
REAL=$RUNNER_TEMP/real; . $REAL/env
echo "=== rig --window over ssh"; $RIG_SSH -tt ". $REAL/env; cd $REAL/project; $REAL/rig --window; echo code \$?" </dev/null 2>&1 | head -20
echo "=== bare rig over ssh"
( sleep 25; printf '\x04' ) | $RIG_SSH -tt "export TERM=xterm-256color; stty rows 40 cols 120; . $REAL/env; cd $REAL/project; $REAL/rig; echo; echo code \$?" >$REAL/bare.out 2>&1 &
sleep 15; mkdir -p $RIG_DESKTOP_SEEN; screencapture -x $RIG_DESKTOP_SEEN/60-bare-over-ssh.png
ps -axo pid,ppid,command | grep "$REAL/home/bin" | grep -v grep
wait; echo "alternate screen asked for: $(grep -c $'\x1b\[?1049h' $REAL/bare.out)"; tail -c 200 $REAL/bare.out | cat -v
exit 0
