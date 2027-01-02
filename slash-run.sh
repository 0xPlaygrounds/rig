export PLAYWRIGHT_BROWSERS_PATH=/opt/browsers XDG_RUNTIME_DIR=$(mktemp -d)
py=/opt/py/bin/python
export LAB=$(mktemp -d /tmp/c.XXXXXXXX)
bash scripts/daemon/build.sh > b.log 2>&1; r=$?; echo build $r; [ $r = 0 ] || { tail -30 b.log; exit 1; }
cp -a $LAB /tmp/fresh
t() { export LAB=$(mktemp -d /tmp/c.XXXXXXXX); cp -a /tmp/fresh/. $LAB/
env "$@" timeout 1200 $py -u scripts/daemon/crash.py > c.log 2>&1; echo "== $* $?"; grep -E '^letters|^PASS|Error|^NO LINE' c.log | cut -c1-1500; grep -cE '^[0-9]+: of' c.log; grep -E '^[0-9]+: of' c.log | awk '{print $9}' | sort -n | tail -3 | xargs; pkill -9 chrome; pkill -9 rig; sleep 1; }
t PACE=.12 ROUNDS=60
t PACE=.06 LONG=20000 ROUNDS=40
t PACE=.06 LONG=100000 ROUNDS=40
