# CI only. The fault ID identifies the deterministic intervention; replay each failure twice.
set -euo pipefail
area=$1
export RUSTFLAGS='' CARGO_PROFILE_TEST_DEBUG=0 CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=1
mkdir -p evidence
sudo apt-get install -y --no-install-recommends strace xvfb xauth python3-xlib
cp Cargo.lock plugins/rig-voice/Cargo.lock
seed=202701010048
printf 'seed=%s sha=%s area=%s\n' "$seed" "$GITHUB_SHA" "$area" | tee evidence/plan
python3 - "$seed" > evidence/stage1.tsv <<'PYTHON'
import random, sys
from pathlib import Path
rows = Path('verify/a/stage1.tsv').read_text().splitlines()
random.Random(int(sys.argv[1])).shuffle(rows)
print(*rows, sep='\n')
PYTHON
cat evidence/stage1.tsv
# Do not treat compiler failures, timeouts or even a red test as a kill without reading it.
observe() {
    local name=$1 pass rc log start
    shift
    for pass in 1 2 3; do
        log=evidence/$fault-$name-$pass.log
        start=$SECONDS
        rc=0
        timeout -k 20s 30m "$@" >"$log" 2>&1 || rc=$?
        printf '%s\t%s\t%s\t%s\t%s\n' "$fault" "$name" "$pass" "$rc" "$((SECONDS-start))" | tee -a evidence/results.tsv
        if ((rc != 0)); then
            grep -E 'FAILED|^error|panicked at|^WRONG' "$log" | tail -30 || tail -15 "$log"
            if grep -q 'could not compile' "$log"; then break; fi
        elif ((pass == 1)); then
            break
        fi
    done
}
node_suite() {
    observe nodes cargo test --locked --no-fail-fast -p rig-nodes -p rig-node --features rig-nodes/pairing --lib --tests -- --test-threads=1
}
web_suite() {
    observe page bash -c 'cd plugins/rig-node/web && node run.js'
    observe browser xvfb-run -a -s '-screen 0 1100x900x24' cargo test --locked --no-fail-fast -p rig-node --lib -- --ignored --test-threads=1
}
core_suite() {
    observe core cargo test --locked --no-fail-fast -p rig-memory -p rig-ecs -p rig-harness --features rig-memory/fs --lib --tests
}
voice_suite() {
    observe voice cargo test --manifest-path plugins/rig-voice/Cargo.toml --target-dir target/voice --lib --tests --no-fail-fast
}
cli_suite() {
    observe cli cargo test --locked --no-fail-fast -p rig-cli --lib --tests
}
suite() {
    case "$1" in
        baseline) node_suite; web_suite; core_suite; voice_suite; cli_suite ;;
        plugins/rig-voice/*) voice_suite ;;
        crates/rig-cli/*) cli_suite ;;
        crates/rig-memory/*|crates/rig-ecs/*) core_suite; node_suite; web_suite ;;
        plugins/rig-node/web/*|plugins/rig-node/src/tab.rs) web_suite; node_suite ;;
        *) node_suite ;;
    esac
}
fault=baseline
if [[ $area == baseline ]]; then
    suite baseline
else
    # Warm only the suites needed on this runner with the unmodified tree.
    node_suite
    case "$area" in
        b) core_suite; web_suite ;;
        d) web_suite ;;
        e) voice_suite ;;
        f) cli_suite ;;
    esac
fi
awk -F '\t' '$4 != 0 {bad=1} END {exit bad}' evidence/results.tsv
if [[ $area == baseline ]]; then exit 0; fi
while IFS=$'\t' read -r fault severity file harm; do
    [[ $fault == "$area"* ]] || continue
    echo "::group::$fault $severity $harm"
    git apply "verify/a/$fault.patch"
    git diff --exit-code --quiet -- "$file" && exit 1
    suite "$file" </dev/null
    git apply -R "verify/a/$fault.patch"
    git diff --exit-code
    echo '::endgroup::'
done < evidence/stage1.tsv
