set -euo pipefail
area=$1
v=$PWD/verify/last
e=$PWD/evidence
mkdir "$e"
cd product
sha=ef7f61408b3506c41577b38cc027df584cd1a809
test "$(git rev-parse HEAD)" = "$sha"
printf '%s\t%s\n' "$sha" "$area" > "$e/plan"
awk -F'\t' -v s="$area" '$1~/^W(17|23|24|25)$/ && NR%2==s' "$v/draw.tsv" > "$e/order"
export CARGO_INCREMENTAL=1 CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0
export RUSTFLAGS='-Copt-level=0 -Cdebuginfo=0'
command -v tmux || sudo apt-get install -y tmux
export LAB=$(mktemp -d /tmp/h.XXXXXXXX)
mkdir "$LAB/cargo" "$LAB/rig"
ln -s "${CARGO_HOME:-$HOME/.cargo}/registry" "$LAB/cargo/registry"
real() {
    cargo build --locked -p rig -p rig-workspaces --no-default-features --features rig/cli --bins || return $?
    mkdir "$LAB/bin" "$LAB/work"
    cp target/debug/{rig,rig-hold} "$LAB/bin/"
    local r=0
    timeout -k 10s 16m env -i PATH="$LAB/bin:$PATH" HOME="$LAB" RIG_HOME="$LAB/rig" RIG_SOURCE="$PWD" \
      TERM=tmux-256color LANG=C.UTF-8 RUSTUP_HOME="${RUSTUP_HOME:-$HOME/.rustup}" CARGO_HOME="$LAB/cargo" \
      CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_OPT_LEVEL=0 RUSTFLAGS="$RUSTFLAGS" \
      CARGO_INCREMENTAL=0 python3 -u scripts/held.py || r=$?
    python3 "$v/../held/clean.py"
    return "$r"
}
observe() {
    local name=$1 pass rc log t
    shift
    for pass in 1 2 3; do
        rc=0; log=$e/$fault-$name-$pass.log; t=$SECONDS
        "$@" >"$log" 2>&1 || rc=$?
        printf '%s\t%s\t%s\t%s\t%s\n' "$fault" "$name" "$pass" "$rc" "$((SECONDS-t))" | tee -a "$e/results.tsv"
        if ((rc)); then
            failed=1
            grep -E 'FAIL|^error|panicked at|Error:|Timeout|Summary' "$log" | tail -20 || tail -10 "$log"
            if grep -q 'could not compile' "$log"; then break; fi
        elif ((pass==1)); then break; fi
    done
}
suite() {
    failed=0
    local test=(cargo nextest run --locked --no-fail-fast --retries 0)
    observe holder "${test[@]}" -p rig-workspaces --no-default-features
    observe cli "${test[@]}" -p rig-cli -p rig-harness-protocol --lib
    observe harness "${test[@]}" -p rig-harness --lib host::launcher::tests
    observe tui "${test[@]}" -p rig-tui --lib
    observe voice cargo test --manifest-path plugins/rig-voice/Cargo.toml --lib
    observe isolation isolation
    observe real real
    observe window windows window-holder.py
    observe windowfox env FOX=1 bash -c 'timeout -k 5s 6m python3 -u scripts/window-holder.py'
    observe life env CYCLES=3 bash -c 'timeout -k 5s 6m python3 -u scripts/window-life.py'
}
isolation() {
    cargo build --locked -p rig -p rig-workspaces --no-default-features --features rig/cli --bins || return $?
    timeout -k 5s 3m python3 -u scripts/held_isolation.py
}
windows() {
    cargo build --locked -p rig --no-default-features --features cli --bin rig && cargo build --locked -p rig-computer-use --example life || return $?
    timeout -k 5s 6m python3 -u "scripts/$1"
}
source "$v/../history/sway.sh"
fault=baseline
suite </dev/null
awk '$4!=0 {bad=1} END {exit bad}' "$e/results.tsv"
while IFS=$'\t' read -r fault file harm; do
    echo "::group::$fault $harm"
    git apply "$v/$fault.patch"
    suite </dev/null
    git apply -R "$v/$fault.patch"
    git diff --exit-code
    echo '::endgroup::'
done < "$e/order"
