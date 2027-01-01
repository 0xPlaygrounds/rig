set -euo pipefail
area=$1
v=$PWD/verify/held
e=$PWD/evidence
mkdir "$e"
cd product
sha=c5a657f94d728e632227f5876b3fb3faab4f969a
test "$(git rev-parse HEAD)" = "$sha"
seed=202701014845
printf '%s\t%s\t%s\n' "$sha" "$seed" "$area" > "$e/plan"
python3 - "$seed" "$v/first.tsv" > "$e/order" <<'PY'
import sys,random
rows=open(sys.argv[2]).read().splitlines()
random.Random(int(sys.argv[1])).shuffle(rows)
print(*rows,sep='\n')
PY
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
    python3 "$v/clean.py"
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
    case "$1" in
        plugins/rig-workspaces/*) observe holder "${test[@]}" -p rig-workspaces --no-default-features ;;
        crates/rig-cli/*|crates/rig-harness-protocol/*) observe cli "${test[@]}" -p rig-cli -p rig-harness-protocol --lib ;;
        crates/rig-ecs/*|crates/rig-memory/*) observe core "${test[@]}" -p rig-memory -p rig-ecs -p rig-harness --features rig-memory/fs --lib --tests ;;
        plugins/rig-tui/*) observe tui "${test[@]}" -p rig-tui --lib ;;
    esac
}
fault=baseline
if [[ $area == stale ]]; then
    suite plugins/rig-workspaces/
    awk '$4!=0 {bad=1} END {exit bad}' "$e/results.tsv"
    fault=hA4
    git apply "$v/$fault.patch"
    suite plugins/rig-workspaces/
    exit 0
fi
if [[ $area == more* ]]; then
    observe real real
    awk '$4!=0 {bad=1} END {exit bad}' "$e/results.tsv"
    while IFS=$'\t' read -r fault rest; do
        case "$area-$fault" in
            moreB-hB1|moreB-hB5|moreD-hD4|moreE-hE1|moreE-hE2|moreStop-hE4|moreStop-hE7R) ;;
            *) continue ;;
        esac
        git apply "$v/$fault.patch"
        observe real real </dev/null
        git apply -R "$v/$fault.patch"
        git diff --exit-code
    done < "$e/order"
    exit 0
fi
awk -v a="h$area" 'index($1,a)==1 {print $3}' "$e/order" | cut -d/ -f1-2 | sort -u | while read -r crate; do
    suite "$crate/"
done
observe real real
awk '$4!=0 {bad=1} END {exit bad}' "$e/results.tsv"
while IFS=$'\t' read -r fault severity file harm; do
    [[ $fault == h"$area"* ]] || continue
    echo "::group::$fault $severity $harm"
    git apply "$v/$fault.patch"
    suite "$file" </dev/null
    if ((failed==0)); then observe real real </dev/null; fi
    git apply -R "$v/$fault.patch"
    git diff --exit-code
    echo '::endgroup::'
done < "$e/order"
