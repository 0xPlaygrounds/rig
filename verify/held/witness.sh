# CI only. Pair a new assertion on the frozen tree with the same assertion under one fault.
set -euo pipefail
v=$PWD/verify/held
e=$PWD/evidence
mkdir "$e"
cd product
sha=c5a657f94d728e632227f5876b3fb3faab4f969a
test "$(git rev-parse HEAD)" = "$sha"
export CARGO_INCREMENTAL=1 CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0
export RUSTFLAGS='-Copt-level=0 -Cdebuginfo=0'
printf '%s\t%s\n' "$sha" "$1" > "$e/plan"
case $1 in
    sessions)
        cat "$v/../a/candidates/run.rs" "$v/reload.rs" >>crates/rig-cli/src/run/tests.rs
        ;;
    *)
        cargo build --locked -p rig -p rig-workspaces --no-default-features --features rig/cli --bins
        ;;
esac
observe() {
    local trial=$1 rc=0 log=$e/$id-$1.log
    if [[ -n $filter ]]; then
        timeout -k 10s 15m cargo test --locked -p rig-cli --lib "$filter" >"$log" 2>&1 || rc=$?
        if ! grep -q '^running 1 test$' "$log"; then tail -30 "$log"; return 1; fi
    else
        timeout -k 5s 35s python3 -u "$v/views.py" "$id" >"$log" 2>&1 || rc=$?
    fi
    printf '%s\t%s\t%s\n' "$id" "$trial" "$rc" | tee -a "$e/results.tsv"
    tail -10 "$log"
    if [[ $trial == control ]]; then
        [[ $rc == 0 ]]
    elif [[ -z $filter ]]; then
        [[ $rc == 1 ]] && grep -q "^AssertionError: WITNESS $id " "$log"
    elif [[ $id == hB1 ]]; then
        [[ $rc == 101 ]] && grep -q 'hold_existing.*is_none' "$log"
    else
        [[ $rc == 101 ]] && grep -q "WITNESS $id" "$log"
    fi
}
bad=0
build() {
    cargo build --locked -p rig -p rig-workspaces --no-default-features --features rig/cli --bins
}
while read -r group id filter; do
    [[ $group == "$1" ]] || continue
    if [[ $id == alias ]]; then
        for i in 1 2 3; do observe "$i" || bad=1; done
        continue
    fi
    if [[ -z $filter ]]; then build; fi
    if ! observe control; then bad=1; continue; fi
    git apply "$v/$id.patch"
    if [[ -z $filter ]]; then build; fi
    for i in 1 2 3; do observe "$i" || bad=1; done
    git apply -R "$v/$id.patch"
done < "$v/witnesses.tsv"
exit "$bad"
