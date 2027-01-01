set -euo pipefail
v=$PWD/verify/next
e=$PWD/evidence
mkdir "$e"
cd product
sha=d9efdc286c8981c91ffd7961ee8406a489d5c71c
test "$(git rev-parse HEAD)" = "$sha"
export CARGO_INCREMENTAL=1 CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0
export RUSTFLAGS='-Copt-level=0 -Cdebuginfo=0'
printf '%s\t%s\n' "$sha" "$1" > "$e/plan"
case $1 in
    session) cat "$v/sessions.rs" >>crates/rig-cli/src/run/tests.rs ;;
esac
observe() {
    local trial=$1 rc=0 log=$e/$id-$1.log
    if [[ -n $filter ]]; then
        timeout -k 10s 15m cargo test --locked -p rig-cli --lib "$filter" >"$log" 2>&1 || rc=$?
        if ! grep -q '^running 1 test$' "$log"; then tail -30 "$log"; return 1; fi
    else
        timeout -k 5s 35s python3 -u "$v/probe.py" "$id" >"$log" 2>&1 || rc=$?
    fi
    printf '%s\t%s\t%s\n' "$id" "$trial" "$rc" | tee -a "$e/results.tsv"
    tail -10 "$log"
    if [[ $trial == control ]]; then
        [[ $rc == 0 ]]
    elif [[ -z $filter ]]; then
        [[ $rc == 1 ]] && grep -q "^AssertionError: $id " "$log"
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
    if [[ $id == kC3 ]]; then
        # Force the old owner to finish before the launch process enters show().
        python3 - <<'PY'
from pathlib import Path
p=Path('crates/rig-cli/src/node.rs')
s=p.read_text()
pos=s.index('    eprintln!',s.index('fn show('))
p.write_text(s[:pos]+'''    let root=layout.rig_home();
    std::fs::write(root.join("paused"), b"")?;
    while !root.join("release").exists() { std::thread::sleep(Duration::from_millis(10)); }
'''+s[pos:])
PY
    fi
    if [[ -z $filter ]]; then build; fi
    if ! observe control; then bad=1; continue; fi
    git apply "$v/$id.patch"
    if [[ -z $filter ]]; then build; fi
    for i in 1 2 3; do observe "$i" || bad=1; done
    git apply -R "$v/$id.patch"
done < "$v/pairs.tsv"
exit "$bad"
