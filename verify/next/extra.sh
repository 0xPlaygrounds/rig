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
if [[ $1 == restart ]]; then
    cat "$v/reexec.rs" >> crates/rig-cli/src/run/tests.rs
    for n in 1 2 3; do
        rc=0
        cargo test --locked -p rig-cli --lib an_unattended_restart >"$e/reexec-$n.log" 2>&1 || rc=$?
        tail -15 "$e/reexec-$n.log"
        [[ $rc == 101 ]] && grep -q 'UNATTENDED LOST' "$e/reexec-$n.log" || exit 1
    done
    exit 0
fi
cat "$v/retry.rs" >>crates/rig-memory/src/dir/tests.rs
python3 - <<'PY'
from pathlib import Path
p=Path('crates/rig-ecs/src/restore/tests.rs')
s=p.read_text(); start=s.index('#[test]\nfn each_call_sharing_an_id'); stop=s.index('\n}',start)+2
body=s[start:stop].replace('each_call_sharing_an_id','first_settled_sharing_an_id').replace('"peek"','"TEMP"').replace('"look"','"peek"').replace('"TEMP"','"look"').replace('"look".to_owned(), false','"look".to_owned(), true').replace('"peek".to_owned(), true','"peek".to_owned(), false').replace('None, Some(ExitStatus::Exited(7))','Some(ExitStatus::Exited(7)), None').replace('"{said}"','"WITNESS j19 {said}"')
p.write_text(s+'\n'+'\n'.join(line for line in body.splitlines() if not line.strip().startswith('//'))+'\n')
PY
for id in j19 j20; do
    if [[ $id == j19 ]]; then filter=first_settled_sharing; else filter=the_only_pending_user; fi
    for trial in control 1 2 3; do
        if [[ $trial == 1 ]]; then git apply "$v/$id.patch"; fi
        rc=0; log=$e/$id-$trial.log
        cargo test --locked -p rig-ecs -p rig-memory --features rig-memory/fs --lib "$filter" >"$log" 2>&1 || rc=$?
        printf '%s\t%s\t%s\n' "$id" "$trial" "$rc" | tee -a "$e/results.tsv"
        tail -17 "$log"
        grep -q '^running 1 test$' "$log"
        if [[ $trial == control ]]; then [[ $rc == 0 ]]; else [[ $rc == 101 ]] && grep -q "WITNESS $id" "$log" || exit 1; fi
    done
    git apply -R "$v/$id.patch"
done
