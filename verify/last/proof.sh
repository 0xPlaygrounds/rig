set -euo pipefail
v=$PWD/verify/last; export EVIDENCE=$PWD/evidence; mkdir "$EVIDENCE"; cd product
test "$(git rev-parse HEAD)" = ef7f61408b3506c41577b38cc027df584cd1a809
export CARGO_INCREMENTAL=1 CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 RUSTFLAGS='-Copt-level=0 -Cdebuginfo=0'
cat "$v/detach.rs" >>plugins/rig-workspaces/src/hold/detach/tests.rs
cat "$v/resume.rs" >>plugins/rig-voice/src/plugin/tests.rs
python3 "$v/presence.py"
source "$v/../history/sway.sh"
build() { cargo build --locked -p rig -p rig-workspaces --no-default-features --features rig/cli --bins && cargo build --locked -p rig-computer-use --example life; }
for k in T2 T5 W7 W25 T14 W17; do
    for trial in control 1 2 3; do
        if [[ $trial == 1 ]]; then git apply "$v/$k.patch"; fi
        rc=0; log=$EVIDENCE/$k-$trial.log
        case $k in
            T14) cargo test --locked -p rig-workspaces --no-default-features --lib a_key_cut_off >"$log" 2>&1 || rc=$? ;;
            W17) cargo test --manifest-path plugins/rig-voice/Cargo.toml --lib a_resumed_session >"$log" 2>&1 || rc=$? ;;
            *) if [[ $trial == control || $trial == 1 ]]; then build >"$EVIDENCE/$k-build-$trial.log" 2>&1; fi
               timeout -k 5s 90s python3 -u "$v/proof.py" "$k" >"$log" 2>&1 || rc=$? ;;
        esac
        printf '%s\t%s\t%s\n' "$k" "$trial" "$rc" | tee -a "$EVIDENCE/results.tsv"
        tail -4 "$log"
    done
    git apply -R "$v/$k.patch"
done
