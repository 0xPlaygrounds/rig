set -euo pipefail
v=$PWD/verify/history
export FIXTURE=$v EVIDENCE=$PWD/evidence
mkdir "$EVIDENCE"
cd product
test "$(git rev-parse HEAD)" = "$FREEZE"
echo "$FREEZE" > "$EVIDENCE/product"
export CARGO_INCREMENTAL=1 CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0
export RUSTFLAGS='-Copt-level=0 -Cdebuginfo=0'
cargo build --locked -p rig -p rig-workspaces --no-default-features --features rig/cli --bins
cat "$v/agent.rs" >>crates/rig-harness/src/host/launcher/tests.rs
cargo test --locked -p rig-harness --lib --no-run --message-format=json > "$RUNNER_TEMP/targets"
SCRIPTED_AGENT=$(jq -r 'select(.executable!=null and .target.name=="rig_harness")|.executable' "$RUNNER_TEMP/targets")
test -x "$SCRIPTED_AGENT"
export SCRIPTED_AGENT
if [[ -n ${WINDOWS:-} ]]; then
    cargo build --locked -p rig-computer-use --example life
    cp target/debug/examples/life target/debug/life
fi
