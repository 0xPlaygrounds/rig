#!/usr/bin/env bash
set -euo pipefail
: "${PRODUCT:?}" "${BEFORE:?}" "${LAB:?}" "${RUNNER_TEMP:?}"
export RUSTFLAGS='-Copt-level=0 -Cdebuginfo=0' CARGO_PROFILE_DEV_DEBUG=0
started=$SECONDS
mkdir "$LAB/lookup"
cargo build --manifest-path "$BEFORE/Cargo.toml" --locked -p rig --no-default-features \
  --features cli,rig-cli/isolated-node --bin rig --target-dir "$RUNNER_TEMP/before-target"
cp "$RUNNER_TEMP/before-target/debug/rig" "$LAB/old"
bash scripts/daemon/trial/build.sh "$PRODUCT" "$LAB/package" ink
test "$(cat "$LAB/package/commit")" = "$(git -C "$PRODUCT" rev-parse HEAD)"
tar czf "$LAB/ink.tar.gz" -C "$LAB/package" .
echo "ARM64 build and archive: $((SECONDS-started)) seconds"
swap=$(mktemp -d /tmp/s.XXXXXXXX)
mkdir "$swap/lookup"
ln -s "$LAB/old" "$swap/old"
for machine in thor laptop; do
    mkdir -p -m700 "$LAB/$machine/next" "$swap/$machine/next"
    tar xzf "$LAB/ink.tar.gz" -C "$LAB/$machine/next"
    tar xzf "$LAB/ink.tar.gz" -C "$swap/$machine/next"
done
LAB="$swap" python3 -u scripts/daemon/trial/thor.py swap &
swap_pid=$!
result=0
DRIVER=trial/thor bash "$PRODUCT/scripts/daemon/companion.sh" || result=1
wait "$swap_pid" || result=1
exit "$result"
