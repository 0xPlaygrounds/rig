#!/usr/bin/env bash
# Compare a checkout with the same source distributed without Git metadata.
set -euo pipefail
: "${GITHUB_ACTIONS:?}"
export LAB=$(mktemp -d /tmp/v.XXXXXXXX)
mkdir "$LAB/src"
git archive HEAD | tar -x -C "$LAB/src"
args=(--locked -p rig --no-default-features --features cli,rig-cli/isolated-node --bin rig)
cargo build "${args[@]}" --target-dir "$LAB/checkout-target"
cp "$LAB/checkout-target/debug/rig" "$LAB/checkout"
cargo build --manifest-path "$LAB/src/Cargo.toml" "${args[@]}" --target-dir "$LAB/release-target"
cp "$LAB/release-target/debug/rig" "$LAB/release"
timeout 100 python3 -u scripts/daemon/versions.py
