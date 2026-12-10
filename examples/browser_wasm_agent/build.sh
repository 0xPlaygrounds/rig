#!/bin/sh
set -eu
case ${CARGO_TARGET_DIR:-} in
    /*|'') ;;
    *) export CARGO_TARGET_DIR="$(pwd)/$CARGO_TARGET_DIR" ;;
esac
cd "$(dirname "$0")"

if command -v wasm-pack >/dev/null 2>&1; then
    wasm-pack build --target web --out-dir www/pkg -- --locked
else
    if ! command -v wasm-bindgen >/dev/null 2>&1; then
        echo 'Install wasm-pack or the wasm-bindgen CLI matching Cargo.lock.' >&2
        exit 1
    fi
    target_dir=${CARGO_TARGET_DIR:-../../target}
    CARGO_TARGET_DIR="$target_dir" cargo build --locked --target wasm32-unknown-unknown
    wasm-bindgen --target web --out-dir www/pkg \
        "$target_dir/wasm32-unknown-unknown/debug/browser_wasm_agent.wasm"
fi
