#!/usr/bin/env bash
# One checkout, a disposable pair of homes and a headless desktop. Requires
# Playwright Chromium and the desktop dependencies of companion.sh.
set -euo pipefail
: "${GITHUB_ACTIONS:?}" "${GITHUB_WORKSPACE:?}"
export LAB=$(mktemp -d /tmp/c.XXXXXXXX) DRIVER=story
cargo build --locked -p rig-computer-use --features companion-trial --bin rig-companion
cp target/debug/rig-companion "$LAB/"
bash scripts/daemon/build.sh
bash scripts/daemon/companion.sh
