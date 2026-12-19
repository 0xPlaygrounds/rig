#!/usr/bin/env bash
# Install outside Cargo's bin directory: a later installer can put that
# directory first on PATH and silently bypass the RC2 baseline fix.
set -euo pipefail

tools="$RUNNER_TEMP/release-tools"
mkdir "$tools"
fetch() {
    curl --fail --silent --show-error --location --retry 3 "$1" -o "$tools/archive"
    echo "$2  $tools/archive" | sha256sum --check
    tar -xzf "$tools/archive" -C "$tools" "$3"
}

fetch https://github.com/release-plz/release-plz/releases/download/release-plz-v0.5.0/release-plz-x86_64-unknown-linux-gnu.tar.gz \
    bcd43702c5372010c6c172d2149e8252f09822ac07a74bf0808919aa04128003 release-plz
fetch https://github.com/obi1kenobi/cargo-semver-checks/releases/download/v0.52.0/cargo-semver-checks-x86_64-unknown-linux-gnu.tar.gz \
    3240d156a489369b42e17dddced9cb4bb3e976dc4a84ab1d93e46e47115e0e4b cargo-semver-checks

# Remove the wrapper and this comparison once RC2 is no longer the baseline.
mv "$tools/cargo-semver-checks" "$tools/cargo-semver-checks-real"
install -m755 .github/scripts/vad-baseline.py "$tools/cargo-semver-checks"
export PATH="$tools:$PATH"
release-plz --version
cargo-semver-checks --version

# Exercise the same check-release invocation as release-plz. Exit 100 is a
# semver finding for release-plz to handle, not a failed rustdoc build.
fetch https://static.crates.io/crates/rig-vad/rig-vad-0.48.0-rc.2.crate \
    746c671f8f66fbce2fc8161956dca0474dc9e836b5321639146be88c46694a55 rig-vad-0.48.0-rc.2
cargo-semver-checks semver-checks check-release --color never --release-type minor \
    --manifest-path "$PWD/crates/rig-vad/Cargo.toml" --package rig-vad \
    --baseline-root "$tools/rig-vad-0.48.0-rc.2/Cargo.toml" || [[ $? == 100 ]]
