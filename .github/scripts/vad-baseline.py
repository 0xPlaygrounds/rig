#!/usr/bin/env python3
"""Constrain only the rig-vad RC2 baseline until the next version is published."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tomllib


def main(args):
    cargo_home = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo"))
    checker = cargo_home / "bin" / "cargo-semver-checks"
    if "--baseline-root" not in args or "rig-vad" not in args:
        os.execv(checker, [checker, *args])

    index = args.index("--baseline-root") + 1
    manifest = Path(args[index])
    package = tomllib.loads(manifest.read_text())["package"]
    if (package["name"], package["version"]) != ("rig-vad", "0.48.0-rc.2"):
        os.execv(checker, [checker, *args])

    # The checker resolves a fresh consumer graph, ignoring the packaged lockfile.
    with tempfile.TemporaryDirectory() as tmp:
        copy = shutil.copytree(manifest.parent, Path(tmp) / "rig-vad") / "Cargo.toml"
        with copy.open("a") as out:
            out.write('''
[target.'cfg(not(target_family = "wasm"))'.dependencies.ort-sys]
version = "=2.0.0-rc.9"
default-features = false
''')
        args[index] = str(copy)
        return subprocess.run([checker, *args]).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
