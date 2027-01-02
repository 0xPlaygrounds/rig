# Rig's Chromium window

`rig-window-cef` opens the local node page in a desktop window. It runs
outside the Cargo workspace so installing Rig does not download Chromium.
The browser page itself needs no CEF build. Run `rig node open` to use it.

For a Linux package, seed this standalone build from the workspace lockfile
and resolve its CEF dependencies once. From the repository root:

```sh
cp Cargo.lock window/cef/Cargo.lock
cargo metadata --manifest-path window/cef/Cargo.toml --format-version 1 >/dev/null
cargo build --release --locked --manifest-path window/cef/Cargo.toml --target-dir target/cef
sh window/cef/pack.sh target/cef/release target/window
```

The default build does not expose the inspection interface. Use the `inspect`
feature only in isolated test builds.
