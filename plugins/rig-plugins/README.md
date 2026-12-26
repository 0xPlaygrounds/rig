# rig-plugins

Optional Rig plugins for folded tool output, world inspection, HTTP recording and file watches.

Each Cargo feature enables one Rust module. There are no default features.
Use the Rust path in `settings.toml` and `rig plugin enable`.

| Feature and guide | Rust path |
| --- | --- |
| [`fold`](fold.md) | `rig_plugins::fold::FoldPlugin` |
| [`inspect`](inspect.md) | `rig_plugins::inspect::InspectPlugin` |
| [`traffic`](traffic.md) | `rig_plugins::traffic::TrafficPlugin` |
| [`watch`](watch.md) | `rig_plugins::watch::WatchPlugin` |

## Adding a plugin

1. In `rig-plugins` or `rig-workflow`, gate the module and its optional
   dependencies on a feature named for the module (`_` becomes `-`). For a
   mixed package like `rig-mcp-client`, also update `feature` in
   `crates/rig-cli/src/project.rs`.
2. Register the public type path and package in `built_in_plugins!` in
   `crates/rig-harness-protocol/src/config.rs`. Define the type at that path
   and leave Bevy's `Plugin::name` alone.
3. Enable the feature in `test-support/rig-defaults-test-support`: under
   dependencies for a default plugin or dev-dependencies for an optional one.
   Update driver owners in `xtask/src/verify/execute.rs`.
   List any new bundle in `EACH_FEATURE` in `xtask/src/verify/checks.rs`.
