# rig-plugins

Optional Rig plugins for folded tool output, world inspection, HTTP recording and file watches.

Each Cargo feature enables one Rust module. There are no default features.
Use the Rust path in `settings.toml` and `rig plugin enable`.

| Feature and guide | Rust path |
| --- | --- |
| [`fold`](https://github.com/0xPlaygrounds/rig/blob/main/plugins/rig-plugins/fold.md) | `rig_plugins::fold::FoldPlugin` |
| [`inspect`](https://github.com/0xPlaygrounds/rig/blob/main/plugins/rig-plugins/inspect.md) | `rig_plugins::inspect::InspectPlugin` |
| [`traffic`](https://github.com/0xPlaygrounds/rig/blob/main/plugins/rig-plugins/traffic.md) | `rig_plugins::traffic::TrafficPlugin` |
| [`watch`](https://github.com/0xPlaygrounds/rig/blob/main/plugins/rig-plugins/watch.md) | `rig_plugins::watch::WatchPlugin` |

## Adding a plugin

1. In `rig-plugins`, or `rig-issues` for work on tracked issues, gate the module and its optional
   dependencies on a feature named for the module (`_` becomes `-`). For a
   mixed package like `rig-mcp-client`, also update `feature` in
   `crates/rig-cli/src/project.rs`.
2. Register the public type path and package in `built_in_plugins!` in
   `crates/rig-harness-protocol/src/config.rs`. Define the type at that path
   and leave Bevy's `Plugin::name` alone.
3. Enable the feature in `test-support/rig-defaults-test-support`: under
   dependencies for a default plugin or dev-dependencies for an optional one.
   List any new bundle in `EACH_FEATURE` in `xtask/src/verify/checks.rs`.
