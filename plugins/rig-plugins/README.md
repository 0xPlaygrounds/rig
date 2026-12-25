# rig-plugins

Optional Rig plugins for folded tool output, world inspection, HTTP recording and file watches.

Each Cargo feature enables one Rust module. There are no default features.
Use the settings name in `settings.toml` and `rig plugin enable`, not the Rust path.

| Feature and guide | Rust path | Settings name |
| --- | --- | --- |
| [`fold`](fold.md) | `rig_plugins::fold::FoldPlugin` | `rig_fold::FoldPlugin` |
| [`inspect`](inspect.md) | `rig_plugins::inspect::InspectPlugin` | `rig_inspect::InspectPlugin` |
| [`traffic`](traffic.md) | `rig_plugins::traffic::TrafficPlugin` | `rig_traffic::TrafficPlugin` |
| [`watch`](watch.md) | `rig_plugins::watch::WatchPlugin` | `rig_watch::WatchPlugin` |
