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
