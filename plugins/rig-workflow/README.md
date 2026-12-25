# rig-workflow

Optional Rig plugins for cross-session devlogs and Linear agent sessions.

Each Cargo feature enables one Rust module. There are no default features.
Use the settings name in `settings.toml` and `rig plugin enable`, not the Rust path.

| Feature and guide | Rust path | Settings name |
| --- | --- | --- |
| [`devlog`](devlog.md) | `rig_workflow::devlog::DevlogPlugin` | `rig_devlog::DevlogPlugin` |
| [`linear`](linear.md) | `rig_workflow::linear::LinearPlugin` | `rig_linear::LinearPlugin` |
