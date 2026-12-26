# rig-workflow

Optional Rig plugins for cross-session devlogs and Linear agent sessions.

Each Cargo feature enables one Rust module. There are no default features.
Use the Rust path in `settings.toml` and `rig plugin enable`.

| Feature and guide | Rust path |
| --- | --- |
| [`devlog`](devlog.md) | `rig_workflow::devlog::DevlogPlugin` |
| [`linear`](linear.md) | `rig_workflow::linear::LinearPlugin` |

See [Adding a plugin](../rig-plugins/README.md#adding-a-plugin).
