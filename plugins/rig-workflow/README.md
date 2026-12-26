# rig-workflow

Optional Rig plugins for cross-session devlogs and Linear agent sessions.

Each Cargo feature enables one Rust module. There are no default features.
Use the Rust path in `settings.toml` and `rig plugin enable`.

| Feature and guide | Rust path |
| --- | --- |
| [`devlog`](https://github.com/0xPlaygrounds/rig/blob/main/plugins/rig-workflow/devlog.md) | `rig_workflow::devlog::DevlogPlugin` |
| [`linear`](https://github.com/0xPlaygrounds/rig/blob/main/plugins/rig-workflow/linear.md) | `rig_workflow::linear::LinearPlugin` |

See [Adding a plugin](https://github.com/0xPlaygrounds/rig/blob/main/plugins/rig-plugins/README.md#adding-a-plugin).
