# rig-linear

Optional Rig plugins for cross-session devlogs and Linear agent sessions.

Each Cargo feature enables one Rust module. There are no default features.
Use the Rust path in `settings.toml` and `rig plugin enable`.

| Feature and guide | Rust path |
| --- | --- |
| [`devlog`](https://github.com/0xPlaygrounds/rig/blob/main/plugins/rig-linear/devlog.md) | `rig_linear::devlog::DevlogPlugin` |
| [`linear`](https://github.com/0xPlaygrounds/rig/blob/main/plugins/rig-linear/linear.md) | `rig_linear::linear::LinearPlugin` |

See [Adding a plugin](https://github.com/0xPlaygrounds/rig/blob/main/plugins/rig-plugins/README.md#adding-a-plugin).
