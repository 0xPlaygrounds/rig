# rig-plugins

Optional plugins of the [rig coding agent](https://github.com/0xPlaygrounds/rig/tree/main/crates/rig-harness),
one per cargo feature and module, all off by default. A plugin that is off
adds no dependency to the agent's build.

| Feature | Module | Name in `settings.toml` | |
| --- | --- | --- | --- |
| `acp` | `acp` | `rig_acp::AcpPlugin` | [`rig acp`](https://github.com/0xPlaygrounds/rig/tree/main/plugins/rig-plugins/src/acp), for editors that speak the Agent Client Protocol |
| `bridge` | `bridge` | `rig_bridge::BridgePlugin` | [Other agents' CLIs](https://github.com/0xPlaygrounds/rig/tree/main/plugins/rig-plugins/src/bridge) as model providers (Linux and macOS) |
| `devlog` | `devlog` | `rig_devlog::DevlogPlugin` | A [devlog](https://github.com/0xPlaygrounds/rig/tree/main/plugins/rig-plugins/src/devlog) and unfinished work under a Git ref |
| `hidden-desktop-wayland` | `hidden_desktop_wayland` | `rig_hidden_desktop_wayland::HiddenDesktopWaylandPlugin` | A [headless desktop](https://github.com/0xPlaygrounds/rig/tree/main/plugins/rig-plugins/src/hidden_desktop_wayland) for GUI programs (Linux) |
| `inspect` | `inspect` | `rig_inspect::InspectPlugin` | The [`inspect` tool](https://github.com/0xPlaygrounds/rig/tree/main/plugins/rig-plugins/src/inspect), which reads the agent's own world |
| `linear` | `linear` | `rig_linear::LinearPlugin` | A run shown on a [Linear](https://github.com/0xPlaygrounds/rig/tree/main/plugins/rig-plugins/src/linear) issue |
| `mcp-client` | `mcp_client` | `rig_mcp_client::McpPlugin`, `rig_mcp_client::approval::McpApprovalPlugin` | [MCP servers'](https://github.com/0xPlaygrounds/rig/tree/main/plugins/rig-plugins/src/mcp_client) tools |

Turn one on by its settings name, and the next start or `/reload` builds the
agent with its feature:

```sh
rig plugin enable rig_inspect::InspectPlugin
```

An app of your own names the feature and adds the type:

```toml
rig-plugins = { version = "*", features = ["mcp-client"] }
```

```rust
use rig_harness::prelude::*;

App::new().add_plugins(rig_plugins::mcp_client::McpPlugin);
```

## Adding a plugin

1. Write it in `src/<module>.rs`, with its README beside its other files in
   `src/<module>/`.
2. Add a feature of the same name, with `-` for `_`, that names every
   dependency the module uses. Each dependency is `optional`.
3. Declare the module in `src/lib.rs` under that feature, and add the feature
   to the list of its `compile_error!`.
4. Give it a line in `built_in_plugins!` (`crates/rig-harness-protocol/src/config.rs`),
   whose name and branch then stay for good, and list it in `settings_names.txt` beside it.
   When the name is not the type's path, the line says where the type is.
   Leave `Plugin::name` alone: `App::is_plugin_added` would not find the plugin.
5. Add its feature to `test-support/rig-defaults-test-support/Cargo.toml`.

CI builds each feature alone (`guard-each-feature`), checks that a feature
names no dependency its module does not use, and that every built-in plugin
runs under its settings name.
