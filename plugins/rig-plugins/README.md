# rig-plugins

Optional `rig-harness` plugins for the Rig coding agent, grouped into one crate
behind off-by-default Cargo features so each plugin only compiles its own
dependencies when turned on.

| Feature | Module | Plugin(s) | Guide |
| --- | --- | --- | --- |
| `traffic` | `traffic` | `rig_plugins::traffic::TrafficPlugin` | [traffic](docs/traffic.md) |
| `fold` | `fold` | `rig_plugins::fold::FoldPlugin` | [fold](docs/fold.md) |
| `watch` | `watch` | `rig_plugins::watch::WatchPlugin` | [watch](docs/watch.md) |
| `inspect` | `inspect` | `rig_plugins::inspect::InspectPlugin` | [inspect](docs/inspect.md) |
| `devlog` | `devlog` | `rig_plugins::devlog::DevlogPlugin` | [devlog](docs/devlog.md) |
| `linear` | `linear` | `rig_plugins::linear::LinearPlugin` | [linear](docs/linear.md) |
| `acp` | `acp` | `rig_plugins::acp::AcpPlugin` | [acp](docs/acp.md) |
| `mcp-client` | `mcp_client` | `rig_plugins::mcp_client::McpPlugin`, `rig_plugins::mcp_client::approval::McpApprovalPlugin` | [mcp-client](docs/mcp-client.md) |
| `bridge` | `bridge` | `rig_plugins::bridge::BridgePlugin` | [bridge](docs/bridge.md) |
| `hidden-desktop-wayland` | `hidden_desktop_wayland` | `rig_plugins::hidden_desktop_wayland::HiddenDesktopWaylandPlugin` | [hidden-desktop-wayland](docs/hidden-desktop-wayland.md) |

## Adding a plugin to `rig-plugins`

1. Add a module under `src/<module>.rs` and gate it in `src/lib.rs` on a new
   off-by-default feature `<feature>` in `Cargo.toml` (matching `<module>` with
   `_` replaced by `-`) whose dependencies are all `optional = true`.
2. Register `rig_plugins::<module>::<Plugin>` with crate `"rig-plugins"` in
   `built_in_plugins!` (`crates/rig-harness-protocol/src/config.rs`).
3. Add any new shared-file exception or feature combination to `xtask/src/verify/`
   if the plugin is native-only or needs a cross-feature check.

MCP server compatibility notes live in [INTEROP.md](INTEROP.md).
