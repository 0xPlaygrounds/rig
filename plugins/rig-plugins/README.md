# rig-plugins

Optional `rig-harness` plugins for the Rig coding agent, grouped into one crate
behind off-by-default Cargo features so each plugin only compiles its own
dependencies when turned on.

| Feature | Module | Plugin(s) | Settings ID | Guide |
| --- | --- | --- | --- | --- |
| `traffic` | `traffic` | `TrafficPlugin` | `rig_traffic::TrafficPlugin` | [traffic](docs/traffic.md) |
| `fold` | `fold` | `FoldPlugin` | `rig_fold::FoldPlugin` | [fold](docs/fold.md) |
| `watch` | `watch` | `WatchPlugin` | `rig_watch::WatchPlugin` | [watch](docs/watch.md) |
| `inspect` | `inspect` | `InspectPlugin` | `rig_inspect::InspectPlugin` | [inspect](docs/inspect.md) |
| `devlog` | `devlog` | `DevlogPlugin` | `rig_devlog::DevlogPlugin` | [devlog](docs/devlog.md) |
| `linear` | `linear` | `LinearPlugin` | `rig_linear::LinearPlugin` | [linear](docs/linear.md) |
| `acp` | `acp` | `AcpPlugin` | `rig_acp::AcpPlugin` | [acp](docs/acp.md) |
| `mcp-client` | `mcp_client` | `McpPlugin`, `approval::McpApprovalPlugin` | `rig_mcp_client::McpPlugin`, `rig_mcp_client::approval::McpApprovalPlugin` | [mcp-client](docs/mcp-client.md) |
| `bridge` | `bridge` | `BridgePlugin` | `rig_bridge::BridgePlugin` | [bridge](docs/bridge.md) |
| `hidden-desktop-wayland` | `hidden_desktop_wayland` | `HiddenDesktopWaylandPlugin` | `rig_hidden_desktop_wayland::HiddenDesktopWaylandPlugin` | [hidden-desktop-wayland](docs/hidden-desktop-wayland.md) |

## Adding a plugin to `rig-plugins`

1. Add a module under `src/<module>.rs` and gate it in `src/lib.rs` on a new
   off-by-default feature in `Cargo.toml` whose dependencies are all `optional = true`.
2. Register the plugin in `BUILT_IN` (`crates/rig-harness-protocol/src/config.rs`)
   with `package = "rig-plugins"` and `features = &["<feature>"]`.
3. Add any new shared-file exception or feature combination to `xtask/src/verify/`
   if the plugin is native-only or needs a cross-feature check.

MCP server compatibility notes live in [INTEROP.md](INTEROP.md).
