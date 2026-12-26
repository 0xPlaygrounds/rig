# rig-plugins

Optional `rig-harness` plugins for the Rig coding agent, grouped into one crate
behind off-by-default Cargo features so each plugin only compiles its own
dependencies when turned on.

| Feature | Module | Plugin(s) | Settings ID |
| --- | --- | --- | --- |
| `traffic` | `traffic` | `TrafficPlugin` | `rig_traffic::TrafficPlugin` |
| `fold` | `fold` | `FoldPlugin` | `rig_fold::FoldPlugin` |
| `watch` | `watch` | `WatchPlugin` | `rig_watch::WatchPlugin` |
| `inspect` | `inspect` | `InspectPlugin` | `rig_inspect::InspectPlugin` |
| `devlog` | `devlog` | `DevlogPlugin` | `rig_devlog::DevlogPlugin` |
| `linear` | `linear` | `LinearPlugin` | `rig_linear::LinearPlugin` |
| `acp` | `acp` | `AcpPlugin` | `rig_acp::AcpPlugin` |
| `mcp-client` | `mcp_client` | `McpPlugin`, `approval::McpApprovalPlugin` | `rig_mcp_client::McpPlugin`, `rig_mcp_client::approval::McpApprovalPlugin` |
| `bridge` | `bridge` | `BridgePlugin` | `rig_bridge::BridgePlugin` |
| `hidden-desktop-wayland` | `hidden_desktop_wayland` | `HiddenDesktopWaylandPlugin` | `rig_hidden_desktop_wayland::HiddenDesktopWaylandPlugin` |

## Adding a plugin to `rig-plugins`

1. Add a module under `src/<module>.rs` and gate it in `src/lib.rs` on a new
   off-by-default feature in `Cargo.toml` whose dependencies are all `optional = true`.
2. Register the plugin in `BUILT_IN` (`crates/rig-harness-protocol/src/config.rs`)
   with `package = "rig-plugins"` and `features = &["<feature>"]`.
3. Add any new shared-file exception or feature combination to `xtask/src/verify/`
   if the plugin is native-only or needs a cross-feature check.

MCP server compatibility notes live in [INTEROP.md](INTEROP.md).
