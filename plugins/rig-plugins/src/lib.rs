//! Optional `rig-harness` plugins for the Rig coding agent, each behind a
//! Cargo feature so disabling a plugin omits its dependencies.
//!
//! Features:
//!
//! - `traffic`: provider HTTP traffic recording (`traffic::TrafficPlugin`)
//! - `fold`: folded tool output in the terminal view (`fold::FoldPlugin`)
//! - `watch`: file-change wake tool (`watch::WatchPlugin`)
//! - `inspect`: in-process Bevy Remote world inspection (`inspect::InspectPlugin`)
//! - `devlog`: cross-session devlog and WIP persistence (`devlog::DevlogPlugin`)
//! - `linear`: Linear agent session mirroring (`linear::LinearPlugin`)
//! - `acp`: Agent Client Protocol stdio front (`acp::AcpPlugin`)
//! - `mcp-client`: MCP server tools and approvals (`mcp_client::McpPlugin`, `mcp_client::approval::McpApprovalPlugin`)
//! - `bridge`: external coding agent CLIs as model providers (`bridge::BridgePlugin`)
//! - `hidden-desktop-wayland`: isolated headless Wayland desktop tools on Linux (`hidden_desktop_wayland::HiddenDesktopWaylandPlugin`)

#[cfg(all(
    any(
        feature = "acp",
        feature = "bridge",
        feature = "mcp-client",
        all(feature = "hidden-desktop-wayland", target_os = "linux"),
    ),
    not(target_family = "wasm")
))]
mod shared;

#[cfg(all(feature = "acp", not(target_family = "wasm")))]
pub mod acp;

#[cfg(all(target_family = "wasm", feature = "acp"))]
compile_error!("rig-plugins' `acp` feature runs sessions as processes: it needs a native target");

#[cfg(all(feature = "bridge", not(target_family = "wasm")))]
pub mod bridge;

#[cfg(all(target_family = "wasm", feature = "bridge"))]
compile_error!(
    "rig-plugins' `bridge` feature runs other agents' programs: it needs a native target"
);

#[cfg(all(feature = "devlog", not(target_family = "wasm")))]
pub mod devlog;

#[cfg(all(feature = "fold", not(target_family = "wasm")))]
pub mod fold;

#[cfg(all(feature = "hidden-desktop-wayland", not(target_family = "wasm")))]
pub mod hidden_desktop_wayland;

#[cfg(all(feature = "inspect", not(target_family = "wasm")))]
pub mod inspect;

#[cfg(all(feature = "linear", not(target_family = "wasm")))]
pub mod linear;

#[cfg(all(
    any(feature = "acp", feature = "mcp-client"),
    not(target_family = "wasm")
))]
pub mod mcp_client;

#[cfg(all(target_family = "wasm", feature = "mcp-client", not(feature = "acp")))]
compile_error!("rig-plugins' `mcp-client` feature runs MCP servers: it needs a native target");

#[cfg(all(feature = "traffic", not(target_family = "wasm")))]
pub mod traffic;

#[cfg(all(feature = "watch", not(target_family = "wasm")))]
pub mod watch;
