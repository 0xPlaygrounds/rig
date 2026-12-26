//! rig's optional plugins, one per feature and module. None is on by
//! default, and one that is off adds no dependency. The agent's launcher
//! turns on the features of the plugins `settings.toml` enables, where each
//! has a name of its own, such as `rig_mcp_client::McpPlugin`; the README
//! lists them.
//!
//! ```no_run
//! # #[cfg(feature = "mcp-client")] {
//! use rig_harness::prelude::*;
//!
//! App::new().add_plugins(rig_plugins::mcp_client::McpPlugin);
//! # }
//! ```

#[cfg(all(
    target_family = "wasm",
    any(
        feature = "acp",
        feature = "bridge",
        feature = "devlog",
        feature = "hidden-desktop-wayland",
        feature = "inspect",
        feature = "linear",
        feature = "mcp-client",
    )
))]
compile_error!("rig-plugins are parts of the rig agent, a program: they need a native target");

#[cfg(all(feature = "acp", not(target_family = "wasm")))]
pub mod acp;
#[cfg(all(feature = "bridge", not(target_family = "wasm")))]
pub mod bridge;
#[cfg(all(feature = "devlog", not(target_family = "wasm")))]
pub mod devlog;
#[cfg(all(feature = "hidden-desktop-wayland", not(target_family = "wasm")))]
pub mod hidden_desktop_wayland;
#[cfg(all(feature = "inspect", not(target_family = "wasm")))]
pub mod inspect;
#[cfg(all(feature = "linear", not(target_family = "wasm")))]
pub mod linear;
#[cfg(all(feature = "mcp-client", not(target_family = "wasm")))]
pub mod mcp_client;
