//! Hold a local terminal in a separate process with `rig-hold`. The default
//! `plugin` feature adds an interactive terminal viewer for the Rig agent.
//!
//! ```
//! use rig_workspaces::hold::HoldLayout;
//! let layout = HoldLayout::new("/tmp/rig");
//! assert!(layout.socket_path("demo")?.ends_with("hold/term-demo.sock"));
//! # Ok::<(), rig_workspaces::hold::HoldError>(())
//! ```

#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod hold;
#[cfg(feature = "plugin")]
pub mod plugin;

/// Plugin that adds held-terminal workspace viewing and `/workspace` commands.
#[cfg(feature = "plugin")]
#[derive(Default)]
pub struct WorkspacesPlugin;
