#![cfg_attr(docsrs, feature(doc_cfg))]

//! Optional Rig plugins for cross-session devlogs and Linear agent sessions.
//!
//! Enable each plugin with the Cargo feature of the same name as its module.
//! No plugins are enabled by default.

#[cfg(feature = "devlog")]
pub mod devlog;

#[cfg(feature = "linear")]
pub mod linear;
