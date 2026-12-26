#![cfg_attr(docsrs, feature(doc_cfg))]

//! Optional Rig plugins for folded tool output, world inspection, HTTP recording and file watches.
//!
//! Enable each plugin with the Cargo feature of the same name as its module.
//! No plugins are enabled by default.

#[cfg(feature = "fold")]
pub mod fold;

#[cfg(feature = "inspect")]
pub mod inspect;

#[cfg(feature = "traffic")]
pub mod traffic;

#[cfg(feature = "watch")]
pub mod watch;
