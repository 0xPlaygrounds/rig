//! The basic slash commands ([`BasicCommandsPlugin`]): `/help` and `/quit`.
//!
//! Every module holds one group of rig's plugins, each named in
//! `settings.toml` by the path of the module that defines it, its only
//! path: [`prompt`], [`agents_md`], [`skills`], [`models`], [`login`],
//! [`sessions`], [`agent_picker`], [`compaction`], [`telemetry`],
//! [`activity`], [`coding_tools`], [`redact`], [`approval`], [`preview`],
//! [`reload`], [`print`](mod@print), [`budget`], [`subagents`]
//! and [`welcome`]. [`session_picker`] is a service only some plugins add,
//! and [`external_session`] holds the types a plugin shares with an external
//! session front.
//!
//! The feature `basics`, which the default `tui` turns on, builds all of
//! them. [`traffic`] and [`watch`] each have a feature, a settings name and
//! a branch of their own, so either also builds without the rest.

#[cfg(feature = "basics")]
pub mod activity;
#[cfg(feature = "basics")]
pub mod agent_picker;
#[cfg(feature = "basics")]
pub mod agents_md;
#[cfg(feature = "basics")]
pub mod approval;
#[cfg(feature = "basics")]
mod basic_commands;
#[cfg(feature = "basics")]
pub mod budget;
#[cfg(feature = "basics")]
pub mod coding_tools;
#[cfg(feature = "basics")]
pub mod compaction;
#[cfg(feature = "basics")]
pub mod external_session;
#[cfg(feature = "basics")]
pub mod login;
#[cfg(feature = "basics")]
pub mod models;
#[cfg(feature = "basics")]
pub mod preview;
#[cfg(feature = "basics")]
pub mod print;
#[cfg(feature = "basics")]
pub mod prompt;
#[cfg(feature = "basics")]
pub mod redact;
#[cfg(feature = "basics")]
pub mod reload;
#[cfg(feature = "basics")]
pub mod session_picker;
#[cfg(feature = "basics")]
pub mod sessions;
#[cfg(feature = "basics")]
pub mod skills;
#[cfg(feature = "basics")]
pub mod subagents;
#[cfg(feature = "basics")]
pub mod telemetry;
#[cfg(feature = "traffic")]
pub mod traffic;
#[cfg(feature = "watch")]
pub mod watch;
#[cfg(feature = "basics")]
pub mod welcome;

#[cfg(feature = "basics")]
pub use basic_commands::BasicCommandsPlugin;

#[cfg(all(test, feature = "basics"))]
mod test_support;
#[cfg(all(test, feature = "basics"))]
mod tests;
