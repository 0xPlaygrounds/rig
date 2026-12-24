//! Checks the fakes of `rig-live-fakes` against the real live voice providers.
//!
//! One application plays the same short calls with a fake and with its provider,
//! through Rig's own machines, and [`compare`] tells where the two differ.

pub mod call;
pub mod compare;
pub mod known;
pub mod plants;
pub mod providers;
pub mod show;
pub mod versions;
