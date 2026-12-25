//! Process-local run counters.
//!
//! ```
//! use rig_core::id::RunId;
//!
//! let a = RunId::new();
//! let b = RunId::new();
//! assert_ne!(a, b);
//! ```

use serde::{Deserialize, Serialize};
use std::{
    fmt,
    num::NonZeroU64,
    sync::atomic::{AtomicU64, Ordering},
};

/// Process-local run identifier shared by that run's hook events, a nonzero
/// counter serialized as its number. Not secret; add a host or session scope
/// for cross-process correlation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RunId(NonZeroU64);

const _: () = assert!(std::mem::size_of::<Option<RunId>>() == std::mem::size_of::<u64>());

impl RunId {
    /// Mint the next run id. Values increase until wraparound and may then
    /// repeat or collide with deserialized ids.
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        // Zero is skipped, also after wraparound.
        loop {
            if let Some(raw) = NonZeroU64::new(NEXT.fetch_add(1, Ordering::Relaxed)) {
                return Self(raw);
            }
        }
    }
}

impl fmt::Display for RunId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)
    }
}

#[cfg(test)]
mod tests;
