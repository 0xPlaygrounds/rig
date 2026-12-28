//! Detach sequence filter for `rig-hold attach`.
//!
//! Pressing `Ctrl+\` (`0x1c`) twice within one second detaches the client
//! without forwarding either byte to the held program (preventing a stray
//! `SIGQUIT`). A single `0x1c` followed by any other byte or by the one-second
//! window expiring is forwarded unchanged.

use std::time::{Duration, Instant};

/// ASCII FS (`Ctrl+\`).
pub const DETACH_BYTE: u8 = 0x1c;

/// Maximum interval between two `Ctrl+\` presses to trigger a detach.
pub const DETACH_WINDOW: Duration = Duration::from_secs(1);

/// Result of feeding input bytes into [`DetachFilter`].
#[derive(Debug, PartialEq, Eq)]
pub enum FilterOutcome {
    /// Forward these bytes to the held program and stay attached.
    Forward(Vec<u8>),
    /// Forward any preceding bytes, then detach from the holder.
    Detach(Vec<u8>),
}

/// Stateful byte filter implementing double-`Ctrl+\` detach detection.
#[derive(Debug, Default)]
pub struct DetachFilter {
    pending_since: Option<Instant>,
}

impl DetachFilter {
    /// Create a new filter with no pending `Ctrl+\`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Time remaining before a pending `Ctrl+\` should be flushed, if any.
    pub fn next_timeout(&self, now: Instant) -> Option<Duration> {
        let since = self.pending_since?;
        let elapsed = now.saturating_duration_since(since);
        Some(DETACH_WINDOW.saturating_sub(elapsed))
    }

    /// Flush a pending `Ctrl+\` if the detach window has elapsed.
    pub fn flush_expired(&mut self, now: Instant) -> Option<u8> {
        let since = self.pending_since?;
        if now.saturating_duration_since(since) >= DETACH_WINDOW {
            self.pending_since = None;
            Some(DETACH_BYTE)
        } else {
            None
        }
    }

    /// Feed a slice of stdin bytes observed at `now`.
    pub fn feed(&mut self, bytes: &[u8], now: Instant) -> FilterOutcome {
        let mut out = Vec::with_capacity(bytes.len() + 1);
        if let Some(expired) = self.flush_expired(now) {
            out.push(expired);
        }
        for &byte in bytes {
            if byte == DETACH_BYTE {
                if let Some(since) = self.pending_since {
                    if now.saturating_duration_since(since) < DETACH_WINDOW {
                        self.pending_since = None;
                        return FilterOutcome::Detach(out);
                    }
                    out.push(DETACH_BYTE);
                }
                self.pending_since = Some(now);
            } else {
                if self.pending_since.take().is_some() {
                    out.push(DETACH_BYTE);
                }
                out.push(byte);
            }
        }
        FilterOutcome::Forward(out)
    }
}

#[cfg(test)]
mod tests;
