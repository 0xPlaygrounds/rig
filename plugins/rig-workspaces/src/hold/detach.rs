//! Detach sequence filter for `rig-hold attach`.
//!
//! Two presses within one second detach. Enhanced repeats and releases
//! do not count. A held Rig reserves the key even during a build.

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
    pressed: Option<Instant>,
    escape: Vec<u8>,
    expires: Option<Instant>,
    reserve: bool,
}

const PRESS: &[&[u8]] = &[b"\x1b[92;5u", b"\x1b[92;5:1u"];
const IGNORE: &[&[u8]] = &[b"\x1b[92;5:2u", b"\x1b[92;5:3u"];

// CSI and SS3 have a final byte. Alt can prefix a multibyte character.
fn incomplete(key: &[u8]) -> bool {
    match key {
        [27] | [27, b'[' | b'O'] => true,
        [27, b'[' | b'O', .., last] => !(0x40..=0x7e).contains(last),
        [27, rest @ ..] => incomplete(rest),
        _ => std::str::from_utf8(key).is_err_and(|e| e.error_len().is_none()),
    }
}

impl DetachFilter {
    /// Create a new filter with no pending key.
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn reserved() -> Self {
        Self {
            reserve: true,
            ..Self::default()
        }
    }

    /// Time to the next pending key or incomplete escape timeout.
    pub fn next_timeout(&self, now: Instant) -> Option<Duration> {
        let press = self.pressed.map(|at| at + DETACH_WINDOW);
        let escape = self.expires.map(|at| at + Duration::from_millis(100));
        press
            .into_iter()
            .chain(escape)
            .min()
            .map(|end| end.saturating_duration_since(now))
    }

    fn single(&mut self, out: &mut Vec<u8>) {
        if self.pressed.take().is_some() && !self.reserve {
            out.push(DETACH_BYTE);
        }
    }

    fn finish(&mut self, out: &mut Vec<u8>) {
        self.single(out);
        if !self.reserve || self.escape == [27] || !incomplete(&self.escape) {
            out.append(&mut self.escape);
        }
        self.escape.clear();
        self.expires = None;
    }

    /// Flush expired input without swallowing an ordinary Escape key.
    pub fn flush_expired(&mut self, now: Instant) -> Vec<u8> {
        let mut out = Vec::new();
        if self
            .pressed
            .is_some_and(|t| now.saturating_duration_since(t) >= DETACH_WINDOW)
        {
            self.single(&mut out);
        }
        if self
            .expires
            .is_some_and(|t| now.saturating_duration_since(t) >= Duration::from_millis(100))
        {
            self.finish(&mut out);
        }
        out
    }

    /// Feed a slice of stdin bytes observed at `now`.
    pub fn feed(&mut self, bytes: &[u8], now: Instant) -> FilterOutcome {
        let mut out = self.flush_expired(now);
        for &byte in bytes {
            if (byte == 27 || byte == DETACH_BYTE) && !self.escape.is_empty() {
                self.finish(&mut out);
            }
            if self.escape.is_empty()
                && byte != 27
                && byte != DETACH_BYTE
                && (!self.reserve || byte.is_ascii())
            {
                self.single(&mut out);
                out.push(byte);
                continue;
            }
            if byte != DETACH_BYTE {
                self.escape.push(byte);
                let key = self.escape.as_slice();
                if !PRESS.contains(&key) {
                    if IGNORE.contains(&key) {
                        self.escape.clear();
                        self.expires = None;
                    } else if key.len() < 128
                        && (if self.reserve {
                            incomplete(key)
                        } else {
                            PRESS.iter().chain(IGNORE).any(|seq| seq.starts_with(key))
                        })
                    {
                        self.expires = (!self.reserve || key == [27]).then_some(now);
                    } else {
                        self.finish(&mut out);
                    }
                    continue;
                }
                self.escape.clear();
                self.expires = None;
            }
            if self.pressed.replace(now).is_some() {
                self.pressed = None;
                return FilterOutcome::Detach(out);
            }
        }
        FilterOutcome::Forward(out)
    }
}

#[cfg(test)]
mod tests;
