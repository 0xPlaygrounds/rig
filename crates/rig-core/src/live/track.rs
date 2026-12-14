//! Input audio track pacing, monotonic track clock (`TrackAt`), periodic
//! timer progression, and bounded backlog reporting (`L13`).

use std::collections::VecDeque;
use std::time::Duration;

use bytes::Bytes;

use super::audio::AudioFormat;
use super::{LiveError, SetupError};

/// Default age after which queued microphone frames are dropped under
/// [`Pacing::AsReceived`].
pub const MIC_STALE: Duration = Duration::from_secs(2);

/// Default hard memory ceiling for queued wall-time input audio (4 MiB).
pub const DEFAULT_INPUT_TRACK_CAPACITY_BYTES: usize = 4 * 1024 * 1024;

/// Position along the live input audio track (distinct from session wall time
/// so mixing the two clocks is a compile error).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct TrackAt(pub Duration);

impl TrackAt {
    /// Zero position at the beginning of the track.
    pub const ZERO: Self = Self(Duration::ZERO);

    /// Underlying duration along the input track.
    #[must_use]
    pub const fn as_duration(self) -> Duration {
        self.0
    }
}

/// How outbound microphone frames are scheduled onto a live session.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Pacing {
    /// Send each microphone frame immediately as received.
    AsReceived,
    /// Drain queued audio oldest-first on every `tick`, emitting at most
    /// `max_per_tick` per tick and sending codec silence when empty if
    /// `fill_silence` is `true`.
    WallTime {
        /// Interval between scheduled sends (for example `100 ms`).
        tick: Duration,
        /// Maximum audio duration emitted in a single tick (for example `110 ms`).
        max_per_tick: Duration,
        /// Emit `tick` of codec silence when no audio is queued.
        fill_silence: bool,
    },
}

/// Microphone input track configuration for a live voice machine.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InputTrack {
    /// Input audio codec and sample rate.
    pub format: AudioFormat,
    /// Scheduling discipline (`AsReceived` or `WallTime`).
    pub pacing: Pacing,
    /// Age after which queued microphone frames on the link are dropped under
    /// [`Pacing::AsReceived`]. `None` never drops on purpose.
    pub stale_after: Option<Duration>,
    /// Emit [`LiveEvent::InputBacklog`](super::LiveEvent::InputBacklog) when
    /// queued audio first reaches this duration and again at each doubling.
    /// `None` disables backlog reporting.
    pub backlog_report: Option<Duration>,
    /// Hard memory bound in bytes for queued audio under [`Pacing::WallTime`].
    pub capacity_bytes: usize,
}

impl InputTrack {
    /// Default [`Pacing::AsReceived`] track in `format` with
    /// `stale_after: Some(MIC_STALE)` and no backlog reporting.
    #[must_use]
    pub const fn as_received(format: AudioFormat) -> Self {
        Self {
            format,
            pacing: Pacing::AsReceived,
            stale_after: Some(MIC_STALE),
            backlog_report: None,
            capacity_bytes: DEFAULT_INPUT_TRACK_CAPACITY_BYTES,
        }
    }

    /// Wall-time paced track in `format` with `stale_after: None`.
    #[must_use]
    pub const fn wall_time(
        format: AudioFormat,
        tick: Duration,
        max_per_tick: Duration,
        fill_silence: bool,
    ) -> Self {
        Self {
            format,
            pacing: Pacing::WallTime {
                tick,
                max_per_tick,
                fill_silence,
            },
            stale_after: None,
            backlog_report: None,
            capacity_bytes: DEFAULT_INPUT_TRACK_CAPACITY_BYTES,
        }
    }

    /// Configure [`Self::stale_after`].
    #[must_use]
    pub const fn with_stale_after(mut self, stale_after: Option<Duration>) -> Self {
        self.stale_after = stale_after;
        self
    }

    /// Configure [`Self::backlog_report`].
    #[must_use]
    pub const fn with_backlog_report(mut self, report: Option<Duration>) -> Self {
        self.backlog_report = report;
        self
    }

    /// Configure [`Self::capacity_bytes`].
    #[must_use]
    pub const fn with_capacity_bytes(mut self, capacity_bytes: usize) -> Self {
        self.capacity_bytes = capacity_bytes;
        self
    }

    /// Validate that wall-time pacing parameters are representable and cover
    /// at least one whole sample per tick.
    pub(crate) fn validate(&self) -> Result<(), LiveError> {
        if let Pacing::WallTime {
            tick,
            max_per_tick,
            fill_silence,
        } = self.pacing
        {
            if tick.is_zero()
                || max_per_tick.is_zero()
                || self.format.bytes_for(tick) == 0
                || self.format.bytes_for(max_per_tick) == 0
            {
                return Err(LiveError::Invalid(SetupError::new(
                    "input_track.pacing",
                    format!("tick={tick:?}, max_per_tick={max_per_tick:?}"),
                    "wall-time pacing tick and max_per_tick must cover at least one sample",
                )));
            }
            if fill_silence && tick > max_per_tick {
                return Err(LiveError::Invalid(SetupError::new(
                    "input_track.pacing",
                    format!("tick={tick:?}, max_per_tick={max_per_tick:?}"),
                    "wall-time silence fill tick cannot exceed max_per_tick",
                )));
            }
        }
        Ok(())
    }
}

/// Result of handing raw microphone bytes to [`InputTrackState::push`].
pub(crate) struct PushOutput {
    /// Frame to send immediately (non-empty for `AsReceived` or initial `WallTime` flush).
    pub(crate) send_now: Option<(Bytes, Option<Duration>)>,
    /// Backlog threshold crossing events to emit (`1x`, `2x`, `4x`, ...).
    pub(crate) backlogs: Vec<Duration>,
}

/// Sans-I/O state machine managing input track position, wall-time pacing,
/// bounded buffering, and doubling backlog notifications.
pub(crate) struct InputTrackState {
    config: InputTrack,
    queue: VecDeque<u8>,
    handed_bytes: u64,
    next_due: Option<Duration>,
    next_backlog_threshold: Option<Duration>,
}

impl InputTrackState {
    pub(crate) fn new(config: InputTrack) -> Self {
        let next_backlog_threshold = config.backlog_report.filter(|d| !d.is_zero());
        Self {
            config,
            queue: VecDeque::new(),
            handed_bytes: 0,
            next_due: None,
            next_backlog_threshold,
        }
    }

    pub(crate) const fn format(&self) -> AudioFormat {
        self.config.format
    }

    /// Track position of the newest audio handed over (including bytes still queued).
    pub(crate) fn position(&self) -> TrackAt {
        TrackAt(self.config.format.duration(self.handed_bytes))
    }

    /// Duration of audio currently waiting in the pacing queue.
    pub(crate) fn queued_duration(&self) -> Duration {
        self.config.format.duration(self.queue.len() as u64)
    }

    /// Arm the wall-time pacer once the session becomes ready (only when
    /// silence fill is enabled or audio is already queued).
    pub(crate) fn on_ready(&mut self, now: Duration) {
        if let Pacing::WallTime {
            tick, fill_silence, ..
        } = self.config.pacing
            && (fill_silence || !self.queue.is_empty())
        {
            self.arm(now, tick);
        }
    }

    fn arm(&mut self, now: Duration, tick: Duration) {
        if !tick.is_zero() && self.next_due.is_none() {
            self.next_due = Some(now.saturating_add(tick));
        }
    }

    pub(crate) fn deadline(&self) -> Option<Duration> {
        self.next_due
    }

    fn frame(&self, now: Duration, data: Bytes) -> (Bytes, Option<Duration>) {
        (
            data,
            self.config.stale_after.map(|age| now.saturating_add(age)),
        )
    }

    /// Hand new microphone bytes to the track at session time `now`.
    pub(crate) fn push(&mut self, now: Duration, data: Bytes) -> PushOutput {
        self.handed_bytes = self.handed_bytes.saturating_add(data.len() as u64);
        match self.config.pacing {
            Pacing::AsReceived => PushOutput {
                send_now: Some(self.frame(now, data)),
                backlogs: Vec::new(),
            },
            Pacing::WallTime { tick, .. } => {
                self.arm(now, tick);
                self.enqueue_bounded(&data);
                PushOutput {
                    send_now: None,
                    backlogs: self.collect_backlog_reports(),
                }
            }
        }
    }

    /// Advance wall-time pacing at session time `now`, returning the next
    /// frame (queued audio up to `max_per_tick`, or codec silence) if due.
    pub(crate) fn on_tick(&mut self, now: Duration) -> Option<(Bytes, Option<Duration>)> {
        let Pacing::WallTime {
            tick,
            max_per_tick,
            fill_silence,
        } = self.config.pacing
        else {
            return None;
        };
        let due = self.next_due.filter(|&due| now >= due)?;
        let format = self.format();
        let bps = format.bytes_per_sample();
        let chunk = if self.queue.len() >= bps {
            let take = format
                .bytes_for(max_per_tick)
                .max(bps)
                .min(self.queue.len());
            let chunk: Vec<_> = self.queue.drain(..take - take % bps).collect();
            self.maybe_reset_backlog();
            Some(Bytes::from(chunk))
        } else if fill_silence && self.queue.is_empty() {
            // Never inject silence into a partial sample.
            let silence = format.silence_bytes(tick);
            (!silence.is_empty()).then_some(silence)
        } else {
            None
        };
        self.next_due = (fill_silence || self.queue.len() >= bps).then(|| {
            // Skip missed ticks without moving the phase to the current time.
            let late = now.saturating_sub(due);
            if late < tick {
                return due.saturating_add(tick);
            }
            let remaining = tick.as_nanos() - late.as_nanos() % tick.as_nanos();
            let until = Duration::new(
                (remaining / 1_000_000_000) as u64,
                (remaining % 1_000_000_000) as u32,
            );
            now.saturating_add(until)
        });
        Some(self.frame(now, chunk?))
    }

    fn enqueue_bounded(&mut self, data: &[u8]) {
        let bps = self.config.format.bytes_per_sample();
        let cap = self.config.capacity_bytes - (self.config.capacity_bytes % bps);
        if cap == 0 {
            return;
        }
        // Drop whole samples from the combined stream, even across the slice boundary.
        let excess = self
            .queue
            .len()
            .saturating_add(data.len())
            .saturating_sub(cap);
        let tail = if excess == 0 {
            data
        } else {
            let drop = excess.checked_next_multiple_of(bps).unwrap_or(usize::MAX);
            let queued = drop.min(self.queue.len());
            self.queue.drain(..queued);
            data.get(drop - queued..).unwrap_or_default()
        };
        self.queue.extend(tail.iter().copied());
    }

    fn collect_backlog_reports(&mut self) -> Vec<Duration> {
        let queued = self.queued_duration();
        let mut reports = Vec::new();
        while let Some(threshold) = self.next_backlog_threshold {
            if queued >= threshold {
                reports.push(threshold);
                let doubled = threshold.saturating_mul(2);
                self.next_backlog_threshold = (doubled > threshold).then_some(doubled);
            } else {
                break;
            }
        }
        reports
    }

    fn maybe_reset_backlog(&mut self) {
        if let Some(base) = self.config.backlog_report.filter(|d| !d.is_zero())
            && self.queued_duration() < base
        {
            self.next_backlog_threshold = Some(base);
        }
    }
}
