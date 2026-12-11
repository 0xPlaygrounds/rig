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

/// Pure sans-I/O periodic timer helper whose `next_due` always advances
/// strictly past `now` on fire so `session/core.rs`'s single-shot tick mark
/// never stalls.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Periodic {
    period: Duration,
    next_due: Option<Duration>,
}

impl Periodic {
    pub(crate) const fn new(period: Duration) -> Self {
        Self {
            period,
            next_due: None,
        }
    }

    pub(crate) fn arm_if_idle(&mut self, now: Duration) {
        if self.next_due.is_none() && !self.period.is_zero() {
            self.next_due = Some(now.saturating_add(self.period));
        }
    }

    pub(crate) fn disarm(&mut self) {
        self.next_due = None;
    }

    pub(crate) const fn deadline(&self) -> Option<Duration> {
        self.next_due
    }

    /// Returns `true` if due at `now`, advancing `next_due` strictly past `now`
    /// while preserving phase alignment.
    pub(crate) fn poll_fire(&mut self, now: Duration) -> bool {
        let Some(due) = self.next_due else {
            return false;
        };
        if now < due || self.period.is_zero() {
            return false;
        }
        let mut next = due.saturating_add(self.period);
        if next <= now {
            let behind = now.saturating_sub(due);
            let period_nanos = self.period.as_nanos();
            if let Some(quot) = behind.as_nanos().checked_div(period_nanos) {
                let steps = quot.saturating_add(1);
                let advance_nanos = steps.saturating_mul(period_nanos);
                let secs = u64::try_from(advance_nanos / 1_000_000_000).unwrap_or(u64::MAX);
                let nanos = u32::try_from(advance_nanos % 1_000_000_000).unwrap_or(0);
                next = due.saturating_add(Duration::new(secs, nanos));
            }
            if next <= now {
                next = now.saturating_add(self.period);
            }
        }
        self.next_due = Some(next);
        true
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
    pacer: Option<Periodic>,
    next_backlog_threshold: Option<Duration>,
}

impl InputTrackState {
    pub(crate) fn new(config: InputTrack) -> Self {
        let pacer = match config.pacing {
            Pacing::AsReceived => None,
            Pacing::WallTime { tick, .. } => Some(Periodic::new(tick)),
        };
        let next_backlog_threshold = config.backlog_report.filter(|d| !d.is_zero());
        Self {
            config,
            queue: VecDeque::new(),
            handed_bytes: 0,
            pacer,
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
        let should_arm = match self.config.pacing {
            Pacing::WallTime { fill_silence, .. } => fill_silence || !self.queue.is_empty(),
            Pacing::AsReceived => false,
        };
        if should_arm && let Some(pacer) = self.pacer.as_mut() {
            pacer.arm_if_idle(now);
        }
    }

    pub(crate) fn deadline(&self) -> Option<Duration> {
        self.pacer.and_then(|p| p.deadline())
    }

    /// Hand new microphone bytes to the track at session time `now`.
    pub(crate) fn push(&mut self, now: Duration, data: Bytes) -> PushOutput {
        self.handed_bytes = self.handed_bytes.saturating_add(data.len() as u64);
        match self.config.pacing {
            Pacing::AsReceived => {
                let stale_until = self
                    .config
                    .stale_after
                    .map(|stale| now.saturating_add(stale));
                PushOutput {
                    send_now: Some((data, stale_until)),
                    backlogs: Vec::new(),
                }
            }
            Pacing::WallTime { .. } => {
                if let Some(pacer) = self.pacer.as_mut() {
                    pacer.arm_if_idle(now);
                }
                self.enqueue_bounded(&data);
                let backlogs = self.collect_backlog_reports();
                PushOutput {
                    send_now: None,
                    backlogs,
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
        if !self.pacer.as_mut()?.poll_fire(now) {
            return None;
        }
        let stale_until = self
            .config
            .stale_after
            .map(|stale| now.saturating_add(stale));
        let bps = self.config.format.bytes_per_sample();
        if self.queue.len() >= bps {
            let max_bytes = self.config.format.bytes_for(max_per_tick).max(bps);
            let take = max_bytes.min(self.queue.len());
            // Send only complete samples so PCM16 byte phase is never shifted.
            let count = take - (take % bps);
            let mut chunk = Vec::with_capacity(count);
            for byte in self.queue.drain(..count) {
                chunk.push(byte);
            }
            self.maybe_reset_backlog();
            if self.queue.len() < bps
                && !fill_silence
                && let Some(pacer) = self.pacer.as_mut()
            {
                pacer.disarm();
            }
            return Some((Bytes::from(chunk), stale_until));
        }
        // Never inject silence while a partial sample is buffered, or phase shifts.
        if !self.queue.is_empty() {
            if !fill_silence && let Some(pacer) = self.pacer.as_mut() {
                pacer.disarm();
            }
            return None;
        }
        if fill_silence {
            let silence = self.config.format.silence_bytes(tick);
            if !silence.is_empty() {
                return Some((silence, stale_until));
            }
        } else if let Some(pacer) = self.pacer.as_mut() {
            pacer.disarm();
        }
        None
    }

    fn enqueue_bounded(&mut self, data: &[u8]) {
        let bps = self.config.format.bytes_per_sample();
        let cap = self.config.capacity_bytes - (self.config.capacity_bytes % bps);
        if cap == 0 {
            return;
        }
        let total = self.queue.len().saturating_add(data.len());
        if total <= cap {
            self.queue.extend(data.iter().copied());
            return;
        }
        // Drop the smallest whole number of samples from the oldest end of the
        // combined stream (`queue ++ data`) so PCM16 byte phase stays intact.
        let excess = total.saturating_sub(cap);
        let rem = excess % bps;
        let drop_total = if rem == 0 {
            excess
        } else {
            excess.saturating_add(bps - rem)
        };
        if drop_total <= self.queue.len() {
            self.queue.drain(..drop_total);
            self.queue.extend(data.iter().copied());
        } else {
            let skip_in_data = drop_total.saturating_sub(self.queue.len());
            self.queue.clear();
            if let Some(tail) = data.get(skip_in_data..) {
                self.queue.extend(tail.iter().copied());
            }
        }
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
