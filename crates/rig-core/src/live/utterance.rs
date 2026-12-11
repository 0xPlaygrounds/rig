//! Zero-dependency local [`SpeechDetector`] contract (`S4` core), caller
//! [`Activity`] marks, caption admission, and exact-deadline provider-neutral
//! [`Utterances`] assembly (`L15`).

use std::time::Duration;

use serde_json::json;

use super::track::TrackAt;
use crate::wasm_compat::WasmCompatSend;

/// Caller speech activity mark emitted by a [`SpeechDetector`] or supplied
/// directly via [`LiveMedia::Activity`](super::LiveMedia::Activity).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Activity {
    /// Person started speaking at the current input track position.
    Started,
    /// Person stopped speaking at the current input track position.
    Ended,
    /// Person stopped speaking at an explicit input track position.
    EndedAt(TrackAt),
    /// The speech detector stopped (for example closed input or inference failure).
    Stopped,
    /// The speech detector fell behind real time by `behind`.
    Lagging {
        /// Estimated processing lag behind real time.
        behind: Duration,
    },
}

/// Zero-allocation stack buffer holding up to 2 [`Activity`] marks returned by
/// one [`SpeechDetector::push`] call.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ActivityBatch {
    items: [Option<Activity>; 2],
    len: usize,
}

impl ActivityBatch {
    /// Empty batch.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            items: [None, None],
            len: 0,
        }
    }

    /// Push one [`Activity`] mark into the batch (up to 2).
    pub fn push(&mut self, activity: Activity) {
        if let Some(slot) = self.items.get_mut(self.len) {
            *slot = Some(activity);
            self.len = self.len.saturating_add(1);
        }
    }

    /// Number of marks in the batch (`0..=2`).
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether the batch holds no marks.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Iterate over marks in insertion order.
    pub fn iter(&self) -> impl Iterator<Item = Activity> + '_ {
        self.items.iter().take(self.len).filter_map(|item| *item)
    }
}

impl IntoIterator for ActivityBatch {
    type Item = Activity;
    type IntoIter = std::iter::Take<std::iter::Flatten<std::array::IntoIter<Option<Activity>, 2>>>;

    fn into_iter(self) -> Self::IntoIter {
        self.items.into_iter().flatten().take(self.len)
    }
}

/// Local speech activity detector contract implemented by `rig-vad` (Silero
/// ONNX) and custom detectors.
///
/// Implementations must not spawn background threads; callers choose where to
/// run inference and feed resulting [`Activity`] marks into
/// [`LiveMedia::Activity`](super::LiveMedia::Activity).
pub trait SpeechDetector: WasmCompatSend {
    /// Feed one mono 16-bit PCM frame at input track position `at`, returning
    /// any speech start/end/lag marks detected on this frame.
    fn push(&mut self, pcm: &[i16], at: TrackAt) -> ActivityBatch;
}

/// Policy deciding whether an inbound person caption fragment is admitted.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CaptionAdmission {
    /// Admit every inbound caption fragment.
    Every,
    /// Admit fragments while the person is speaking or within `after_end` of
    /// track time after speech ended; drop late fragments outside that window.
    /// Before any mark is received, or after [`Activity::Stopped`], admit all.
    Heard {
        /// Track-time grace window after [`Activity::Ended`] / [`Activity::EndedAt`].
        after_end: Duration,
    },
}

/// Why an assembled caller utterance closed and emitted
/// [`LiveEvent::PersonSaid`](super::LiveEvent::PersonSaid).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UtteranceClose {
    /// No caption fragment arrived for [`Utterances::quiet`] after the later of
    /// the speech end mark and the last fragment.
    Quiet,
    /// Reached [`Utterances::deadline_after_end`] after the speech end mark
    /// while fragments continued arriving.
    Deadline,
    /// A new [`Activity::Started`] arrived.
    NextSpeech,
    /// A substantive assistant reply began while the utterance was open.
    Reply,
    /// The live session closed.
    Session,
}

/// Provider-neutral caller utterance assembly configuration (`L15`).
///
/// Off by default (`None` on live machines). When enabled, exact deadlines
/// drive [`UtteranceClose::Quiet`] and [`UtteranceClose::Deadline`] without
/// periodic polling.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Utterances {
    /// Caption admission policy.
    pub admission: CaptionAdmission,
    /// Silence after the later of the end mark and the last fragment before
    /// closing with [`UtteranceClose::Quiet`] (default `800 ms`).
    pub quiet: Duration,
    /// Hard cap after the speech end mark before closing with
    /// [`UtteranceClose::Deadline`] (default `2.5 s`).
    pub deadline_after_end: Duration,
    /// Close an open utterance with [`UtteranceClose::NextSpeech`] when the
    /// next [`Activity::Started`] arrives (default `true`).
    pub close_on_next_speech: bool,
    /// Close an open utterance with [`UtteranceClose::Reply`] when a
    /// substantive assistant reply begins (default `true`).
    pub close_on_substantive_reply: bool,
}

impl Default for Utterances {
    fn default() -> Self {
        Self {
            admission: CaptionAdmission::Every,
            quiet: Duration::from_millis(800),
            deadline_after_end: Duration::from_millis(2_500),
            close_on_next_speech: true,
            close_on_substantive_reply: true,
        }
    }
}

/// Outcome of feeding a caption fragment to [`UtteranceTracker`].
pub(crate) struct AdmissionOutcome {
    /// Previously open utterance whose deadline had already elapsed before this
    /// caption arrived.
    pub(crate) closed_before: Option<(String, UtteranceClose)>,
    pub(crate) admitted: bool,
    pub(crate) note: serde_json::Value,
}

/// Pure sans-I/O utterance assembler driven by exact session-time deadlines
/// and [`TrackAt`] positions.
pub(crate) struct UtteranceTracker {
    config: Utterances,
    ever_marked: bool,
    speaking: bool,
    stopped: bool,
    last_ended_track: Option<TrackAt>,
    /// Session time at which the current open utterance's close clock started.
    ended_at_session: Option<Duration>,
    /// Session time of the most recently admitted fragment for the open utterance.
    last_fragment_session: Option<Duration>,
    fragments: Vec<String>,
}

impl UtteranceTracker {
    pub(crate) fn new(config: Utterances) -> Self {
        Self {
            config,
            ever_marked: false,
            speaking: false,
            stopped: false,
            last_ended_track: None,
            ended_at_session: None,
            last_fragment_session: None,
            fragments: Vec::new(),
        }
    }

    /// Exact session-time deadline for closing the open utterance (`Quiet` or
    /// `Deadline`), or `None` when no close timer is armed.
    pub(crate) fn next_deadline(&self) -> Option<Duration> {
        let end_at = self.ended_at_session?;
        let quiet_base = self
            .last_fragment_session
            .map_or(end_at, |last| end_at.max(last));
        let quiet_due = quiet_base.saturating_add(self.config.quiet);
        let hard_due = end_at.saturating_add(self.config.deadline_after_end);
        Some(quiet_due.min(hard_due))
    }

    /// Apply a caller [`Activity`] mark at session time `now` and input track
    /// position `track_at`. Settles any already-due boundary first, then may
    /// close a remaining open utterance with [`UtteranceClose::NextSpeech`].
    pub(crate) fn on_activity(
        &mut self,
        now: Duration,
        track_at: TrackAt,
        activity: Activity,
    ) -> Vec<(String, UtteranceClose)> {
        let mut closed = Vec::new();
        if let Some(due) = self.on_tick(now) {
            closed.push(due);
        }
        match activity {
            Activity::Started => {
                if self.config.close_on_next_speech
                    && self.has_open_utterance()
                    && let Some(prev) = self.finish(UtteranceClose::NextSpeech)
                {
                    closed.push(prev);
                }
                self.ever_marked = true;
                self.stopped = false;
                self.speaking = true;
                self.last_ended_track = None;
                self.ended_at_session = None;
                self.last_fragment_session = None;
            }
            Activity::Ended => {
                self.ever_marked = true;
                self.stopped = false;
                self.speaking = false;
                self.last_ended_track = Some(track_at);
                self.ended_at_session = Some(now);
            }
            Activity::EndedAt(explicit_track) => {
                self.ever_marked = true;
                self.stopped = false;
                self.speaking = false;
                self.last_ended_track = Some(explicit_track);
                self.ended_at_session = Some(now);
            }
            Activity::Stopped => {
                self.stopped = true;
                self.speaking = false;
                if !self.fragments.is_empty() && self.ended_at_session.is_none() {
                    self.ended_at_session = Some(now);
                }
            }
            Activity::Lagging { .. } => {}
        }
        closed
    }

    /// Evaluate caption admission for `text` arriving at session time `now`
    /// and current input track position `track_at`.
    pub(crate) fn on_caption(
        &mut self,
        now: Duration,
        track_at: TrackAt,
        text: &str,
    ) -> AdmissionOutcome {
        // Settle any already-due boundary before mutating fragment timestamps.
        let closed_before = self.on_tick(now);
        let (admitted, reason) = match self.config.admission {
            CaptionAdmission::Every => (true, "every"),
            CaptionAdmission::Heard { after_end } => {
                if !self.ever_marked {
                    (true, "unmarked")
                } else if self.stopped {
                    (true, "detector_stopped")
                } else if self.speaking {
                    (true, "speaking")
                } else if self
                    .last_ended_track
                    .is_some_and(|end| track_at.0 <= end.0.saturating_add(after_end))
                {
                    (true, "within_grace")
                } else {
                    (false, "unheard")
                }
            }
        };
        if admitted {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                self.fragments.push(trimmed.to_owned());
                self.last_fragment_session = Some(now);
                // Re-arm quiet/deadline clock when assembling while not speaking
                // (unmarked mode, after `Stopped`, or a late fragment inside
                // grace after a prior close).
                if !self.speaking && self.ended_at_session.is_none() {
                    self.ended_at_session = Some(now);
                }
            }
        }
        let note = json!({
            "admitted": admitted,
            "reason": reason,
            "track_ms": u64::try_from(track_at.0.as_millis()).unwrap_or(u64::MAX),
        });
        AdmissionOutcome {
            closed_before,
            admitted,
            note,
        }
    }

    /// Advance deadlines at session time `now`, emitting a closed utterance if
    /// `Quiet` or `Deadline` has been reached.
    pub(crate) fn on_tick(&mut self, now: Duration) -> Option<(String, UtteranceClose)> {
        let end_at = self.ended_at_session?;
        let quiet_base = self
            .last_fragment_session
            .map_or(end_at, |last| end_at.max(last));
        let quiet_due = quiet_base.saturating_add(self.config.quiet);
        let hard_due = end_at.saturating_add(self.config.deadline_after_end);
        if now >= hard_due && hard_due <= quiet_due {
            return self.finish(UtteranceClose::Deadline);
        }
        if now >= quiet_due {
            return self.finish(UtteranceClose::Quiet);
        }
        if now >= hard_due {
            return self.finish(UtteranceClose::Deadline);
        }
        None
    }

    /// Close any open utterance when a substantive assistant reply starts.
    pub(crate) fn on_substantive_reply(&mut self) -> Option<(String, UtteranceClose)> {
        if self.config.close_on_substantive_reply && self.has_open_utterance() {
            return self.finish(UtteranceClose::Reply);
        }
        None
    }

    /// Close any open utterance when the session ends.
    pub(crate) fn on_session_close(&mut self) -> Option<(String, UtteranceClose)> {
        if self.has_open_utterance() {
            return self.finish(UtteranceClose::Session);
        }
        None
    }

    fn has_open_utterance(&self) -> bool {
        self.ended_at_session.is_some() || !self.fragments.is_empty()
    }

    fn finish(&mut self, why: UtteranceClose) -> Option<(String, UtteranceClose)> {
        self.ended_at_session = None;
        self.last_fragment_session = None;
        let joined = self.fragments.drain(..).collect::<Vec<_>>().join(" ");
        (!joined.is_empty()).then_some((joined, why))
    }
}
