//! Zero-dependency local [`SpeechDetector`] contract (`S4` core), caller
//! [`Activity`] marks, caption admission, and exact-deadline provider-neutral
//! [`Utterances`] assembly (`L15`).

use std::time::Duration;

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
    /// The speech detector fell behind real time by `behind`. Until it reports
    /// zero it cannot vouch for silence, so [`CaptionAdmission::Heard`] admits
    /// every caption.
    Lagging {
        /// Estimated processing lag behind real time, or zero once caught up.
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

/// Local speech activity detector. See `examples/vad_marks` for a Silero ONNX implementation.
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
    /// Before any mark is received, after [`Activity::Stopped`], or while the
    /// detector is [`Activity::Lagging`], admit all.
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
    /// Let only an answer close an utterance with [`UtteranceClose::Reply`]
    /// (default `false`): a reply that began after the person's words did,
    /// and not while a detector still hears the person. Where both sides can
    /// speak at once, a reply that was already playing answers nothing the
    /// person says over it.
    pub only_answers_close: bool,
    /// Also tell an end of speech that no caption accounts for, as a
    /// [`LiveEvent::PersonSaid`](super::LiveEvent::PersonSaid) with no text
    /// (default `false`). Every [`Activity::Ended`] is then settled once, in
    /// order, so an app can match them to its own.
    pub unheard: bool,
}

impl Default for Utterances {
    fn default() -> Self {
        Self {
            admission: CaptionAdmission::Every,
            quiet: Duration::from_millis(800),
            deadline_after_end: Duration::from_millis(2_500),
            close_on_next_speech: true,
            close_on_substantive_reply: true,
            only_answers_close: false,
            unheard: false,
        }
    }
}

/// Whether [`UtteranceTracker`] admits a caption fragment.
pub(crate) struct AdmissionOutcome {
    /// Previously open utterance whose deadline had already elapsed before this
    /// caption arrived.
    pub(crate) closed_before: Option<(String, UtteranceClose)>,
    pub(crate) admitted: bool,
    pub(crate) reason: &'static str,
}

#[derive(Clone, Copy)]
enum Detector {
    Unmarked,
    Speaking,
    Ended(TrackAt),
    Stopped,
}

/// Pure sans-I/O utterance assembler driven by exact session-time deadlines
/// and [`TrackAt`] positions.
pub(crate) struct UtteranceTracker {
    config: Utterances,
    detector: Detector,
    /// Session time at which the current open utterance's close clock started.
    ended_at_session: Option<Duration>,
    /// Session time of the most recently admitted fragment for the open utterance.
    last_fragment_session: Option<Duration>,
    /// A detector ended the speech, and no close settled that end yet.
    owes_end: bool,
    /// The detector is behind, so its last end does not mean silence since.
    lagging: bool,
    /// The detector stopped, though the track has not reached that point yet.
    detached: bool,
    /// The reply that sounds now began over the open utterance's words.
    answering: bool,
    text: String,
}

impl UtteranceTracker {
    pub(crate) fn new(config: Utterances) -> Self {
        Self {
            config,
            detector: Detector::Unmarked,
            ended_at_session: None,
            last_fragment_session: None,
            owes_end: false,
            lagging: false,
            detached: false,
            answering: false,
            text: String::new(),
        }
    }

    /// Exact session-time deadline for closing the open utterance (`Quiet` or
    /// `Deadline`), or `None` when no close timer is armed.
    pub(crate) fn next_deadline(&self) -> Option<Duration> {
        self.next_close().map(|(at, _)| at)
    }

    fn next_close(&self) -> Option<(Duration, UtteranceClose)> {
        let end = self.ended_at_session?;
        let last = self.last_fragment_session.unwrap_or(end);
        let quiet = end.max(last).saturating_add(self.config.quiet);
        let hard = end.saturating_add(self.config.deadline_after_end);
        Some(if hard <= quiet {
            (hard, UtteranceClose::Deadline)
        } else {
            (quiet, UtteranceClose::Quiet)
        })
    }

    /// What `activity` says of the detector itself, which holds from the moment
    /// it is told and not from its place on the track.
    pub(crate) fn on_detector(&mut self, activity: Activity) {
        match activity {
            Activity::Lagging { behind } => self.lagging = !behind.is_zero(),
            Activity::Stopped => self.detached = true,
            Activity::Started | Activity::Ended | Activity::EndedAt(_) => self.detached = false,
        }
    }

    /// Apply a caller [`Activity`] mark at session time `now`, when the input
    /// track is sent up to its position `track_at`. Settles any already-due boundary first, then may
    /// close a remaining open utterance with [`UtteranceClose::NextSpeech`].
    pub(crate) fn on_activity(
        &mut self,
        now: Duration,
        track_at: TrackAt,
        activity: Activity,
    ) -> impl IntoIterator<Item = (String, UtteranceClose)> + use<> {
        let mut closed = self.on_tick(now);
        match activity {
            Activity::Started => {
                if self.config.close_on_next_speech && closed.is_none() {
                    closed = self.finish(UtteranceClose::NextSpeech);
                }
                self.detector = Detector::Speaking;
                self.ended_at_session = None;
                self.last_fragment_session = None;
            }
            Activity::Ended | Activity::EndedAt(_) => {
                let end = if let Activity::EndedAt(at) = activity {
                    at
                } else {
                    track_at
                };
                // A second end with no start between settles the first.
                if self.owes_end && closed.is_none() {
                    closed = self.finish(UtteranceClose::NextSpeech);
                }
                self.detector = Detector::Ended(end);
                self.ended_at_session = Some(now);
                self.owes_end = self.config.unheard;
            }
            Activity::Stopped => {
                if !matches!(self.detector, Detector::Unmarked) {
                    self.detector = Detector::Stopped;
                }
                if !self.text.is_empty() {
                    self.ended_at_session.get_or_insert(now);
                }
            }
            Activity::Lagging { .. } => {}
        }
        closed
    }

    /// Evaluate admission for a caption that arrives at session time `now`
    /// with the input track sent up to `track_at`.
    pub(crate) fn admit(&mut self, now: Duration, track_at: TrackAt) -> AdmissionOutcome {
        // Settle any already-due boundary before mutating fragment timestamps.
        let closed_before = self.on_tick(now);
        let (admitted, reason) = match self.config.admission {
            CaptionAdmission::Every => (true, "every"),
            CaptionAdmission::Heard { after_end } => match self.detector {
                Detector::Unmarked => (true, "unmarked"),
                Detector::Stopped => (true, "detector_stopped"),
                Detector::Speaking => (true, "speaking"),
                Detector::Ended(end) if track_at.0 <= end.0.saturating_add(after_end) => {
                    (true, "within_grace")
                }
                Detector::Ended(_) if self.lagging => (true, "detector_lagging"),
                Detector::Ended(_) if self.detached => (true, "detector_stopped"),
                Detector::Ended(_) => (false, "unheard"),
            },
        };
        AdmissionOutcome {
            closed_before,
            admitted,
            reason,
        }
    }

    /// Take an admitted caption at session time `now`. One without `spoken`
    /// words joins the open utterance, or restarts the quiet after an end of
    /// speech, but opens nothing.
    pub(crate) fn on_caption(&mut self, now: Duration, text: &str, spoken: bool) {
        let text = text.trim();
        let open = !self.text.is_empty();
        if (open || spoken) && !text.is_empty() {
            if open {
                self.text.push(' ');
            }
            self.text.push_str(text);
            if !matches!(self.detector, Detector::Speaking) {
                self.ended_at_session.get_or_insert(now);
            }
        }
        if !self.text.is_empty() || self.ended_at_session.is_some() {
            self.last_fragment_session = Some(now);
        }
    }

    /// Advance deadlines at session time `now`, emitting a closed utterance if
    /// `Quiet` or `Deadline` has been reached.
    pub(crate) fn on_tick(&mut self, now: Duration) -> Option<(String, UtteranceClose)> {
        let (_, why) = self.next_close().filter(|(at, _)| now >= *at)?;
        self.finish(why)
    }

    /// A reply first sounded. It answers the person only if they spoke before.
    pub(crate) fn on_reply_started(&mut self) {
        self.answering = !self.text.is_empty();
    }

    /// Close any open utterance when a substantive assistant reply starts.
    pub(crate) fn on_substantive_reply(&mut self) -> Option<(String, UtteranceClose)> {
        let answers = self.answering && !matches!(self.detector, Detector::Speaking);
        let closes = self.config.close_on_substantive_reply
            && (answers || !self.config.only_answers_close)
            && !self.text.is_empty();
        closes.then(|| self.finish(UtteranceClose::Reply)).flatten()
    }

    /// Close any open utterance when the session ends, and settle each of the
    /// `unsent` marks the track never reached.
    pub(crate) fn on_session_close(
        &mut self,
        unsent: impl IntoIterator<Item = Activity>,
    ) -> Vec<(String, UtteranceClose)> {
        let ends = unsent
            .into_iter()
            .filter(|mark| matches!(mark, Activity::Ended | Activity::EndedAt(_)))
            .filter(|_| self.config.unheard)
            .count();
        let open = self.finish(UtteranceClose::Session);
        let unsent = std::iter::repeat_n((String::new(), UtteranceClose::Session), ends);
        open.into_iter().chain(unsent).collect()
    }

    fn finish(&mut self, why: UtteranceClose) -> Option<(String, UtteranceClose)> {
        self.ended_at_session = None;
        self.last_fragment_session = None;
        self.answering = false;
        let owed = std::mem::take(&mut self.owes_end);
        (owed || !self.text.is_empty()).then(|| (std::mem::take(&mut self.text), why))
    }
}
