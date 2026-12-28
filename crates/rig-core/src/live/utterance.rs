//! Zero-dependency local [`SpeechDetector`] contract (`S4` core), caller
//! [`Activity`] marks, caption admission, and exact-deadline provider-neutral
//! [`Utterances`] assembly (`L15`).

use std::collections::VecDeque;
use std::time::Duration;

use super::track::TrackAt;
use super::{FilteredFragment, LiveEvent, LiveWire};
use crate::error::ProviderError;
use crate::session::Tx;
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
    /// A detector marked the end of speech, and no caption fragment arrived for
    /// [`Utterances::quiet`] after the later of that mark and the last fragment.
    Quiet,
    /// Reached [`Utterances::deadline_after_end`] after a detector marked the end
    /// of speech, while fragments continued arriving.
    Deadline,
    /// A guess: captions paused for [`Utterances::quiet`], or went on for
    /// [`Utterances::deadline_after_end`], and no detector marked an end of this
    /// speech. There is no detector, or it missed the speech or stopped, so the
    /// person may still be speaking. Words that come after their own end was
    /// settled are a guess too, unless [`CaptionAdmission::Heard`] admits them
    /// within its grace.
    Guessed,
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
/// drive [`UtteranceClose::Quiet`], [`UtteranceClose::Deadline`] and
/// [`UtteranceClose::Guessed`] without periodic polling.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Utterances {
    /// Caption admission policy.
    pub admission: CaptionAdmission,
    /// Silence after the later of the end mark and the last fragment before
    /// closing with [`UtteranceClose::Quiet`] (default `800 ms`). Without an end
    /// mark it counts from the last fragment, and closes with
    /// [`UtteranceClose::Guessed`].
    pub quiet: Duration,
    /// Hard cap from when the speech could be over before closing with
    /// [`UtteranceClose::Deadline`] (default `2.5 s`): from the speech end mark,
    /// or from the first fragment after that end was settled. Without an end
    /// mark it counts from the detector's stop, or from the first fragment, and
    /// closes with [`UtteranceClose::Guessed`].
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

#[derive(Clone, Copy)]
enum Detector {
    Speaking,
    Ended(TrackAt),
    Stopped,
}

/// The timers of an open utterance the person is not known to be speaking.
struct CloseClock {
    /// The session time it started at.
    start: Duration,
    /// The session time its quiet counts from.
    last: Duration,
    /// A detector marked the end of this speech.
    marked: bool,
}

impl CloseClock {
    fn at(now: Duration, marked: bool) -> Self {
        Self {
            start: now,
            last: now,
            marked,
        }
    }
}

/// The utterance that is open. All of it ends at one close.
#[derive(Default)]
struct Utterance {
    clock: Option<CloseClock>,
    /// A detector ended the speech, and no close settled that end yet.
    owes_end: bool,
    /// The reply that sounds now began over the words of this utterance.
    answering: bool,
    text: String,
}

/// Pure sans-I/O utterance assembler driven by exact session-time deadlines
/// and [`TrackAt`] positions.
pub(crate) struct UtteranceTracker {
    config: Utterances,
    /// The last mark the track passed, once one said more than that it stopped.
    detector: Option<Detector>,
    /// Marks the track is not sent up to: the provider has not heard them.
    marks: VecDeque<(TrackAt, Detector)>,
    /// The detector is behind, so its last end does not mean silence since.
    lagging: bool,
    open: Utterance,
}

impl UtteranceTracker {
    pub(crate) fn new(config: Utterances) -> Self {
        Self {
            config,
            detector: None,
            marks: VecDeque::new(),
            lagging: false,
            open: Utterance::default(),
        }
    }

    /// Exact session-time deadline for closing the open utterance (`Quiet`,
    /// `Deadline` or `Guessed`), or `None` when no close timer is armed.
    pub(crate) fn next_deadline(&self) -> Option<Duration> {
        self.next_close().map(|(at, _)| at)
    }

    fn next_close(&self) -> Option<(Duration, UtteranceClose)> {
        let clock = self.open.clock.as_ref()?;
        let quiet = clock.last.saturating_add(self.config.quiet);
        let hard = clock.start.saturating_add(self.config.deadline_after_end);
        let why = match clock.marked {
            false => UtteranceClose::Guessed,
            true if hard <= quiet => UtteranceClose::Deadline,
            true => UtteranceClose::Quiet,
        };
        Some((hard.min(quiet), why))
    }

    /// Take a caller [`Activity`] mark, with the input track handed over up to
    /// `newest`. What it says of the detector itself holds at once. Its place
    /// in the speech waits for [`Self::pass_marks`].
    pub(crate) fn on_activity(&mut self, newest: TrackAt, activity: Activity) {
        self.marks.push_back(match activity {
            Activity::Lagging { behind } => {
                self.lagging = !behind.is_zero();
                return;
            }
            Activity::Started => (newest, Detector::Speaking),
            Activity::Ended => (newest, Detector::Ended(newest)),
            Activity::EndedAt(end) => (end.min(newest), Detector::Ended(end)),
            Activity::Stopped => (newest, Detector::Stopped),
        });
    }

    /// Apply the marks the input track is `sent` up to, as far as the next one
    /// that closes an utterance. Ask until there is none. A boundary already
    /// due at session time `now` is settled before each mark.
    pub(crate) fn pass_marks(
        &mut self,
        now: Duration,
        sent: TrackAt,
    ) -> Option<(String, UtteranceClose)> {
        while let Some((_, mark)) = self.marks.pop_front_if(|(at, _)| *at <= sent) {
            let mut closed = self.take_due(now);
            match mark {
                Detector::Speaking => {
                    if self.config.close_on_next_speech && closed.is_none() {
                        closed = self.finish(UtteranceClose::NextSpeech);
                    }
                    self.open.clock = None;
                }
                Detector::Ended(_) => {
                    // A second end with no start between settles the first.
                    if self.open.owes_end && closed.is_none() {
                        closed = self.finish(UtteranceClose::NextSpeech);
                    }
                    self.open.clock = Some(CloseClock::at(now, true));
                    self.open.owes_end = self.config.unheard;
                }
                Detector::Stopped => {
                    if !self.open.text.is_empty() {
                        self.open.clock.get_or_insert(CloseClock::at(now, false));
                    }
                }
            }
            // One that stops before it marked anything has marked nothing.
            if self.detector.is_some() || !matches!(mark, Detector::Stopped) {
                self.detector = Some(mark);
            }
            if closed.is_some() {
                return closed;
            }
        }
        None
    }

    /// Pass the marks the track is `sent` up to, then close the utterance whose
    /// close timer was reached at session time `now`. Ask until there
    /// is none.
    pub(crate) fn on_tick(
        &mut self,
        now: Duration,
        sent: TrackAt,
    ) -> Option<(String, UtteranceClose)> {
        self.pass_marks(now, sent).or_else(|| self.take_due(now))
    }

    fn take_due(&mut self, now: Duration) -> Option<(String, UtteranceClose)> {
        let (_, why) = self.next_close().filter(|(at, _)| now >= *at)?;
        self.finish(why)
    }

    /// Take a caption that arrives at session time `now` with the input track
    /// `sent` up to a position. One that is not admitted comes back empty, and
    /// `filter` never sees it. One without spoken words joins the open
    /// utterance, or restarts the quiet after an end of speech, but opens
    /// nothing.
    pub(crate) fn on_caption<W: LiveWire, E>(
        &mut self,
        now: Duration,
        sent: TrackAt,
        out: &mut Tx<W, LiveEvent<E>>,
        filter: impl FnOnce(&mut Tx<W, LiveEvent<E>>) -> FilteredFragment,
    ) -> Result<FilteredFragment, ProviderError> {
        while let Some((text, why)) = self.on_tick(now, sent) {
            out.emit(LiveEvent::PersonSaid { text, why })?;
        }
        let stopped = matches!(self.marks.back(), Some((_, Detector::Stopped)));
        // Words in the grace of an end belong to the speech it ended.
        let marked = match (self.config.admission, self.detector) {
            (CaptionAdmission::Heard { after_end }, Some(Detector::Ended(end))) => {
                sent.0 <= end.0.saturating_add(after_end)
            }
            _ => false,
        };
        let (admitted, reason) = match self.config.admission {
            CaptionAdmission::Every => (true, "every"),
            CaptionAdmission::Heard { .. } => match self.detector {
                None => (true, "unmarked"),
                Some(Detector::Stopped) => (true, "detector_stopped"),
                Some(Detector::Speaking) => (true, "speaking"),
                Some(Detector::Ended(_)) if marked => (true, "within_grace"),
                Some(Detector::Ended(_)) if self.lagging => (true, "detector_lagging"),
                // It stopped, though the track has not reached that point yet.
                Some(Detector::Ended(_)) if stopped => (true, "detector_stopped"),
                Some(Detector::Ended(_)) => (false, "unheard"),
            },
        };
        out.note_with("caption_admission", || {
            serde_json::json!({
                "admitted": admitted,
                "reason": reason,
                "track_ms": u64::try_from(sent.0.as_millis()).unwrap_or(u64::MAX),
            })
        });
        if !admitted {
            return Ok(FilteredFragment::default());
        }
        let caption = filter(out);
        let text = caption.text.trim();
        let open = !self.open.text.is_empty();
        if (open || caption.spoken) && !text.is_empty() {
            if open {
                self.open.text.push(' ');
            }
            self.open.text.push_str(text);
            if !matches!(self.detector, Some(Detector::Speaking)) {
                self.open.clock.get_or_insert(CloseClock::at(now, marked));
            }
        }
        if let Some(clock) = &mut self.open.clock {
            clock.last = now.max(clock.last);
        }
        Ok(caption)
    }

    /// A reply first sounded. It answers the person only if they spoke before.
    pub(crate) fn on_reply_started(&mut self) {
        self.open.answering = !self.open.text.is_empty();
    }

    /// Close any open utterance when a substantive assistant reply starts.
    pub(crate) fn on_substantive_reply(&mut self) -> Option<(String, UtteranceClose)> {
        let answers = self.open.answering && !matches!(self.detector, Some(Detector::Speaking));
        let closes = self.config.close_on_substantive_reply
            && (answers || !self.config.only_answers_close)
            && !self.open.text.is_empty();
        closes.then(|| self.finish(UtteranceClose::Reply)).flatten()
    }

    /// Close any open utterance when the session ends, and settle each end of
    /// speech the track never reached.
    pub(crate) fn on_session_close(
        &mut self,
    ) -> impl Iterator<Item = (String, UtteranceClose)> + use<> {
        let ends = std::mem::take(&mut self.marks).into_iter();
        let ends = ends.filter(|(_, mark)| matches!(mark, Detector::Ended(_)));
        let ends = if self.config.unheard { ends.count() } else { 0 };
        let unsent = std::iter::repeat_n((String::new(), UtteranceClose::Session), ends);
        self.finish(UtteranceClose::Session)
            .into_iter()
            .chain(unsent)
    }

    fn finish(&mut self, why: UtteranceClose) -> Option<(String, UtteranceClose)> {
        let open = std::mem::take(&mut self.open);
        (open.owes_end || !open.text.is_empty()).then_some((open.text, why))
    }
}
