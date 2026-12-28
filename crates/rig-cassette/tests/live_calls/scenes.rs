//! A voice call from the side of the person and their application, as data.
//!
//! A scene is a list of [`Step`]s. A [`Caller`] walks it: it is told each event of
//! the session, says what to do next, and hands out the microphone's sound. It opens
//! no socket and reads no clock, so one scene runs on a fake, a recording or the real
//! provider, and on one socket or on tracks. It knows what the person has heard from
//! [`Playback`], so a cut says how much of its reply was played and not how much came.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;
use std::time::Duration;

use rig_core::kit::call::{Person, Playback, Timeline};
use rig_core::live::{CallEnd, LiveControl, LiveEvent, ReplyStatus};

/// The microphone's frame.
pub const FRAME: Duration = Duration::from_millis(100);

/// Something the person says, as synthetic speech.
#[derive(Clone, PartialEq, Eq)]
pub struct Clip {
    samples: Arc<[i16]>,
    rate: u32,
}

impl std::fmt::Debug for Clip {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Clip({} samples at {} Hz)",
            self.samples.len(),
            self.rate
        )
    }
}

impl Clip {
    /// The samples of a mono PCM16 WAV `file` with a 44-byte header, at `rate`.
    #[must_use]
    pub fn wav(file: &[u8], rate: u32) -> Self {
        let samples = file.get(44..).unwrap_or_default().as_chunks::<2>().0;
        let samples = samples.iter().map(|pair| i16::from_le_bytes(*pair));
        Self {
            samples: samples.collect(),
            rate,
        }
    }

    /// The clip at `rate`, each new sample on the line between its neighbors.
    #[must_use]
    pub fn at(&self, rate: u32) -> Self {
        let (to, of) = (rate as usize, self.rate as usize);
        let line = |at: usize| {
            let (index, rest) = (at * of / to, at * of % to);
            let here = self.samples.get(index).copied().map_or(0, i64::from);
            let next = self.samples.get(index + 1).copied().map_or(here, i64::from);
            let between = here + (next - here) * rest as i64 / to as i64;
            i16::try_from(between).unwrap_or_default()
        };
        Self {
            samples: (0..self.samples.len() * to / of).map(line).collect(),
            rate,
        }
    }
}

/// What the person or their application does, or waits for, before the next step.
#[derive(Clone, Debug, PartialEq)]
pub enum Step {
    /// The person speaks.
    Say(Clip),
    /// A sound that asks for nothing, without `Person::Speaks` or `Person::Asked`.
    Noise {
        /// The sound played on the microphone.
        clip: Clip,
        /// Whether the application's speech detector mistakes it for speech.
        marked: bool,
    },
    /// Continuous looping background sound mixed under everything on the microphone.
    Background(Clip),
    /// The person writes this.
    Write(&'static str),
    /// This much of a reply to the latest question came, however much of it was played.
    Came(Duration),
    /// The person heard this much of the latest reply.
    Heard(Duration),
    /// The reply the person speaks over is cut, or the latest where they do not: at once, or once the provider told
    /// that it hears them.
    Cut {
        /// Wait for the provider.
        once_heard: bool,
    },
    /// The model called a tool. Where it did not, the person asks again.
    Called {
        /// What they say, how long after they fell silent, and how often at most.
        again: Option<(Clip, Duration, u32)>,
    },
    /// This many calls wait for their results.
    Calls(usize),
    /// The application gives the call that came last the first of these results whose
    /// word is in its arguments.
    Give(&'static [(&'static str, &'static str)]),
    /// Time passes.
    Pause(Duration),
    /// The application gives the tool's result.
    Return(String),
    /// The application gives a late tool result if its call is still open, without
    /// clearing what was already said in answer to a newer question.
    ReturnLate(String),
    /// A reply to the latest question or result was said to its end, with sound.
    Answered,
    /// Any of these words was said in answer to the latest question or result, in lower
    /// case: a reply to something else is none.
    Told(&'static [&'static str]),
    /// The application asks for something of its own, by name.
    Ask(&'static str),
    /// The network fails: the link is gone, and neither side said so.
    Lose,
    /// The application ends the call.
    Close,
}

/// What a [`Caller`] wants done now.
#[derive(Clone, Debug, PartialEq)]
pub enum Act {
    /// Nothing for the session: the person began to speak.
    Speaks,
    /// A non-question sound began on the microphone.
    Noise {
        /// Whether the application's detector marks it as speech.
        marked: bool,
    },
    /// Send what the person wrote.
    Write(&'static str),
    /// Cut the reply, of which this much was played.
    Cut {
        /// The reply.
        reply: u64,
        /// What the person heard of it, in whole [`FRAME`]s.
        played: Duration,
    },
    /// Give the tool's result.
    Return {
        /// The reply that called.
        reply: u64,
        /// The call.
        call: String,
        /// The result.
        output: String,
    },
    /// Ask for what [`Step::Ask`] named.
    Ask(&'static str),
    /// Drop the link.
    Lose,
    /// Close the session.
    Close,
}

impl Act {
    /// The command to send, unless it is none or one only the owner knows.
    #[must_use]
    pub fn control<C>(self) -> Option<LiveControl<C>> {
        match self {
            Self::Cut { reply, played } => Some(LiveControl::Cut { reply, played }),
            Self::Return {
                reply,
                call,
                output,
            } => Some(LiveControl::ToolResult {
                reply,
                call,
                output,
            }),
            Self::Write(text) => Some(LiveControl::Text(text.to_owned())),
            Self::Close => Some(LiveControl::Close),
            Self::Speaks | Self::Noise { .. } | Self::Ask(_) | Self::Lose => None,
        }
    }
}

/// What came of one reply.
#[derive(Clone, Debug, Default)]
struct Reply {
    /// What was said since the latest question or result.
    words: String,
    came: Duration,
    /// Sound came since the latest question or result.
    answers: bool,
    said: bool,
}

/// The person on the line and their application, walking a scene.
#[derive(Debug, Default)]
pub struct Caller {
    steps: VecDeque<Step>,
    /// What happened so far, for the laws to judge.
    pub timeline: Timeline,
    playback: Playback,
    replies: BTreeMap<u64, Reply>,
    /// The latest reply that began before the person last spoke.
    before: u64,
    /// The provider told that it hears the person.
    heard: bool,
    tool: Option<(u64, String)>,
    /// Every call that waits, with its arguments, in the order they came.
    calls: Vec<(u64, String, String)>,
    /// The result given, for a call the model makes again where the provider withdrew
    /// the one it answered.
    result: Option<String>,
    microphone: VecDeque<Vec<i16>>,
    speaking: bool,
    noise: bool,
    noise_marked: bool,
    background: Option<(Arc<[i16]>, usize, usize)>,
    /// Since when the person has been silent.
    silent: Duration,
    /// How often they asked again.
    again: u32,
    /// When the step in progress began.
    since: Option<Duration>,
    ready: bool,
    closing: bool,
}

impl Caller {
    /// A caller at the start of the scene `steps`.
    #[must_use]
    pub fn new(steps: impl IntoIterator<Item = Step>) -> Self {
        Self {
            steps: steps.into_iter().collect(),
            ..Self::default()
        }
    }

    /// The step in progress, or none once the scene was walked to its end.
    #[must_use]
    pub fn step(&self) -> Option<&Step> {
        self.steps.front()
    }

    /// Whether the microphone runs: from the ready session to the close.
    #[must_use]
    pub fn listens(&self) -> bool {
        self.ready && !self.closing
    }

    /// The session told `event` at `now`.
    pub fn told(&mut self, now: Duration, event: LiveEvent<()>) {
        self.timeline.told(now, event.clone());
        if matches!(event, LiveEvent::Ready { .. }) {
            self.timeline.person(now, Person::Listens);
        }
        self.learns(now, &event);
    }

    /// Something told at `now` that is not on this caller's timeline, as where another
    /// session of the same call is the one that answers its tools.
    pub fn learns(&mut self, now: Duration, event: &LiveEvent<()>) {
        match event {
            LiveEvent::Ready { .. } => (self.ready, self.silent) = (true, now),
            LiveEvent::ReplyStarted { reply } => {
                self.replies.insert(*reply, Reply::default());
            }
            LiveEvent::Audio(chunk) => {
                let length = chunk.format.duration(chunk.data.len() as u64);
                self.playback.queue(now, chunk.reply, length);
                if let Some(reply) = self.replies.get_mut(&chunk.reply) {
                    (reply.came, reply.answers) = (chunk.at + length, true);
                }
            }
            LiveEvent::ReplyEnded { reply, status, .. } => {
                if let Some(reply) = self.replies.get_mut(reply) {
                    reply.said = *status == ReplyStatus::Completed;
                }
            }
            LiveEvent::Said {
                reply, text, done, ..
            } => {
                // A whole transcript repeats its pieces.
                if let (Some(reply), false) = (self.replies.get_mut(reply), *done) {
                    reply.words.push_str(&text.to_lowercase());
                }
            }
            LiveEvent::PersonStarted { .. } => self.heard = true,
            LiveEvent::ToolCall {
                reply,
                call,
                arguments,
                ..
            } => {
                self.tool = Some((*reply, call.clone()));
                self.calls.push((*reply, call.clone(), arguments.clone()));
            }
            LiveEvent::ToolCallEnded {
                call,
                end: CallEnd::Closed { .. },
                ..
            } => {
                self.tool.take_if(|(_, waits)| waits == call);
                self.calls.retain(|(_, waits, _)| waits != call);
            }
            _ => {}
        }
    }

    /// The person's next [`FRAME`] of sound at `now`, or none while they are silent.
    /// Take one a frame while the caller [`listens`](Self::listens).
    pub fn microphone(&mut self, now: Duration) -> Option<Vec<i16>> {
        let mut frame = self.microphone.pop_front();
        if frame.is_none() {
            if std::mem::take(&mut self.speaking) {
                self.silent = now;
                self.timeline.person(now, Person::Asked);
            }
            if std::mem::take(&mut self.noise) {
                self.noise_marked = false;
            }
        }
        if let Some((samples, cursor, frame_len)) = &mut self.background
            && !samples.is_empty()
        {
            let mut bg = Vec::with_capacity(*frame_len);
            for _ in 0..*frame_len {
                if let Some(&sample) = samples.get(*cursor) {
                    bg.push(sample);
                }
                *cursor = (*cursor + 1) % samples.len();
            }
            frame = Some(match frame {
                Some(fg) => {
                    let mut mixed = Vec::with_capacity(fg.len().max(bg.len()));
                    for i in 0..fg.len().max(bg.len()) {
                        let a = fg.get(i).copied().unwrap_or(0);
                        let b = bg.get(i).copied().unwrap_or(0);
                        mixed.push(a.saturating_add(b));
                    }
                    mixed
                }
                None => bg,
            });
        }
        frame
    }

    /// The person gives up at `now` and leaves the scene where it is.
    pub fn hangs_up(&mut self, now: Duration) {
        self.closing = true;
        self.timeline.person(now, Person::HangsUp);
    }

    /// Whether the person is in the middle of saying something.
    #[must_use]
    pub fn speaks(&self) -> bool {
        self.speaking
    }

    /// Whether a non-question noise clip is playing.
    #[must_use]
    pub fn making_noise(&self) -> bool {
        self.noise
    }

    /// Whether the application's detector considers the person to be speaking.
    #[must_use]
    pub fn marks_speech(&self) -> bool {
        self.speaking || (self.noise && self.noise_marked)
    }

    fn enqueue(&mut self, clip: &Clip) {
        let frame = (clip.rate / 10) as usize;
        self.microphone = clip
            .samples
            .chunks(frame.max(1))
            .map(<[i16]>::to_vec)
            .collect();
    }

    fn say(&mut self, now: Duration, clip: &Clip) {
        self.enqueue(clip);
        (self.speaking, self.noise, self.noise_marked, self.heard) = (true, false, false, false);
        self.before = self.replies.keys().next_back().copied().unwrap_or(0);
        self.timeline.person(now, Person::Speaks);
    }

    fn play_noise(&mut self, clip: &Clip, marked: bool) {
        self.enqueue(clip);
        (self.speaking, self.noise, self.noise_marked, self.heard) = (false, true, marked, false);
    }

    /// What was said until now answers nothing that is asked or given from here on.
    fn asks_anew(&mut self) {
        self.before = 0;
        for reply in self.replies.values_mut() {
            (reply.answers, reply.said) = (false, false);
            reply.words.clear();
        }
    }

    /// What to do at `now`, or none until something more happens. Call it again
    /// after each act: several can be due at once.
    pub fn next(&mut self, now: Duration) -> Option<Act> {
        while self.ready {
            let since = *self.since.get_or_insert(now);
            let act = match self.steps.front()?.clone() {
                Step::Say(clip) => {
                    self.say(now, &clip);
                    Some(Act::Speaks)
                }
                Step::Noise { clip, marked } => {
                    self.play_noise(&clip, marked);
                    Some(Act::Noise { marked })
                }
                Step::Background(clip) => {
                    let frame = (clip.rate / 10).max(1) as usize;
                    self.background = Some((clip.samples, 0, frame));
                    None
                }
                Step::Write(text) => {
                    self.asks_anew();
                    self.before = self.replies.keys().next_back().copied().unwrap_or(0);
                    self.timeline.person(now, Person::Asked);
                    Some(Act::Write(text))
                }
                Step::Came(sound) => {
                    let answers = self.replies.range(self.before + 1..).next_back();
                    if answers.is_none_or(|(_, reply)| reply.came < sound) {
                        return None;
                    }
                    None
                }
                Step::Heard(sound) => {
                    let latest = self.replies.keys().next_back().copied()?;
                    if self.playback.heard(now, latest) < sound {
                        return None;
                    }
                    None
                }
                Step::Cut { once_heard: true } if !self.heard => return None,
                Step::Cut { .. } => {
                    let latest = self.replies.keys().next_back().copied();
                    let reply = match self.before {
                        0 => latest.unwrap_or(0),
                        before => before,
                    };
                    // A player knows its place by the frames it has played.
                    let heard = self.playback.heard(now, reply);
                    let frames = heard.as_millis() / FRAME.as_millis();
                    let played = FRAME * u32::try_from(frames).unwrap_or(u32::MAX);
                    self.playback.cut(now, reply);
                    Some(Act::Cut { reply, played })
                }
                Step::Called { again } => {
                    if self.tool.is_none() {
                        let (clip, after, most) = again?;
                        let waited = now.saturating_sub(self.silent.max(since));
                        if self.speaking || waited <= after || self.again == most {
                            return None;
                        }
                        self.again += 1;
                        self.say(now, &clip);
                        return Some(Act::Speaks);
                    }
                    None
                }
                Step::Calls(many) if self.calls.len() < many => return None,
                Step::Calls(_) => None,
                Step::Give(results) => {
                    let (reply, call, arguments) = self.calls.pop()?;
                    self.tool = None;
                    self.asks_anew();
                    let known = |(word, _): &&(&str, &str)| arguments.contains(word);
                    let output = results
                        .iter()
                        .find(known)
                        .map_or("{}", |(_, result)| result);
                    let output = output.to_owned();
                    Some(Act::Return {
                        reply,
                        call,
                        output,
                    })
                }
                Step::Pause(time) if now < since + time => return None,
                Step::Pause(_) => None,
                Step::Return(output) => {
                    let (reply, call) = self.tool.take()?;
                    self.calls.retain(|(_, waits, _)| *waits != call);
                    self.result = Some(output.clone());
                    // The answer may come in any reply, the one that called too.
                    self.asks_anew();
                    Some(Act::Return {
                        reply,
                        call,
                        output,
                    })
                }
                Step::ReturnLate(output) => {
                    if let Some((reply, call)) = self.tool.take() {
                        self.calls.retain(|(_, waits, _)| *waits != call);
                        Some(Act::Return {
                            reply,
                            call,
                            output,
                        })
                    } else {
                        None
                    }
                }
                Step::Answered | Step::Told(_) if self.tool.is_some() && self.result.is_some() => {
                    let output = self.result.clone()?;
                    self.steps.push_front(Step::Return(output));
                    continue;
                }
                Step::Answered => {
                    let mut replies = self.replies.range(self.before + 1..);
                    if !replies.any(|(_, reply)| reply.said && reply.answers) {
                        return None;
                    }
                    None
                }
                Step::Told(words) => {
                    let mut replies = self.replies.range(self.before + 1..);
                    let told = |reply: &Reply| words.iter().any(|word| reply.words.contains(word));
                    if !replies.any(|(_, reply)| told(reply)) {
                        return None;
                    }
                    None
                }
                Step::Ask(name) => Some(Act::Ask(name)),
                Step::Lose => Some(Act::Lose),
                Step::Close => {
                    self.closing = true;
                    Some(Act::Close)
                }
            };
            self.steps.pop_front();
            self.since = None;
            if act.is_some() {
                return act;
            }
        }
        None
    }
}
