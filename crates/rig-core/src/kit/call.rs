//! A voice call as one [`Timeline`] of facts, and the [`LAWS`] every call
//! keeps, on any provider and whoever plays it: a fake, a tape or the real
//! one. A law reads the timeline and nothing else.
//!
//! ```
//! use std::time::Duration;
//! use rig_core::kit::call::{LAWS, Timeline, Verdict};
//! use rig_core::live::{LiveEvent, ReplyEndReason, ReplyStatus};
//!
//! let mut call = Timeline::default();
//! call.told(Duration::ZERO, LiveEvent::Ready {
//!     session: None,
//!     model: "voice".into(),
//!     input: None,
//!     output: None,
//! });
//! call.told(Duration::ZERO, LiveEvent::ReplyStarted { reply: 1 });
//! let (status, why) = (ReplyStatus::Completed, ReplyEndReason::Provider);
//! call.told(Duration::ZERO, LiveEvent::ReplyEnded { reply: 2, status, why });
//! let broken = call.judge().filter(|(_, verdict)| verdict.is_broken());
//! assert_eq!(broken.map(|(law, _)| law.id).collect::<Vec<_>>(), ["reply-closes"]);
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Debug;
use std::ops::ControlFlow::{self, Break, Continue};
use std::time::Duration;

use crate::live::{
    Activity, CallClosed, CallEnd, CommandId, ErrorClass, LiveControl, LiveError, LiveEvent,
    ReplyEndReason, ReplyStatus, UtteranceClose,
};

/// What the application asked of the session.
#[derive(Clone, Debug, PartialEq)]
pub enum Asked {
    /// Text from the person.
    Text,
    /// Stop a reply, of which the person heard this much.
    Cut(u64, Duration),
    /// The result of a tool call: its reply and its id.
    ToolResult(u64, String),
    /// A provider's own control, by its name.
    Native(String),
    /// End the session.
    Close,
}

/// What the person on the line really did, whatever the provider noticed of it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Person {
    /// They listen: from here on, what comes is played to them in real time.
    Listens,
    /// They began to speak.
    Speaks,
    /// They finished something that wants an answer.
    Asked,
    /// They waited for nothing any more, and left. Silence is no fact of its own: a
    /// call that ends in it is judged by when the person gave up.
    HangsUp,
}

/// One thing that happened in a call.
#[derive(Clone, Debug, PartialEq)]
pub enum Fact {
    /// The session told the application.
    Told(LiveEvent<()>),
    /// The application asked the session.
    Asked(CommandId, Asked),
    /// The application's speech detector marked the person's track.
    Marked(Activity),
    /// The person did this.
    Person(Person),
    /// The session is over, with the error that ended it, if one did.
    Over(Option<String>),
}

/// What happened in one call, in the order the application saw it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Timeline(pub Vec<(Duration, Fact)>);

/// What a [`Law`] says of a timeline.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Verdict {
    /// It holds, and the call put it to the test.
    Kept,
    /// Nothing in the call puts it to the test.
    Untested,
    /// The fact at this index breaks it.
    Broken(usize, String),
}

impl Verdict {
    /// Whether the law was broken.
    #[must_use]
    pub fn is_broken(&self) -> bool {
        matches!(self, Self::Broken(..))
    }
}

/// Something true of every call.
pub struct Law {
    /// Its name.
    pub id: &'static str,
    /// What it says.
    pub says: &'static str,
    /// Reads one fact at a time: whether it put the law to the test, or why it
    /// breaks the law.
    reads: fn(&mut Seen, &Fact) -> ControlFlow<String, bool>,
}

impl Timeline {
    /// The session told `event` at `at`.
    pub fn told(&mut self, at: Duration, event: LiveEvent<()>) {
        self.0.push((at, Fact::Told(event)));
    }

    /// The application asked for `what` as `command` at `at`.
    pub fn asked(&mut self, at: Duration, command: CommandId, what: Asked) {
        self.0.push((at, Fact::Asked(command, what)));
    }

    /// The application's detector marked the track at `at`.
    pub fn marked(&mut self, at: Duration, activity: Activity) {
        self.0.push((at, Fact::Marked(activity)));
    }

    /// The person did `what` at `at`.
    pub fn person(&mut self, at: Duration, what: Person) {
        self.0.push((at, Fact::Person(what)));
    }

    /// The session ended at `at`, with `error` if one ended it. Only the first
    /// end counts.
    pub fn over(&mut self, at: Duration, error: Option<String>) {
        if !self.0.iter().any(|(_, fact)| matches!(fact, Fact::Over(_))) {
            self.0.push((at, Fact::Over(error)));
        }
    }

    /// What each of the [`LAWS`] says of this call.
    pub fn judge(&self) -> impl Iterator<Item = (&'static Law, Verdict)> + '_ {
        LAWS.iter().map(|law| (law, law.judge(self)))
    }
}

impl Law {
    /// What the law says of `call`.
    #[must_use]
    pub fn judge(&self, call: &Timeline) -> Verdict {
        let (mut seen, mut tested) = (Seen::default(), false);
        for (index, (at, fact)) in call.0.iter().enumerate() {
            seen.now = *at;
            match (self.reads)(&mut seen, fact) {
                Continue(tests) => tested |= tests,
                Break(why) => return Verdict::Broken(index, why),
            }
            seen.take(fact);
        }
        match tested {
            true => Verdict::Kept,
            false => Verdict::Untested,
        }
    }
}

/// What a person hears of a call: sound waits until what came before it was
/// played, plays in real time, and stops where its reply is cut.
///
/// ```
/// use std::time::Duration;
/// use rig_core::kit::call::Playback;
///
/// let ms = Duration::from_millis;
/// let mut playback = Playback::default();
/// // Two seconds of a reply that came at once.
/// playback.queue(ms(100), 1, ms(2_000));
/// assert_eq!(playback.heard(ms(600), 1), ms(500));
/// playback.cut(ms(600), 1);
/// assert_eq!(playback.heard(ms(5_000), 1), ms(500));
/// ```
#[derive(Clone, Debug, Default)]
pub struct Playback {
    /// Each sound's reply, and when it starts and ends, in order.
    sounds: Vec<(u64, Duration, Duration)>,
}

impl Playback {
    /// `length` of sound of `reply` came at `now`.
    pub fn queue(&mut self, now: Duration, reply: u64, length: Duration) {
        let start = self.ends().max(now);
        self.sounds.push((reply, start, start + length));
    }

    /// `reply` was cut at `now`: what is left of it is not played, and what waits
    /// behind it moves up.
    pub fn cut(&mut self, now: Duration, reply: u64) {
        let mut free = now;
        self.sounds.retain_mut(|(of, start, end)| {
            if *end <= now {
                return true;
            }
            if *of == reply {
                *end = now;
                return *start < now;
            }
            if *start >= now {
                (*start, *end) = (free, free + (*end - *start));
            }
            free = *end;
            true
        });
    }

    /// How much of `reply` was played by `now`.
    #[must_use]
    pub fn heard(&self, now: Duration, reply: u64) -> Duration {
        let of = self.sounds.iter().filter(|(of, ..)| *of == reply);
        of.map(|(_, start, end)| now.min(*end).saturating_sub(*start))
            .sum()
    }

    /// When everything that came was played.
    #[must_use]
    pub fn ends(&self) -> Duration {
        self.sounds.last().map_or(Duration::ZERO, |(.., end)| *end)
    }
}

/// How far a position the application names may lie from what was played: it
/// plays in frames, and learns of each a moment later.
const FRAME: Duration = Duration::from_millis(100);

/// The longest a person who asked something waits for a sound.
const DEAD_AIR: Duration = Duration::from_secs(10);

/// The longest a result that waits for nothing but the person stays here, once nobody
/// speaks: a machine may wait two minutes for the end of speech, and five seconds for an answer.
const HELD: Duration = Duration::from_secs(130);

/// What came before the fact a law reads.
#[derive(Default)]
struct Seen {
    /// When the fact that is read happened.
    now: Duration,
    /// What the person hears, once they listen.
    playback: Option<Playback>,
    /// The replies that were said to their end.
    completed: BTreeSet<u64>,
    /// Since when the person has waited for an answer.
    owed: Option<Duration>,
    /// The person speaks, or has left.
    speaks: bool,
    /// How many things were asked that no reply began to answer. One reply may answer
    /// several, so there may be fewer left than this.
    asks: usize,
    /// The latest reply ended where its provider said so, and was not cut.
    said: bool,
    /// The results the application gave, and when.
    given: BTreeMap<(u64, String), Duration>,
    /// When anybody last spoke, or a reply began or ended.
    stirred: Duration,
    ready: bool,
    /// Each reply that began, and whether it is still open.
    replies: BTreeMap<u64, bool>,
    /// The replies that were cut, by either side.
    cut: BTreeSet<u64>,
    /// The bytes of sound each reply gave: summed durations would round apart.
    sound: BTreeMap<u64, u64>,
    /// Each tool call announced, and how it ended, if it did.
    calls: BTreeMap<(u64, String), Option<CallEnd>>,
    /// Each command asked, and whether its answer was told.
    commands: BTreeMap<CommandId, (Asked, bool)>,
    /// A detector marked an end of speech.
    end_marked: bool,
    /// The provider said that the session ended.
    ended: bool,
    /// Something that ends a session came: a close, its end, or a fatal error.
    ending: bool,
    /// A refusal that ends the session, which the session's own error must follow.
    drained: Option<LiveError>,
    over: bool,
}

fn fatal(error: &LiveError) -> bool {
    matches!(
        error,
        LiveError::Provider {
            class: ErrorClass::EndsSession,
            ..
        } | LiveError::Closed { .. }
    )
}

impl Asked {
    /// What `control` asks.
    pub fn of<C: Debug>(control: &LiveControl<C>) -> Self {
        match control {
            LiveControl::Text(_) => Self::Text,
            LiveControl::Cut { reply, played } => Self::Cut(*reply, *played),
            LiveControl::ToolResult { reply, call, .. } => Self::ToolResult(*reply, call.clone()),
            LiveControl::Native(native) => {
                let name = format!("{native:?}");
                let end = name.find(|c: char| !c.is_alphanumeric());
                Self::Native(name.split_at(end.unwrap_or(name.len())).0.to_owned())
            }
            LiveControl::Close => Self::Close,
        }
    }

    fn closes(&self) -> bool {
        matches!(self, Self::Close)
            || matches!(self, Self::Native(name) if name.starts_with("Close"))
    }
}

impl Seen {
    /// Whether `reply` was said to its end and all of it was played. One that was cut
    /// was not, though nothing of it is left to play.
    fn heard_out(&self, reply: u64) -> bool {
        let whole = |playback: &Playback| {
            let all = playback.heard(Duration::MAX, reply);
            !all.is_zero() && playback.heard(self.now, reply) == all
        };
        self.completed.contains(&reply)
            && !self.cut.contains(&reply)
            && self.playback.as_ref().is_some_and(whole)
    }

    /// When the sound of a reply that is still open ran out, if one did and nobody
    /// has cut it, answered it or is at work for it.
    fn broke_off(&self) -> Option<Duration> {
        let playback = self.playback.as_ref()?;
        let (reply, open) = self.replies.iter().next_back()?;
        let works = self.calls.values().any(Option::is_none);
        let waits = *open && !self.cut.contains(reply) && !works && !self.ending;
        let heard = !playback.heard(Duration::MAX, *reply).is_zero();
        (waits && heard && !self.speaks).then(|| playback.ends())
    }

    /// A result that was given and has not gone, though nothing holds it.
    fn stuck(&self) -> Option<&(u64, String)> {
        if self.speaks {
            return None;
        }
        let open = |call: &(u64, String)| matches!(self.calls.get(call), Some(None));
        let waits = |reply: u64| {
            let mut calls = self.calls.iter().filter(|((of, _), _)| *of == reply);
            calls.any(|(call, end)| end.is_none() && !self.given.contains_key(call))
        };
        let late = |at: Duration| self.now.saturating_sub(at.max(self.stirred)) > HELD;
        let mut given = self.given.iter();
        let stuck = given.find(|(call, at)| open(call) && late(**at) && !waits(call.0));
        stuck.map(|(call, _)| call)
    }

    /// Follows what is asked and what may answer it.
    fn follow(&mut self, fact: &Fact) {
        match fact {
            Fact::Asked(_, Asked::ToolResult(reply, call)) => {
                self.given.insert((*reply, call.clone()), self.now);
            }
            Fact::Asked(_, Asked::Text | Asked::Native(_))
            | Fact::Told(LiveEvent::ToolCallEnded { .. }) => {
                self.asks += 1;
            }
            Fact::Told(LiveEvent::ReplyStarted { .. }) => {
                self.asks = self.asks.saturating_sub(1);
                self.said = false;
            }
            Fact::Told(LiveEvent::ReplyEnded { status, why, .. }) => {
                self.said = *status == ReplyStatus::Completed && *why == ReplyEndReason::Provider;
            }
            Fact::Person(Person::Asked) => self.asks += 1,
            // The provider takes a noise for a question, or splits a long turn in two.
            Fact::Told(LiveEvent::PersonStarted { .. }) if !self.speaks => self.asks += 1,
            Fact::Told(LiveEvent::PersonStopped) if self.speaks => self.asks += 1,
            _ => {}
        }
        if matches!(
            fact,
            Fact::Person(_)
                | Fact::Marked(_)
                | Fact::Told(
                    LiveEvent::PersonStarted { .. }
                        | LiveEvent::PersonStopped
                        | LiveEvent::ReplyStarted { .. }
                        | LiveEvent::ReplyEnded { .. }
                        | LiveEvent::Audio(_)
                )
        ) {
            self.stirred = self.now;
        }
    }

    /// Follows who waits for whom.
    fn wait(&mut self, fact: &Fact) {
        self.owed = match fact {
            Fact::Person(Person::Asked) => Some(self.now),
            // The answer to a tool is on its way to the model, which now has the turn, unless
            // it still waits for another.
            Fact::Told(LiveEvent::ToolCallEnded {
                reply,
                call,
                end: CallEnd::Queued,
            }) => {
                let mut others = self.calls.iter().filter(|((_, of), _)| of != call);
                let waits = others.any(|((of, _), end)| of == reply && end.is_none());
                (!waits).then_some(self.now)
            }
            Fact::Told(LiveEvent::Audio(chunk)) if chunk.data.iter().any(|byte| *byte != 0) => None,
            Fact::Person(Person::Speaks | Person::HangsUp)
            | Fact::Told(LiveEvent::ToolCall { .. }) => None,
            _ if self.ending || self.ended => None,
            _ => return,
        };
    }

    fn take(&mut self, fact: &Fact) {
        self.wait(fact);
        self.follow(fact);
        match fact {
            Fact::Person(Person::Listens) => self.playback = Some(Playback::default()),
            Fact::Person(what) => self.speaks = *what != Person::Asked,
            Fact::Told(event) => match event {
                LiveEvent::Ready { .. } => self.ready = true,
                LiveEvent::ReplyStarted { reply } => {
                    self.replies.insert(*reply, true);
                }
                LiveEvent::ReplyEnded { reply, status, .. } => {
                    self.replies.insert(*reply, false);
                    match status {
                        ReplyStatus::Cut => {
                            self.cut.insert(*reply);
                        }
                        ReplyStatus::Completed => {
                            self.completed.insert(*reply);
                        }
                        _ => {}
                    }
                }
                LiveEvent::Audio(chunk) => {
                    let length = chunk.data.len() as u64;
                    *self.sound.entry(chunk.reply).or_default() += length;
                    if let Some(playback) = &mut self.playback {
                        playback.queue(self.now, chunk.reply, chunk.format.duration(length));
                    }
                }
                LiveEvent::ToolCall { reply, call, .. } => {
                    self.calls.insert((*reply, call.clone()), None);
                }
                LiveEvent::ToolCallEnded { reply, call, end } => {
                    self.calls.insert((*reply, call.clone()), Some(end.clone()));
                }
                LiveEvent::Accepted { command, .. } | LiveEvent::Refused { command, .. } => {
                    let Some((asked, told)) = self.commands.get_mut(command) else {
                        return;
                    };
                    *told = true;
                    if let LiveEvent::Refused { error, .. } = event {
                        // A cut that was refused cut nothing.
                        if let Asked::Cut(reply, _) = asked {
                            self.cut.remove(reply);
                        }
                        if fatal(error) {
                            self.drained = (!asked.closes()).then(|| error.clone());
                            self.ending = true;
                        }
                    }
                }
                LiveEvent::Ended(_) => (self.ended, self.ending) = (true, true),
                LiveEvent::Error(error) if fatal(error) => {
                    (self.ending, self.drained) = (true, None);
                }
                _ => {}
            },
            Fact::Asked(command, asked) => {
                if let Asked::Cut(reply, _) = asked {
                    self.cut.insert(*reply);
                    if let Some(playback) = &mut self.playback {
                        playback.cut(self.now, *reply);
                    }
                }
                self.ending |= asked.closes();
                self.commands.insert(*command, (asked.clone(), false));
            }
            Fact::Marked(Activity::Ended | Activity::EndedAt(_)) => self.end_marked = true,
            Fact::Marked(_) => {}
            Fact::Over(_) => self.over = true,
        }
    }
}

/// The laws every call keeps.
pub const LAWS: &[Law] = &[
    Law {
        id: "ready-first",
        says: "A session is ready once, before it hears, speaks or calls a tool",
        reads: |seen, fact| match fact {
            Fact::Told(LiveEvent::Ready { .. }) if seen.ready => Break("ready again".into()),
            Fact::Told(LiveEvent::Ready { .. }) => Continue(true),
            Fact::Told(
                LiveEvent::ReplyStarted { .. }
                | LiveEvent::Audio(_)
                | LiveEvent::Said { .. }
                | LiveEvent::Heard { .. }
                | LiveEvent::PersonSaid { .. }
                | LiveEvent::ToolCall { .. },
            ) if !seen.ready => Break("before the session was ready".into()),
            _ => Continue(false),
        },
    },
    Law {
        id: "reply-closes",
        says: "Replies are numbered in order from 1, and each ends once, before the session does",
        reads: |seen, fact| match fact {
            Fact::Told(LiveEvent::ReplyStarted { reply }) => {
                match seen.replies.keys().next_back().map_or(1, |last| last + 1) {
                    next if next == *reply => Continue(true),
                    next => Break(format!("reply {reply} began where {next} was next")),
                }
            }
            Fact::Told(LiveEvent::ReplyEnded { reply, .. }) => match seen.replies.get(reply) {
                Some(true) => Continue(true),
                Some(false) => Break(format!("reply {reply} ended again")),
                None => Break(format!("reply {reply} ended and never began")),
            },
            Fact::Over(_) => match seen.replies.iter().find(|(_, open)| **open) {
                Some((reply, _)) => Break(format!("reply {reply} never ended")),
                None => Continue(false),
            },
            _ => Continue(false),
        },
    },
    Law {
        id: "sound-has-a-home",
        says: "Every sound is of a reply that began and has not ended",
        reads: |seen, fact| match fact {
            Fact::Told(LiveEvent::Audio(chunk)) => match seen.replies.get(&chunk.reply) {
                Some(true) => Continue(true),
                Some(false) => Break(format!("sound of reply {}, which ended", chunk.reply)),
                None => Break(format!("sound of reply {}, which never began", chunk.reply)),
            },
            _ => Continue(false),
        },
    },
    Law {
        id: "sound-is-whole",
        says: "The sounds of a reply follow each other with no gap and no overlap",
        reads: |seen, fact| match fact {
            Fact::Told(LiveEvent::Audio(chunk)) => {
                let before = seen.sound.get(&chunk.reply).copied().unwrap_or_default();
                let next = chunk.format.duration(before);
                match chunk.at == next {
                    true => Continue(true),
                    false => Break(format!("sound at {:?} where {next:?} was next", chunk.at)),
                }
            }
            _ => Continue(false),
        },
    },
    Law {
        id: "cut-means-quiet",
        says: "A reply that was cut gives no more sound and calls no more tools",
        reads: |seen, fact| match fact {
            Fact::Told(LiveEvent::Audio(chunk)) if seen.cut.contains(&chunk.reply) => {
                Break(format!("sound of reply {}, which was cut", chunk.reply))
            }
            Fact::Told(LiveEvent::ToolCall { reply, .. }) if seen.cut.contains(reply) => {
                Break(format!("a tool call of reply {reply}, which was cut"))
            }
            Fact::Asked(_, Asked::Cut(..)) => Continue(true),
            _ => Continue(false),
        },
    },
    Law {
        id: "cut-is-honest",
        says: "A cut says how much of its reply was played to the person",
        reads: |seen, fact| match (fact, &seen.playback) {
            // A second cut of a reply does nothing.
            (Fact::Asked(_, Asked::Cut(reply, played)), Some(playback))
                if !seen.cut.contains(reply) =>
            {
                let heard = playback.heard(seen.now, *reply);
                match heard.abs_diff(*played) <= FRAME {
                    true => Continue(true),
                    false => Break(format!("cut at {played:?}, and {heard:?} was heard")),
                }
            }
            _ => Continue(false),
        },
    },
    Law {
        id: "no-false-cut",
        says: "No reply that the person heard to its end is told or asked to be cut",
        reads: |seen, fact| match fact {
            Fact::Asked(_, Asked::Cut(reply, _))
            | Fact::Told(LiveEvent::Truncated { reply, .. })
                if seen.playback.is_some() =>
            {
                match seen.heard_out(*reply) {
                    true => Break(format!("reply {reply} had been heard to its end")),
                    false => Continue(true),
                }
            }
            _ => Continue(false),
        },
    },
    Law {
        id: "no-dead-air",
        says: "A person who asked, or who hears a reply break off, hears more or the session \
            ends within ten seconds",
        reads: |seen, fact| match (seen.owed.or_else(|| seen.broke_off()), &seen.playback) {
            (Some(since), Some(_)) if seen.now.saturating_sub(since) > DEAD_AIR => {
                Break(format!("silence since {since:?}"))
            }
            (Some(_), Some(_)) => Continue(matches!(fact, Fact::Told(LiveEvent::Audio(_)))),
            _ => Continue(false),
        },
    },
    Law {
        id: "answers-once",
        says: "After a reply that was said to its end, another begins only where something asked \
            is left to answer",
        reads: |seen, fact| match fact {
            Fact::Told(LiveEvent::ReplyStarted { reply }) if seen.playback.is_some() => {
                match seen.said && seen.asks == 0 {
                    true => Break(format!("reply {reply} answers nothing new")),
                    false => Continue(seen.said),
                }
            }
            _ => Continue(false),
        },
    },
    Law {
        id: "result-goes",
        says: "A tool's result goes once nobody speaks, unless its reply waits for another",
        reads: |seen, fact| match (seen.stuck(), fact) {
            (Some((_, call)), _) if !seen.ending => {
                Break(format!("the result of {call} never went"))
            }
            (_, Fact::Told(LiveEvent::ToolCallEnded { reply, call, end })) => {
                let given = seen.given.contains_key(&(*reply, call.clone()));
                Continue(given && *end == CallEnd::Queued)
            }
            _ => Continue(false),
        },
    },
    Law {
        id: "call-ends-once",
        says: "A tool call is announced once, by an open reply, and ends once, before the session does",
        reads: |seen, fact| match fact {
            Fact::Told(LiveEvent::ToolCall { reply, call, .. }) => {
                if seen.calls.contains_key(&(*reply, call.clone())) {
                    return Break(format!("call {call} was announced again"));
                }
                match seen.replies.get(reply) {
                    Some(true) => Continue(true),
                    _ => Break(format!("call {call} of reply {reply}, which is not open")),
                }
            }
            Fact::Told(LiveEvent::ToolCallEnded { reply, call, .. }) => {
                match seen.calls.get(&(*reply, call.clone())) {
                    Some(None) => Continue(true),
                    Some(Some(_)) => Break(format!("call {call} ended again")),
                    None => Break(format!("call {call} ended and was never announced")),
                }
            }
            Fact::Over(_) => match seen.calls.iter().find(|(_, end)| end.is_none()) {
                Some(((_, call), _)) => Break(format!("call {call} never ended")),
                None => Continue(false),
            },
            _ => Continue(false),
        },
    },
    Law {
        id: "answer-is-awaited",
        says: "A tool call still takes its answer after its reply ended, unless the reply was cut",
        reads: |seen, fact| {
            let Fact::Told(LiveEvent::Refused { command, error }) = fact else {
                return Continue(matches!(
                    fact,
                    Fact::Told(LiveEvent::ToolCallEnded {
                        end: CallEnd::Queued,
                        ..
                    })
                ));
            };
            let Some((Asked::ToolResult(reply, call), _)) = seen.commands.get(command) else {
                return Continue(false);
            };
            let closed = match seen.calls.get(&(*reply, call.clone())) {
                Some(Some(CallEnd::Closed { why, .. })) => *why == CallClosed::ReplyEnded,
                _ => false,
            };
            match closed && !seen.cut.contains(reply) {
                true => Break(format!("the answer to {call} was refused: {error}")),
                false => Continue(false),
            }
        },
    },
    Law {
        id: "command-told-once",
        says: "An answer names a command that was asked, and a command is answered at most once",
        reads: |seen, fact| match fact {
            Fact::Told(
                LiveEvent::Accepted { command, .. } | LiveEvent::Refused { command, .. },
            ) => match seen.commands.get(command) {
                Some((_, false)) => Continue(true),
                Some((asked, true)) => Break(format!("{asked:?} was answered again")),
                None => Break(format!("{command:?} was never asked")),
            },
            _ => Continue(false),
        },
    },
    Law {
        id: "refusal-is-local",
        says: "A refused command ends no session, unless it was to close it",
        reads: |seen, fact| match (fact, &seen.drained) {
            (Fact::Told(LiveEvent::Refused { .. }), _) => Continue(true),
            // An error that ends the session refuses what still waits, then tells itself.
            (Fact::Over(_) | Fact::Asked(..), Some(error)) => {
                Break(format!("a refusal ended the session: {error}"))
            }
            _ => Continue(false),
        },
    },
    Law {
        id: "one-end",
        says: "A session ends once, for a reason that was told, and says and does nothing after it",
        reads: |seen, fact| match fact {
            Fact::Over(None) if !seen.ending => Break("the session ended for no reason".into()),
            Fact::Over(_) => Continue(true),
            Fact::Told(event) if seen.over => Break(format!("told after the end: {event:?}")),
            Fact::Told(LiveEvent::Ended(_)) if seen.ended => Break("ended again".into()),
            Fact::Told(
                LiveEvent::ReplyStarted { .. } | LiveEvent::Audio(_) | LiveEvent::ToolCall { .. },
            ) if seen.ended => Break("the session went on after its end".into()),
            _ => Continue(false),
        },
    },
    Law {
        id: "guess-is-labelled",
        says: "An end of speech is told as detected only where a detector marked one",
        reads: |seen, fact| match fact {
            Fact::Told(LiveEvent::PersonSaid { why, .. }) => match why {
                UtteranceClose::Quiet | UtteranceClose::Deadline if !seen.end_marked => {
                    Break(format!("{why:?}, and no end of speech was marked"))
                }
                _ => Continue(true),
            },
            _ => Continue(false),
        },
    },
];

#[cfg(test)]
mod tests;
