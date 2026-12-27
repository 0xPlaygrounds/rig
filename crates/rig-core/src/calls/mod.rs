//! What became of each tool call: one record, with one owner.
//!
//! [`Calls`] holds a step for each call a model made. It is told what happened and answers
//! with what to do: ask the person, run a tool, stop one, tell the model. It decides, and
//! does nothing itself: no I/O, no clock, no async. A host carries out each [`Act`].
//!
//! Three things follow from there being one record. A change that a model asks for again,
//! because it has not heard of the first, does not run twice. A result waits until it can be
//! heard, and is told again where it may be lost; one that nothing confirms ends as
//! [`Act::Unconfirmed`], never in silence. And a change whose start was saved, and whose end
//! was not, is unknown after a restart, and never run again.
//!
//! [`Act::Save`] comes before anything that follows from what it holds: a [`Permit`] to run
//! is handed out only once the start is saved. A host that keeps nothing calls
//! [`Calls::saved`] at once.
//!
//! [`Host`] is such a host for a live session, ready to use. An application gives it its tools, a
//! place to save steps and a way to ask somebody. The rest of this page is for a host of one's own.
//!
//! ```
//! use std::time::Duration;
//! use rig_core::calls::{Act, Approval, Asked, Calls, End, Habits, Kind};
//!
//! let mut calls = Calls::new(Habits::default());
//! let now = Duration::ZERO;
//! calls.opens(now);
//! let asked = Asked { reply: 1, call: "c1".into(), tool: "order".into(),
//!     args: serde_json::json!({"drink": "coffee"}), quotes: None };
//! calls.asked(now, asked, Kind::changes(Approval::NotNeeded));
//! let Some(Act::Save(_)) = calls.next(now) else { unreachable!() };
//! calls.saved();
//! let Some(Act::Run(permit)) = calls.next(now) else { unreachable!() };
//! assert_eq!(permit.tool(), "order");
//! calls.ended(now, permit.id(), End::Done("One coffee.".into()))?;
//! # Ok::<(), rig_core::calls::NoLeave>(())
//! ```
//!
//! # After a connection was lost
//!
//! Call [`Calls::closes`]. Then give [`Calls::facts`] to the setup of the next connection,
//! whether its session is a new one or resumes the last: Gemini Live goes by the instructions
//! that a session is resumed with, and not by the old ones. If nobody asks for the facts, the
//! record tells the new model all of them itself, as notes, once the connection is ready.
//!
//! A program cannot make a permit, and so cannot run what was not decided:
//!
//! ```compile_fail
//! let permit = rig_core::calls::Permit { id: 1, tool: "rm".into(), args: serde_json::json!({}) };
//! ```
//!
//! nor change what was approved:
//!
//! ```compile_fail
//! fn other(mut permit: rig_core::calls::Permit) { permit.args = serde_json::json!({}); }
//! ```

use std::collections::{BTreeMap, VecDeque};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::live::{Activity, CallClosed, CallEnd, LiveEvent, ReplyStatus};

mod decide;
mod host;
mod link;
mod repeat;
mod step;
#[cfg(test)]
mod tests;
mod words;

pub use host::{Briefing, Desk, Host, HostError};
use link::Link;
pub use step::{Approval, Consent, End, Kind, Step};
use step::{Phase, Slot};

/// The optional argument with which a model asks for one more of what was done, and the
/// field of an answer that holds its value.
pub const AFTER: &str = "rig_after";

/// Add [`AFTER`] to the `parameters` of a tool that takes a key. Whether they could take it: a
/// schema that is no plain object, or has an argument of that name, is left alone.
pub fn offer(parameters: &mut Value) -> bool {
    let Some(schema) = parameters.as_object_mut() else {
        return false;
    };
    let combined = ["$ref", "anyOf", "oneOf", "allOf"];
    if schema.get("type").and_then(Value::as_str) != Some("object")
        || combined.iter().any(|key| schema.contains_key(*key))
    {
        return false;
    }
    let properties = schema
        .entry("properties")
        .or_insert_with(|| serde_json::json!({}));
    let Some(properties) = properties.as_object_mut() else {
        return false;
    };
    if properties.contains_key(AFTER) {
        return false;
    }
    properties.insert(AFTER.to_owned(), words::argument());
    true
}

/// Take [`AFTER`] out of the arguments of a call: the key that it quotes, if any.
pub fn take_quote(args: &mut Value) -> Option<String> {
    let fields = args.as_object_mut()?;
    let quote = fields.get(AFTER)?.as_str().map(str::to_owned);
    fields.retain(|name, _| name != AFTER);
    quote
}

/// What a provider's wire shows of its model, as its machine declares it.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Habits {
    /// A reply has read every result that was sent before it began.
    pub reads_before_reply: bool,
    /// Results count in the order of the calls, whatever their ids say.
    pub in_call_order: bool,
    /// It listens while it talks: it takes a note during a reply, and only sound with words
    /// answers the person, as it breathes before that.
    pub duplex: bool,
    /// It makes one reply at a time, and takes what comes during one as dealt with by it.
    pub between_replies: bool,
    /// Its memory is a conversation that the host keeps and sends whole: what is in it was
    /// told, over restarts too. The host says when, with [`Calls::told`].
    pub lasting: bool,
}

/// A call as the model made it.
#[derive(Clone, Debug)]
pub struct Asked {
    /// The reply that made it.
    pub reply: u64,
    /// The provider's id of it.
    pub call: String,
    /// The tool. Empty where the provider names none: such a call is never taken for a repeat.
    pub tool: String,
    /// Its arguments, without [`AFTER`].
    pub args: Value,
    /// What it gave for [`AFTER`].
    pub quotes: Option<String>,
}

/// What a host has to do next.
#[derive(Debug)]
#[must_use]
pub enum Act {
    /// Save these steps, each in place of an earlier one of its id, then call
    /// [`Calls::saved`]. Nothing that follows from them is handed out before.
    Save(Vec<Step>),
    /// Ask the person whether this may run, then call [`Calls::verdict`]. If nobody answers in
    /// time, that is [`Consent::Unanswered`]. The calls before it that have to be over first are.
    Ask(u64),
    /// Run this, then call [`Calls::ended`] with its id.
    Run(Permit),
    /// Ask the tool of this call to stop. What it did by then still counts.
    Stop(u64),
    /// Tell the model these, in this order and in one message where the wire has one.
    Tell(Vec<Tell>),
    /// The end of this call was told as often as it may be, and nothing shows that the model
    /// took it. A new connection is told of it again.
    Unconfirmed(u64),
}

/// Leave to run one call, once. It owns the tool and the arguments that were decided on.
#[derive(Debug)]
#[must_use]
pub struct Permit {
    id: u64,
    tool: String,
    args: Value,
}

impl Permit {
    /// The call's id in the record.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// The tool.
    pub fn tool(&self) -> &str {
        &self.tool
    }

    /// Its arguments.
    pub fn args(&self) -> &Value {
        &self.args
    }
}

/// A call was said to have ended that was never given leave to run. If its tool ran all the
/// same, nobody agreed to that.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("call {id} had no leave to run: {why} Only the permit of `Act::Run` gives leave")]
pub struct NoLeave {
    /// The call's id in the record.
    pub id: u64,
    why: &'static str,
}

/// One thing the model is told.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tell {
    /// The step it is about.
    pub id: u64,
    /// The reply and the id of the call it answers. `None` makes it a note: the call waits
    /// for nothing any more.
    pub call: Option<(u64, String)>,
    /// The tool.
    pub tool: String,
    /// What the model reads.
    pub text: String,
}

/// The calls of one model, and what is known of its memory.
#[derive(Debug, Default)]
pub struct Calls {
    habits: Habits,
    steps: BTreeMap<u64, Step>,
    /// Counts what happened, for the order of things.
    seq: u64,
    link: Link,
    /// Until when a stop of the person covers calls that come.
    stopped: Option<Duration>,
    /// The steps that changed since they were last handed out to be saved.
    unsaved: Vec<u64>,
    saving: bool,
    /// The calls whose start is in what was handed out to be saved.
    starting: VecDeque<u64>,
}

impl Calls {
    /// No call yet.
    pub fn new(habits: Habits) -> Self {
        let first = Link {
            number: 1,
            ..Link::default()
        };
        Self {
            habits,
            link: first,
            ..Self::default()
        }
    }

    /// Go on from saved `steps`, at `now` of a clock that need not be the one they were made
    /// by. A read that was cut short runs again. A change that was is unknown. A question to
    /// the person that was not answered is asked again.
    pub fn restored(habits: Habits, steps: impl IntoIterator<Item = Step>, now: Duration) -> Self {
        let steps = steps.into_iter().map(|step| (step.id, step));
        let mut calls = Self {
            steps: steps.collect(),
            ..Self::new(habits)
        };
        calls.seq = calls.steps.values().map(Step::newest).max().unwrap_or(0) + 1;
        calls.link.number = calls
            .steps
            .values()
            .map(|step| step.link)
            .max()
            .unwrap_or(0);
        calls.closes();
        let mut lost = Vec::new();
        for step in calls.steps.values_mut() {
            step.ended_at = now;
            // Its process is gone.
            step.overdue = false;
            if habits.lasting {
                // The same conversation goes on, and its calls still wait there.
                step.link = calls.link.number;
                if let Some(told) = &mut step.told {
                    told.link = step.link;
                }
                step.key_on = step.key_on.map(|_| step.link);
                step.slot = (!step.receipt && step.told.is_none()).then(|| step.made_by.clone());
                if step.receipt && !step.is_ended() && (step.began.is_none() || step.kind.reads) {
                    let why = match step.began {
                        None => "The program ended before it started.",
                        Some(_) => "The program ended while it ran. It only read.",
                    };
                    step.phase = Phase::Ended(End::NotRun(why.into()));
                    continue;
                }
            }
            match step.phase {
                // To look again harms nobody, but nobody wants it.
                Phase::Running if step.kind.reads && step.off => {
                    step.phase = Phase::Ended(End::NotRun(words::CUT_OFF.into()));
                }
                Phase::Running if step.kind.reads => step.phase = Phase::Queued,
                Phase::Running => lost.push(step.id),
                Phase::Held => step.phase = Phase::Queued,
                _ => {}
            }
        }
        for id in lost {
            let why = "The program ended while it ran.";
            calls.end(now, id, End::Unknown(why.into()));
        }
        // An equal change that waited behind one whose end is lost now may be one too many.
        let unsure = |step: &&Step| step.acts() && matches!(step.end(), Some(End::Unknown(_)));
        let unsure: Vec<Step> = calls.steps.values().filter(unsure).cloned().collect();
        let waits = |step: &&mut Step| step.phase == Phase::Queued && step.acts();
        for step in calls.steps.values_mut().filter(waits) {
            let equal = unsure
                .iter()
                .filter(|first| first.id < step.id && first.is_like(step));
            let equal: Vec<u64> = equal.map(|first| first.id).collect();
            step.suspects.extend(equal);
            if !step.suspects.is_empty() {
                step.phase = Phase::New;
            }
        }
        calls
    }

    /// The connection that opens next goes to a machine of these `habits`.
    pub fn set_habits(&mut self, habits: Habits) {
        self.habits = habits;
    }

    /// The step of this id.
    pub fn step(&self, id: u64) -> Option<&Step> {
        self.steps.get(&id)
    }

    /// Every step, the oldest first.
    pub fn steps(&self) -> impl Iterator<Item = &Step> {
        self.steps.values()
    }

    /// Whether no call waits, runs or is being decided on. What came of some may still be
    /// [unknown](Calls::unknown).
    pub fn is_idle(&self) -> bool {
        self.steps.values().all(Step::is_ended)
    }

    /// The model has what became of the call `id` in its conversation, or a receipt that it
    /// is not finished. For a model of [`Habits::lasting`] memory.
    pub fn told(&mut self, now: Duration, id: u64) {
        self.seq += 1;
        self.tells(now, id, false);
    }

    /// The calls whose model got a receipt, and not yet what became of them.
    pub fn owed(&self) -> impl Iterator<Item = &Step> {
        let owed = |step: &&Step| step.receipt && step.told.is_none();
        self.steps.values().filter(owed)
    }

    /// What the model reads of the call `id`, as things are now.
    pub fn says(&self, id: u64) -> Option<String> {
        Some(self.text(self.steps.get(&id)?))
    }

    /// Why what the call `id` read may be out of date by now.
    pub fn caveat(&self, id: u64) -> Option<String> {
        self.changed_since(self.steps.get(&id)?)
    }

    /// Forget every call, once the model knows all there is to know, but for the ones whose
    /// keys it may still quote.
    /// Returns those that are gone.
    pub fn forget(&mut self) -> Vec<u64> {
        let before: Vec<u64> = self.steps.keys().copied().collect();
        if self.steps.values().all(|step| step.told.is_some()) {
            // The latest of each action, and what was tried since and came to nothing.
            let quoted = |step: &&Step| {
                let latest = self.latest(step).map(|latest| latest.id);
                let nothing = step.came_to_nothing() && latest < Some(step.id);
                step.kind.keyed && (latest == Some(step.id) || nothing)
            };
            let quoted: Vec<u64> = self
                .steps
                .values()
                .filter(quoted)
                .map(|step| step.id)
                .collect();
            self.steps.retain(|id, _| quoted.contains(id));
        }
        let gone = before.into_iter().filter(|id| !self.steps.contains_key(id));
        gone.collect()
    }

    /// What was handed out by [`Act::Save`] is kept.
    pub fn saved(&mut self) {
        self.saving = false;
    }

    /// The connection takes input. If its setup was not given the [`Calls::facts`], its model is
    /// told them now.
    pub fn opens(&mut self, _now: Duration) {
        self.link.ready = true;
        if std::mem::replace(&mut self.link.informed, true) {
            return;
        }
        let news = self.news();
        for id in news {
            if let Some(step) = self.steps.get_mut(&id) {
                step.told = None;
            }
            self.changed(id);
        }
    }

    /// The calls that a new model has to know of.
    fn news(&self) -> Vec<u64> {
        let open = |step: &&Step| !step.told.is_some_and(|told| told.taken) || self.matters(step);
        self.steps
            .values()
            .filter(open)
            .map(|step| step.id)
            .collect()
    }

    /// The connection is over, and with it all that its model knew.
    pub fn closes(&mut self) {
        self.link = Link {
            number: self.link.number + 1,
            ..Link::default()
        };
        for step in self.steps.values_mut() {
            step.slot = None;
        }
    }

    /// What a new model has to know of the calls before it, a line for each, for the
    /// instructions of the next connection, also of one that resumes a session. They count as
    /// told.
    pub fn facts(&mut self, now: Duration) -> Vec<String> {
        self.link.informed = true;
        let news = self.news();
        let steps = news.iter().filter_map(|id| self.steps.get(id));
        let facts = steps.map(|step| self.note(step)).collect();
        for id in news {
            self.tells(now, id, true);
        }
        facts
    }

    /// The model made a call. Returns its id in the record, or that of the same call where
    /// it was known.
    pub fn asked(&mut self, now: Duration, asked: Asked, kind: Kind) -> u64 {
        let slot = Slot {
            reply: asked.reply,
            call: asked.call,
        };
        let number = self.link.number;
        let known = |step: &&Step| step.link == number && step.made_by == slot;
        if let Some(step) = self.steps.values().find(known) {
            return step.id;
        }
        self.seq += 1;
        self.link.calls(now);
        let id = self.steps.keys().next_back().map_or(1, |id| id + 1);
        let mut step = Step::new(id, asked.tool, asked.args, kind, slot, number, now);
        step.allowed = self.seq;
        step.off = self.stopped.is_some_and(|until| now <= until);
        if step.off {
            self.stopped = Some(now + repeat::TOGETHER);
        } else {
            self.stopped = None;
        }
        if !step.kind.reads && !step.tool.is_empty() {
            self.compare(now, &mut step, asked.quotes.as_deref());
        }
        self.steps.insert(id, step);
        self.changed(id);
        id
    }

    /// What the session told. Tool calls come by [`Calls::asked`], since only a host knows
    /// what a tool may do.
    pub fn hears<E>(&mut self, now: Duration, event: &LiveEvent<E>) {
        self.seq += 1;
        match event {
            LiveEvent::Ready { .. } => self.opens(now),
            LiveEvent::PersonStarted { stop_follows, .. } => {
                self.link.speaks(now, *stop_follows);
                self.stopped = None;
                self.disturbed(now);
            }
            LiveEvent::PersonStopped => {
                self.link.stops(now);
                self.stopped = None;
            }
            LiveEvent::ReplyStarted { reply } => {
                if let Some(old) = self.link.reply.take() {
                    // Nothing more comes of it, and nobody says so.
                    self.reply_over(old, &ReplyStatus::Other("replaced".into()));
                }
                let (steps, number) = (&self.steps, self.link.number);
                let sent = steps.values().filter(|step| step.is_sent_on(number));
                let read = sent.map(|step| step.id).collect();
                self.link.begins(now, *reply, read);
            }
            LiveEvent::Audio(chunk) => {
                self.link.sounds = true;
                self.speaks_in(now, chunk.reply);
            }
            LiveEvent::Said { reply, .. } => {
                self.link.words = true;
                self.speaks_in(now, *reply);
            }
            LiveEvent::ReplyEnded { reply, status, .. } => {
                if self.link.reply == Some(*reply) {
                    self.link.reply = None;
                    self.reply_over(*reply, status);
                }
            }
            LiveEvent::ToolCallEnded {
                reply,
                call,
                end: CallEnd::Closed { why, .. },
            } => self.slot_lost(now, *reply, call, why),
            LiveEvent::ToolResultDropped { reply, call } => self.dropped(*reply, call),
            _ => {}
        }
    }

    /// The application's own detector marked the person's speech, on a wire that tells
    /// nothing of it.
    pub fn marked(&mut self, now: Duration, activity: Activity) {
        let (item, stop_follows) = (None, true);
        let event: LiveEvent = match activity {
            Activity::Started => LiveEvent::PersonStarted { item, stop_follows },
            Activity::Ended | Activity::EndedAt(_) => LiveEvent::PersonStopped,
            // It vouches for nothing any more.
            Activity::Stopped => return self.link.floor.clear(),
            Activity::Lagging { .. } => return,
        };
        self.hears(now, &event);
    }

    /// The call `id` turned out to be one that may change something.
    pub fn changes(&mut self, id: u64) {
        if let Some(step) = self.steps.get_mut(&id) {
            step.kind.reads = false;
        }
    }

    /// What the person made of the question about the call `id`. It counts for this call only,
    /// and not once it was called off.
    pub fn verdict(&mut self, now: Duration, id: u64, consent: Consent) {
        self.seq += 1;
        let seq = self.seq;
        let Some(step) = self.steps.get_mut(&id) else {
            return;
        };
        // The host may run again what a restart cut short, before its model heard of it.
        let again = self.habits.lasting
            && step.is_ended()
            && step.told.is_none()
            && step.repeats.is_empty();
        if step.phase != Phase::Held && !(consent == Consent::Granted && again) {
            return;
        }
        match consent {
            Consent::Granted => {
                (step.phase, step.granted, step.allowed) = (Phase::Queued, true, seq);
            }
            Consent::Declined(why) => {
                step.declined = true;
                self.end(now, id, End::NotRun(why));
            }
            Consent::Unanswered => self.end(now, id, End::NotRun(words::UNANSWERED.into())),
        }
        self.changed(id);
    }

    /// What came of the call `id`. Only "unknown" is replaced, by whoever knows better: the tool
    /// that answers after all, or a person who looked. The model is told that too.
    ///
    /// # Errors
    ///
    /// The call was never given leave to run, by [`Act::Run`]. Nothing is recorded.
    pub fn ended(&mut self, now: Duration, id: u64, end: End) -> Result<(), NoLeave> {
        self.seq += 1;
        let no_leave = |why| Err(NoLeave { id, why });
        let Some(step) = self.steps.get_mut(&id) else {
            return no_leave("the record has no such call.");
        };
        if step.began.is_none() && !self.habits.lasting {
            return no_leave(match step.phase {
                Phase::Held => "the person was asked, and has not agreed.",
                Phase::Ended(_) => "it had come to nothing.",
                _ => "it was not decided on yet.",
            });
        }
        // One that ran over its limit ends now, even if nobody knows any better.
        let news = std::mem::take(&mut step.overdue) || !matches!(end, End::Unknown(_));
        if news && matches!(step.end(), Some(End::Unknown(_))) {
            // What it was told before promises this, as a receipt does.
            step.receipt |= step.told.take().is_some();
            step.phase = Phase::Running;
        }
        // A host with gates of its own also ends what never began, and what a restart cut short.
        let done = matches!(step.end(), Some(End::Done(_)));
        if self.habits.lasting && step.told.is_none() && !(done && matches!(end, End::Unknown(_))) {
            step.phase = Phase::Running;
        }
        if step.phase == Phase::Running {
            self.end(now, id, end);
        }
        Ok(())
    }

    /// The call `id` has run for longer than it may, by a clock of the host: nobody knows what
    /// became of it. It may still end, and that is told then.
    pub fn give_up(&mut self, now: Duration, id: u64, why: String) {
        self.seq += 1;
        if !self.steps.get(&id).is_some_and(Step::is_running) {
            return;
        }
        if let Some(step) = self.steps.get_mut(&id) {
            step.overdue = true;
        }
        self.end(now, id, End::Unknown(why));
    }

    /// The calls of which nobody knows whether they were done. Before it leaves them behind, an
    /// application has somebody look, and says what they found with [`Calls::ended`].
    pub fn unknown(&self) -> impl Iterator<Item = &Step> {
        let unknown = |step: &&Step| matches!(step.end(), Some(End::Unknown(_)));
        self.steps.values().filter(unknown)
    }

    /// The person wants no more of what they asked for: nothing that waits is started, and
    /// what runs is asked to stop. So is the reply that is being made, once.
    pub fn stop(&mut self, now: Duration) {
        self.seq += 1;
        if self.link.is_answering() {
            self.stopped = Some(Duration::MAX);
        }
        let all: Vec<_> = self.steps.keys().copied().collect();
        all.into_iter().for_each(|id| self.call_off(now, id));
    }

    /// A call that the person or the provider takes back. One that runs is asked to stop
    /// only by the person.
    fn call_off(&mut self, now: Duration, id: u64) {
        let Some(step) = self.steps.get_mut(&id) else {
            return;
        };
        match step.phase {
            // What it may repeat still decides what the model is told.
            Phase::New => step.off = true,
            Phase::Queued | Phase::Held => {
                self.end(now, id, End::NotRun(words::CALLED_OFF.into()));
            }
            Phase::Running => (step.off, step.to_stop) = (true, true),
            Phase::Ended(_) => return,
        }
        self.changed(id);
    }

    /// The id in the record of the `call` that `reply` made on this connection.
    pub fn made_by(&self, reply: u64, call: &str) -> Option<u64> {
        let number = self.link.number;
        let mine = |step: &&Step| {
            let slot = &step.made_by;
            step.link == number && slot.reply == reply && slot.call == call
        };
        self.steps.values().find(mine).map(|step| step.id)
    }

    /// What was told went nowhere.
    fn dropped(&mut self, reply: u64, call: &str) {
        let id = self.made_by(reply, call);
        let step = id.and_then(|id| self.steps.get_mut(&id));
        if let Some((id, told)) = step.and_then(|step| Some((step.id, step.told.as_mut()?))) {
            (told.disturbed, told.taken) = (true, false);
            self.link.read.retain(|read| *read != id);
            self.changed(id);
        }
    }

    fn slot_lost(&mut self, now: Duration, reply: u64, call: &str, why: &CallClosed) {
        let Some(id) = self.made_by(reply, call) else {
            return;
        };
        if let Some(step) = self.steps.get_mut(&id) {
            step.slot = None;
        }
        let waits = self
            .steps
            .get(&id)
            .is_some_and(|step| !matches!(step.phase, Phase::Running));
        if *why == CallClosed::Withdrawn && waits {
            self.call_off(now, id);
        }
    }

    fn end(&mut self, now: Duration, id: u64, end: End) {
        let seq = self.seq;
        if let Some(step) = self.steps.get_mut(&id).filter(|step| !step.is_ended()) {
            step.phase = Phase::Ended(end);
            (step.ended, step.ended_at) = (Some(seq), now);
            self.changed(id);
        }
    }

    fn changed(&mut self, id: u64) {
        if !self.unsaved.contains(&id) {
            self.unsaved.push(id);
        }
    }

    /// The end of the step `id` goes out now, or a receipt for it.
    fn tells(&mut self, now: Duration, id: u64, opening: bool) {
        let number = self.link.number;
        let Some(step) = self.steps.get_mut(&id) else {
            return;
        };
        step.slot = None;
        step.receipt |= !step.is_ended();
        if step.is_ended() {
            step.tell(now, number, opening);
            step.key_on = Some(number);
            if let Some(told) = &mut step.told {
                told.taken = self.habits.lasting;
                told.doubtful = self.link.gave_up && !opening && !self.habits.reads_before_reply;
            }
            if opening {
                self.link.read.push(id);
            }
        }
        self.changed(id);
        // A refusal names the key of the latest of its action.
        let named = self.steps.get(&id).filter(|step| step.is_repeat());
        let named = named.and_then(|step| Some(self.latest(step)?.id));
        if let Some(first) = named.and_then(|id| self.steps.get_mut(&id)) {
            first.key_on = Some(number);
        }
    }

    /// The model says something in `reply`.
    fn speaks_in(&mut self, now: Duration, reply: u64) {
        if self.habits.duplex && !(self.link.sounds && self.link.words) {
            return;
        }
        self.link.says(reply);
        let number = self.link.number;
        for step in self.steps.values_mut() {
            if let Some(told) = step.told.as_mut().filter(|told| told.link == number) {
                told.answered |= told.at + link::UNDER_WAY <= now;
            }
        }
    }

    /// The person began to speak a moment ago: what was sent since, or just before, is lost.
    fn disturbed(&mut self, now: Duration) {
        let number = self.link.number;
        let mut lost = Vec::new();
        for step in self.steps.values_mut() {
            let told = step.told.as_mut().filter(|told| told.link == number);
            if let Some(told) = told.filter(|told| !told.taken && !told.opening)
                && told.at + link::REPORTED_LATE >= now
                && !told.disturbed
            {
                told.disturbed = true;
                lost.push(step.id);
            }
        }
        for id in lost {
            self.link.read.retain(|read| *read != id);
            self.changed(id);
        }
    }

    fn reply_over(&mut self, reply: u64, how: &ReplyStatus) {
        self.link.ends(reply);
        let (number, proves) = (self.link.number, self.habits.reads_before_reply);
        let read = &self.link.read;
        let mut changed = Vec::new();
        for step in self.steps.values_mut() {
            let id = step.id;
            let told = step.told.as_mut().filter(|told| told.link == number);
            let Some(told) = told.filter(|told| !told.taken) else {
                continue;
            };
            let takes = if proves {
                read.contains(&id)
            } else {
                told.answered
            };
            let heard = match how {
                ReplyStatus::Completed => true,
                // Who interrupts what is said has heard of it.
                ReplyStatus::Cut => told.answered,
                ReplyStatus::Other(_) => false,
            };
            if takes && told.doubtful {
                (told.doubtful, told.disturbed) = (false, true);
                changed.push(id);
            } else if takes && !told.disturbed {
                (told.taken, told.disturbed) = (heard, !heard);
                changed.push(id);
            }
        }
        self.link.gave_up = false;
        // The reply that a stop covers is the first one after it.
        if self.stopped == Some(Duration::MAX) {
            self.stopped = None;
        }
        changed.into_iter().for_each(|id| self.changed(id));
    }
}
