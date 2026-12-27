//! What became of each call an agent's model made: one record for each agent, rig-core's
//! [`Calls`], saved with its conversation.
//!
//! The stages gate a call, order it and run it. The record says whether it may run at all,
//! as it may repeat one whose end the model has not read; that its start is saved before it
//! acts; and what the model still has to be told, above all what a receipt promised. A
//! step is an aside of the conversation from its start, or its end, until the model has
//! read of it.

use std::collections::{BTreeMap, HashSet};
use std::time::Duration;

use bevy_ecs::prelude::*;
use rig_core::calls::{
    Act, Approval, Asked, Calls, Consent, End, Habits, Kind, Permit, Step, take_quote,
};
use rig_core::conversation::pairing::placed;
use rig_core::conversation::{Aside, AsideId, Author, CallRef, Conversation as Log, Entry};
use rig_core::effect::EffectId;
use rig_core::message::{CallId, ToolCall};
use rig_core::tool::{ToolResult, ToolResultContext};
use serde::{Deserialize, Serialize};
use web_time::{SystemTime, UNIX_EPOCH};

use super::agent::Conversation;
use super::inbox::{Incoming, MessagePart};
use super::stage::{Admitted, ForAgent, Outcome, Settled, Started, SupersededBy, Waiting};
use super::tools::{Footprint, Identity, Keyed, OriginalCall, ToolDef, ToolRequest};
use super::turn::{BackgroundResult, report};

/// The kind of the aside that keeps a step.
const STEP: &str = "rig.step";

/// The conversation is sent whole with every request.
const TEXT: Habits = Habits {
    reads_before_reply: true,
    in_call_order: false,
    duplex: false,
    between_replies: false,
    lasting: true,
};

/// An agent's record of its model's calls.
#[derive(Component, Debug)]
pub struct CallRecord {
    calls: Calls,
    more: BTreeMap<u64, More>,
    asides: BTreeMap<u64, AsideId>,
}

impl Default for CallRecord {
    fn default() -> Self {
        Self {
            calls: Calls::new(TEXT),
            more: BTreeMap::new(),
            asides: BTreeMap::new(),
        }
    }
}

/// What the kernel keeps of a step beside it.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct More {
    at: CallRef,
    /// Its result as the model reads it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    result: Option<ToolResult>,
    /// What the call published, as a conversation keeps it.
    #[serde(default, skip_serializing_if = "ToolResultContext::is_empty")]
    facts: ToolResultContext,
    /// The effect that its receipt names.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    receipt: Option<EffectId>,
    /// The inbox keeps its end now.
    #[serde(default)]
    handed: bool,
}

#[derive(Serialize, Deserialize)]
struct Saved<S, M> {
    step: S,
    more: M,
}

/// The mark of a call in a session saved before there were steps.
#[derive(Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
enum OldMark {
    Started {
        call: CallId,
        #[serde(default)]
        at: Option<CallRef>,
    },
    Settled {
        call: CallId,
        #[serde(default)]
        at: Option<CallRef>,
        result: ToolResult,
        #[serde(default)]
        facts: ToolResultContext,
    },
}

const OLD_MARK: &str = "rig.call";

/// What a restart finds of a call that still waits for its answer.
pub(crate) enum Found {
    /// It began, may have changed something, and left no result.
    Cut,
    Ended(ToolResult, ToolResultContext),
}

/// The record's clock: it has to go on over a restart.
fn now() -> Duration {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
}

/// The text of `result`.
fn text(result: &ToolResult) -> String {
    let parts = result.output().as_content().iter();
    let parts: Vec<_> = parts.map(|part| part.to_text("")).collect();
    parts.join("\n")
}

/// What `result` says of a call that `began` or did not.
fn end(result: &ToolResult, began: bool) -> End {
    let text = text(result);
    match (began, result.is_error()) {
        _ if result.is_skipped() || result.is_refused() => End::NotRun(text),
        (false, _) => End::NotRun(text),
        (true, true) => End::Unknown(format!("It failed: {text}")),
        (true, false) => End::Done(text),
    }
}

impl CallRecord {
    fn id(&self, at: CallRef) -> Option<u64> {
        self.calls.made_by(at.reply.get(), &at.index.to_string())
    }

    fn step(&self, at: CallRef) -> Option<&Step> {
        self.calls.step(self.id(at)?)
    }

    /// The model made `call`, at `at`.
    fn asked(
        &mut self,
        now: Duration,
        at: CallRef,
        call: &ToolCall,
        reads: bool,
        quoted: Option<&Quoted>,
        identity: Option<&Identity>,
    ) -> u64 {
        let asked = Asked {
            reply: at.reply.get(),
            call: at.index.to_string(),
            tool: call.function.name.as_str().to_owned(),
            args: serde_json::Value::Object(call.function.arguments.clone()),
            quotes: quoted.and_then(|quoted| quoted.0.clone()),
        };
        // The stages have gates and an order of their own.
        let kind = Kind {
            reads,
            independent: true,
            keyed: quoted.is_some(),
            identity: identity.map(|identity| identity.0.clone()),
            ..Kind::changes(Approval::Needed)
        };
        let id = self.calls.asked(now, asked, kind);
        self.more.entry(id).or_insert(More {
            at,
            result: None,
            facts: ToolResultContext::default(),
            receipt: None,
            handed: false,
        });
        id
    }

    /// The stages let the call at `at` begin, or what they put in its place, which may change
    /// something if `changes`. It may once its start is saved: see [`Self::saved`].
    pub(crate) fn starts(&mut self, at: CallRef, changes: bool) {
        if let Some(id) = self.id(at) {
            if changes {
                self.calls.changes(id);
            }
            self.calls.verdict(now(), id, Consent::Granted);
        }
    }

    /// Whether the call at `at` was given leave to run, or was never recorded.
    pub(crate) fn runs(&self, at: CallRef) -> bool {
        self.step(at).is_none_or(Step::is_running)
    }

    /// The call at `at` ended with `result`, if that is not known yet.
    pub(crate) fn ended(
        &mut self,
        at: CallRef,
        result: impl FnOnce() -> (ToolResult, ToolResultContext),
        began: bool,
    ) {
        let Some(id) = self.id(at) else { return };
        let Some(more) = self.more.get_mut(&id).filter(|more| more.result.is_none()) else {
            return;
        };
        let (result, facts) = result();
        let end = end(&result, began);
        (more.result, more.facts) = (Some(result), facts);
        self.ends(id, end);
    }

    /// A conversation that lasts also ends what never began, so this is refused for no call it
    /// has.
    fn ends(&mut self, id: u64, end: End) {
        let _known = self.calls.ended(now(), id, end);
    }

    /// The call at `at` was stopped or given up, and ended with `result` after all.
    pub(crate) fn ended_late(&mut self, at: CallRef, result: &ToolResult) {
        if let Some(more) = self.id(at).and_then(|id| self.more.get_mut(&id)) {
            (more.result, more.handed) = (None, false);
        }
        self.ended(at, || (result.clone(), ToolResultContext::default()), true);
    }

    /// The model gets a receipt for the call at `at`, which names `effect`.
    pub(crate) fn promises(&mut self, at: CallRef, effect: EffectId) {
        if let Some(id) = self.id(at) {
            if let Some(more) = self.more.get_mut(&id) {
                more.receipt = Some(effect);
            }
            self.calls.told(now(), id);
        }
    }

    /// The call at `at` took longer than it may.
    pub(crate) fn gives_up(&mut self, at: CallRef, why: &str) {
        if let Some(id) = self.id(at) {
            self.calls.give_up(now(), id, why.to_owned());
        }
    }

    /// What the model reads of the call at `at`.
    pub(crate) fn says(&self, at: CallRef) -> Option<String> {
        self.calls.says(self.id(at)?)
    }

    /// The key that the answer to the call at `at` carries.
    pub(crate) fn key(&self, at: CallRef) -> Option<String> {
        self.step(at)?.answer_key()
    }

    /// Why the call at `at` was not run, if it may repeat another, as things are now: that one
    /// may have ended since it was decided, and its key been used.
    pub(crate) fn refusal(&self, at: CallRef) -> Option<ToolResult> {
        let step = self.step(at)?;
        let refused = step.is_repeat() && step.end().is_some();
        refused.then(|| ToolResult::skipped(self.calls.says(step.id()).unwrap_or_default()))
    }

    /// Why the result of the call at `at` may be out of date.
    pub(crate) fn caveat(&self, at: CallRef) -> Option<String> {
        self.calls.caveat(self.id(at)?)
    }

    /// Writes what changed into `log`, which is left alone if nothing did. What was allowed to
    /// begin still waits for [`Self::saved`].
    pub(crate) fn write(&mut self, log: &mut Mut<'_, Conversation>) {
        while let Some(act) = self.calls.next(now()) {
            // The stages ask for approval, and stop what runs.
            if let Act::Save(steps) = act {
                steps.iter().for_each(|step| self.keep(step, log));
            }
        }
    }

    /// What was written is saved. The calls that begin now.
    pub(crate) fn saved(&mut self) -> Vec<Permit> {
        self.calls.saved();
        let acts = std::iter::from_fn(|| self.calls.next(now()));
        acts.filter_map(|act| match act {
            Act::Run(permit) => Some(permit),
            _ => None,
        })
        .collect()
    }

    /// Keeps `step` in `log` while a restart has to know of it.
    fn keep(&mut self, step: &Step, log: &mut Mut<'_, Conversation>) {
        let id = step.id();
        // The inbox keeps the end, but not the key.
        let handed = self.more.get(&id).is_some_and(|more| more.handed);
        if handed && step.answer_key().is_none() || !step.is_open() {
            if let Some(aside) = self.asides.remove(&id) {
                log.remove_aside(aside);
            }
            return;
        }
        let Some(more) = self.more.get(&id) else {
            return;
        };
        let value = serde_json::to_value(Saved { step, more }).unwrap_or_default();
        let after = log.entries().next_back().map(|entry| entry.id);
        let aside = Aside::new(STEP, Author::rig(), value).after(after);
        match self.asides.get(&id) {
            Some(had) => {
                log.replace_aside(*had, aside);
            }
            None => {
                self.asides.insert(id, log.add_aside(aside));
            }
        }
    }

    /// The model reads `results` now, an entry with the answers to its calls: what is known of
    /// each that has one is told.
    pub(crate) fn answer(&mut self, log: &mut Mut<'_, Conversation>, results: impl Into<Entry>) {
        log.push(results.into());
        let pending: HashSet<CallRef> = log.pending_calls().iter().map(|(at, _)| *at).collect();
        let answered = |step: &&Step| step.is_awaited();
        let ids: Vec<u64> = self.calls.steps().filter(answered).map(Step::id).collect();
        for id in ids {
            if self
                .more
                .get(&id)
                .is_some_and(|more| pending.contains(&more.at))
            {
                continue;
            }
            // One that was stopped has no end of its own.
            let end = match self.calls.step(id).is_some_and(Step::is_running) {
                true => End::Unknown("It was stopped before it finished.".into()),
                false => End::NotRun("It was stopped before it started.".into()),
            };
            if self.calls.step(id).is_some_and(|step| step.end().is_none()) {
                self.ends(id, end);
            }
            self.calls.told(now(), id);
        }
        self.settle(log);
    }

    /// Writes what changed where nothing is about to begin, and forgets what is over.
    pub(crate) fn settle(&mut self, log: &mut Mut<'_, Conversation>) {
        self.write(log);
        let _none = self.saved();
        for id in self.calls.forget() {
            self.more.remove(&id);
            if let Some(aside) = self.asides.remove(&id) {
                log.remove_aside(aside);
            }
        }
    }

    /// The record of a restored `log`, and the calls that still wait there.
    pub(crate) fn restored(log: &mut Log) -> Self {
        let mut record = Self::default();
        let mut steps = Vec::new();
        for (aside, kept) in log.asides() {
            if let Some(Saved { step, more }) = kept.read::<Saved<Step, More>>(STEP) {
                record.asides.insert(step.id(), aside);
                record.more.insert(step.id(), more);
                steps.push(step);
            }
        }
        record.calls = Calls::restored(TEXT, steps, now());
        // The inbox tells it before anything else is asked.
        for (id, _) in record.more.iter().filter(|(_, more)| more.handed) {
            record.calls.told(now(), *id);
        }
        record.take_old_marks(log);
        record
    }

    /// Turns the marks of an earlier version into steps.
    fn take_old_marks(&mut self, log: &mut Log) {
        let marks = log
            .asides()
            .filter_map(|(id, aside)| Some((id, aside.read(OLD_MARK)?)));
        let marks: Vec<(AsideId, OldMark)> = marks.collect();
        if marks.is_empty() {
            return;
        }
        let pending = log.pending_calls();
        let calls: Vec<_> = pending.iter().map(|(at, call)| (*at, &call.id)).collect();
        let items = marks.iter().enumerate().map(|(i, (_, mark))| match mark {
            OldMark::Started { call, at } | OldMark::Settled { call, at, .. } => (call, *at, i),
        });
        let items: Vec<_> = items.collect();
        for ((at, call), mark) in pending.iter().zip(placed(&calls, &items)) {
            let Some((_, mark)) = mark.and_then(|i| marks.get(i)) else {
                continue;
            };
            // Only what may change something was marked before its end.
            self.asked(now(), *at, call, false, None, None);
            match mark {
                OldMark::Started { .. } => {
                    let id = self.id(*at).unwrap_or_default();
                    let why = "The program ended while it ran.";
                    self.ends(id, End::Unknown(why.into()));
                }
                OldMark::Settled { result, facts, .. } => {
                    self.ended(*at, || (result.clone(), facts.clone()), true);
                }
            }
        }
        for (id, _) in marks {
            log.remove_aside(id);
        }
    }

    /// What a restart finds of the call at `at`, which still waits for its answer. `None` where
    /// it left no trace.
    pub(crate) fn found(&self, at: CallRef) -> Option<Found> {
        let id = self.id(at)?;
        let more = self.more.get(&id)?;
        match &more.result {
            Some(result) => Some(Found::Ended(result.clone(), more.facts.clone())),
            None => {
                let end = self.calls.step(id)?.end();
                matches!(end, Some(End::Unknown(_))).then_some(Found::Cut)
            }
        }
    }

    /// The messages that keep what was promised and not told, each with its call.
    pub(crate) fn promised(&self) -> Vec<(CallRef, Incoming)> {
        let owed = self.calls.owed().filter(|step| step.end().is_some());
        let message = |step: &Step| {
            let more = self.more.get(&step.id())?;
            let (how, result) = match (&more.result, step.end()) {
                (Some(result), _) => ("finished", result.clone()),
                (None, Some(End::NotRun(why))) => ("was not run", ToolResult::skipped(why)),
                (None, _) => {
                    let said = self.calls.says(step.id()).unwrap_or_default();
                    ("was cut short", ToolResult::success(said.into()))
                }
            };
            let receipts: Vec<_> = more.receipt.into_iter().collect();
            let caveat = self.calls.caveat(step.id());
            let key = step.answer_key();
            let message = report(step.tool(), &receipts, how, Some(&result), caveat, key);
            Some((more.at, message))
        };
        owed.filter_map(message).collect()
    }

    /// The model has what `ats` came to in its conversation.
    pub(crate) fn tell(&mut self, ats: &[CallRef], log: &mut Mut<'_, Conversation>) {
        let ids: Vec<u64> = ats.iter().filter_map(|at| self.id(*at)).collect();
        for id in ids {
            self.calls.told(now(), id);
        }
        self.settle(log);
    }

    /// The agent's inbox keeps what `ats` came to. Its model has not read it.
    pub(crate) fn hand_over(&mut self, ats: &[CallRef], log: &mut Mut<'_, Conversation>) {
        let ids: Vec<u64> = ats.iter().filter_map(|at| self.id(*at)).collect();
        for id in ids {
            if let Some(more) = self.more.get_mut(&id) {
                more.handed = true;
            }
            if let Some(step) = self.calls.step(id).cloned() {
                self.keep(&step, log);
            }
        }
    }
}

/// The calls that `log` says began and did not end.
#[cfg(test)]
pub(crate) fn begun(log: &Log) -> Vec<(CallRef, CallId)> {
    let steps = log
        .asides()
        .filter_map(|(_, aside)| aside.read::<Saved<Step, More>>(STEP));
    let begun: Vec<_> = steps
        .filter(|kept| kept.step.is_running())
        .map(|kept| kept.more.at)
        .collect();
    let pending = log.pending_calls().into_iter();
    let ids = pending.map(|(at, call)| (at, call.id));
    ids.filter(|(at, _)| begun.contains(at)).collect()
}

/// Takes the steps out of the conversation of a fork: what they promise is its source's.
pub(crate) fn disown(log: &mut Log) {
    let kinds = [STEP, OLD_MARK];
    let steps = log
        .asides()
        .filter(|(_, aside)| kinds.contains(&aside.kind.as_str()));
    let steps: Vec<AsideId> = steps.map(|(id, _)| id).collect();
    for id in steps {
        log.remove_aside(id);
    }
}

/// On each call of a [`Keyed`] tool: the key that its model quoted, if any.
#[derive(Component)]
pub(crate) struct Quoted(Option<String>);

/// Takes the key out of each call of a [`Keyed`] tool as it comes.
pub(crate) fn take_quotes(
    asked: On<Add<OriginalCall>>,
    mut calls: Query<&mut ToolRequest>,
    keyed: Query<&ToolDef, With<Keyed>>,
    mut commands: Commands,
) {
    if let Ok(mut request) = calls.get_mut(asked.entity)
        && let name = &request.call.function.name
        && keyed.iter().any(|def| def.0.name == *name)
    {
        let arguments = &mut request.call.function.arguments;
        let mut args = serde_json::Value::Object(std::mem::take(arguments));
        let quote = take_quote(&mut args);
        if let serde_json::Value::Object(args) = args {
            *arguments = args;
        }
        commands.entity(asked.entity).insert(Quoted(quote));
    }
}

/// On a call that waits for the end of an equal one, whose end its model has not read.
#[derive(Component)]
pub(crate) struct RepeatWait;

/// Puts each call of a reply on its agent's record as Gate opens, with its [`Footprint`]. One
/// that may repeat another waits for that, unseen by every gate, and is then answered with
/// what came of it.
pub(crate) fn record_calls(
    calls: Query<
        (
            Entity,
            &ToolRequest,
            &OriginalCall,
            &Footprint,
            &ForAgent,
            Option<&Quoted>,
            Option<&Identity>,
            Has<RepeatWait>,
            Has<Waiting>,
        ),
        (
            With<Admitted>,
            Without<Started>,
            Without<Outcome>,
            Without<Settled>,
            Without<SupersededBy>,
        ),
    >,
    mut agents: Query<(&mut Conversation, &mut CallRecord)>,
    mut commands: Commands,
) {
    let now = now();
    let mut asked = HashSet::new();
    for (_, request, original, footprint, agent, quoted, identity, ..) in &calls {
        if let Ok((_, mut record)) = agents.get_mut(agent.0) {
            let reads = footprint.0.reads_only();
            record.bypass_change_detection().asked(
                now,
                original.at,
                &request.call,
                reads,
                quoted,
                identity,
            );
            asked.insert(agent.0);
        }
    }
    for agent in asked {
        if let Ok((mut log, mut record)) = agents.get_mut(agent) {
            record.write(&mut log);
            let _none = record.saved();
        }
    }
    for (entity, _, original, _, agent, _, _, held, waits) in &calls {
        let Ok((_, record)) = agents.get(agent.0) else {
            continue;
        };
        let Some(step) = record.step(original.at) else {
            continue;
        };
        let mut call = commands.entity(entity);
        match (step.is_undecided(), held) {
            (true, false) if !waits => {
                call.try_insert((Waiting, RepeatWait));
            }
            (false, true) => {
                call.try_remove::<(Waiting, RepeatWait)>();
            }
            _ => {}
        }
        if let Some(refused) = record.refusal(original.at) {
            call.try_insert_if_new(Outcome::from(refused));
        }
    }
}

/// Why a repeat was not run is told as things are when its model reads it: a report may wait in
/// the inbox while the key that it names is used.
pub(crate) fn renew_refusals(
    mut reports: Query<(&BackgroundResult, &mut Incoming), Without<Outcome>>,
    records: Query<&CallRecord>,
) {
    for (report, mut message) in &mut reports {
        let record = records.get(report.agent()).ok();
        let refusal = |record: &CallRecord| {
            let mut calls = report.calls().iter();
            calls.find_map(|at| record.refusal(*at))
        };
        let Some(why) = record.and_then(refusal).map(|refused| text(&refused)) else {
            continue;
        };
        // A refusal has neither a caveat nor a key of its own: its words are the last part.
        let parts = &mut message.bypass_change_detection().parts;
        if let Some(MessagePart::Text(last)) = parts.last_mut() {
            *last = why;
        }
    }
}

/// A report that its agent accepted is kept by the inbox.
pub(crate) fn hand_over(
    accepted: On<Add<Started>>,
    reports: Query<&BackgroundResult>,
    mut agents: Query<(&mut Conversation, &mut CallRecord)>,
) {
    if let Ok(report) = reports.get(accepted.entity)
        && let Ok((mut log, mut record)) = agents.get_mut(report.agent())
    {
        record.hand_over(report.calls(), &mut log);
    }
}

/// A report that went into the conversation is told, and so is one that a plugin took.
pub(crate) fn keep_promise(
    answered: On<Add<Outcome>>,
    reports: Query<&BackgroundResult>,
    mut agents: Query<(&mut Conversation, &mut CallRecord)>,
) {
    if let Ok(report) = reports.get(answered.entity)
        && let Ok((mut log, mut record)) = agents.get_mut(report.agent())
    {
        record.tell(report.calls(), &mut log);
    }
}
