//! Who waits on whom, the reports, and the steps of a [`Lifecycle`].

use bevy_ecs::query::QueryData;
use bevy_ecs::system::SystemParam;
use rig_core::completion::Message;
use rig_core::conversation::{TurnEnd, short_id};
use rig_core::tool::feedback::not_finished;

use super::tools::{MESSAGE, PEER_ROLE, SUBAGENT_ROLE, WAIT};
use super::{
    AwaitedBy, Awaiting, Awaits, Environment, Lifecycle, ORIGIN, Peers, Report, ReportBody,
    Subtask, answered,
};
use crate::reload::now::{self, CutOff};
use rig_ecs::StopTurnsOnExit;
use rig_ecs::turn::{BackgroundResult, BackgroundWork};
use rig_harness::prelude::*;

/// What every report that holds no answer ends with.
const NO_ANSWER: &str = "No answer will come for this request; send a `message` to carry it on.";

pub(super) fn add(app: &mut App) {
    app.add_observer(
        |inserted: On<Insert<AgentTitle>>, titles: Query<&AgentTitle>, mut commands: Commands| {
            if let Ok(AgentTitle(title)) = titles.get(inserted.entity) {
                commands
                    .entity(inserted.entity)
                    .insert(Name::new(title.clone()));
            }
        },
    )
    .add_observer(|added: On<Add<Subtask>>, mut commands: Commands| {
        commands.spawn(role(added.entity, 0, "subagent_role", SUBAGENT_ROLE));
    })
    .add_observer(brief_peer)
    .add_observer(brief_environment)
    .add_observer(
        |started: On<Add<ActiveTurn>>,
         spawned: Query<(), With<Subtask>>,
         mut commands: Commands| {
            if spawned.contains(started.entity) {
                commands.entity(started.entity).insert(Lifecycle::Working);
            }
        },
    )
    .add_observer(background_ended)
    .add_observer(
        |stop: On<StopReached>,
         workers: Query<&Lifecycle, (With<Subtask>, Without<ActiveTurn>)>,
         background: BackgroundWork,
         mut commands: Commands| {
            // The stop ends the wait for its result now.
            let agent = stop.event_target();
            if !stop.idle()
                && matches!(workers.get(agent), Ok(Lifecycle::Working))
                && background.awaiting(agent)
            {
                commands.entity(agent).insert(stopped_result());
            }
        },
    )
    .add_observer(
        |built: On<Add<ModelRequest>>,
         calls: Query<&CallOf, With<TurnCall>>,
         mut commands: Commands| {
            if let Ok(of) = calls.get(built.entity) {
                commands.entity(of.0).try_remove::<LostResult>();
            }
        },
    )
    .add_observer(step_on_turn_end)
    .add_observer(report_when_finished)
    .add_observer(settle_report)
    .add_systems(PostStartup, report_after_restore.before(now::wake))
    .add_systems(
        Last,
        stop_background_workers
            .in_set(OnAppExitSystems)
            .after(now::leave)
            .before(StopTurnsOnExit)
            .run_if(on_message::<AppExit>),
    );
}

/// An agent as the subagent tools see it.
#[derive(QueryData)]
pub(super) struct AgentData {
    pub(super) entity: Entity,
    pub(super) id: &'static AgentId,
    pub(super) subtask: Has<Subtask>,
    pub(super) title: Option<&'static AgentTitle>,
    pub(super) peers: Has<Peers>,
    pub(super) busy: Has<ActiveTurn>,
    pub(super) lifecycle: Option<&'static Lifecycle>,
    pub(super) parent: Option<&'static SpawnedBy>,
    recovered: Has<Recovered>,
}

/// On a subagent whose report a restart makes anew: it starts no turn.
#[derive(Component)]
struct Recovered;

/// The agents, the reports they wait for and the open `wait` calls.
#[derive(SystemParam)]
pub(super) struct Agents<'w, 's> {
    pub(super) agents: Query<'w, 's, AgentData>,
    ledgers: Query<'w, 's, &'static mut Awaiting>,
    background: BackgroundWork<'w, 's>,
    work: Query<'w, 's, &'static AgentWork>,
    /// The messages to each agent its model has not read yet: accepted
    /// (`true`), or on their way.
    inboxes: Query<
        'w,
        's,
        (
            &'static mut Incoming,
            &'static ForAgent,
            Has<Started>,
            Has<Report>,
            Has<Restored>,
        ),
        (Without<Outcome>, Without<SupersededBy>),
    >,
    waits: Query<'w, 's, (&'static Awaits, &'static ForAgent), Without<Outcome>>,
    awaited_by: Query<'w, 's, &'static AwaitedBy>,
    /// The open tool calls' answers.
    calls: Query<'w, 's, &'static mut Decision, ToolCalls>,
    /// Where each reply call is, which names its request.
    pub(super) places: Query<'w, 's, &'static InReply>,
    pub(super) commands: Commands<'w, 's>,
}

/// The text returned to a `wait` call for `awaited` when `author` woke it.
pub(super) fn wait_woken_by(author: &Author, awaited: &AgentId) -> String {
    let short = awaited.short();
    match author.from.as_deref() {
        Some(from) if from == awaited.0 => format!("`{short}` sent you a message; it follows."),
        Some(from) => {
            let other = short_id(from);
            format!("`{other}` sent you a message while you waited on `{short}`; it follows.")
        }
        None if author.kind == AuthorKind::User => {
            format!("The user sent you a message while you waited on `{short}`; it follows.")
        }
        None => format!("A message arrived while you waited on `{short}`; it follows."),
    }
}

/// Only a turn boundary can release waits belonging to other recipients.
enum WaitEnd {
    Turn,
    Delivered(Entity),
    Taken(Entity),
}

impl Agents<'_, '_> {
    /// Decides the open tool call `call` with `outcome`.
    pub(super) fn answer(&mut self, call: Entity, outcome: impl Into<Resolution>) {
        if let Ok(mut decision) = self.calls.get_mut(call) {
            decision.decide(Decider::plugin(ORIGIN), outcome);
        }
    }

    /// Whether `waiter` has an open `wait` for `awaited`.
    pub(super) fn waits_for(&self, waiter: Entity, awaited: Entity) -> bool {
        self.awaited_by
            .relationship_sources::<AwaitedBy>(awaited)
            .any(|call| self.waits.get(call).is_ok_and(|(_, of)| of.0 == waiter))
    }

    /// The last obligation survives every earlier report. Only a report
    /// naming this request can settle it before inbox acceptance.
    pub(super) fn last(&self, asker: Entity, to: &AgentId) -> Option<&RequestId> {
        let ledger = self.ledgers.get(asker).ok()?;
        let last = &ledger.0.iter().rfind(|r| r.to == *to)?.id;
        (!self.on_its_way(asker, to, Some(last))).then_some(last)
    }

    /// Can `from` block on `to`? Sending releases direct waits for the
    /// sender, not indirect dependencies.
    pub(super) fn reaches(&self, from: Entity, to: Entity, sending: bool) -> bool {
        // An unrelated waiter is released at turn end. An asker needs
        // the report, which may depend on further turns after this one.
        let wakes_direct = sending
            || self
                .agents
                .get(to)
                .is_ok_and(|a| self.on_its_way(from, a.id, None));
        let needs_report = |waiter, target| {
            self.agents.get(target).is_ok_and(|worker| {
                sending || !worker.busy || self.last(waiter, worker.id).is_some()
            })
        };
        let mut seen = std::collections::HashSet::new();
        let mut stack = vec![(from, needs_report(to, from))];
        while let Some((agent, report)) = stack.pop() {
            if agent == to {
                return true;
            }
            if !seen.insert((agent, report)) {
                continue;
            }
            if report && self.ledgers.get(agent).is_ok_and(|a| !a.0.is_empty()) {
                for worker in &self.agents {
                    if self.last(agent, worker.id).is_some() {
                        stack.push((worker.entity, true));
                    }
                }
            }
            let work = self.work.relationship_sources::<AgentWork>(agent);
            for (wait, _) in self.waits.iter_many(work).flatten() {
                if !(wakes_direct && agent == from && wait.0 == to) {
                    stack.push((wait.0, needs_report(agent, wait.0)));
                }
            }
        }
        false
    }

    /// Whether a message from `from` to `to` is there that `to`'s model
    /// has not read yet: with `request`, the report on it. One a restart
    /// brought back has no [`Report`].
    pub(super) fn on_its_way(
        &self,
        to: Entity,
        from: &AgentId,
        request: Option<&RequestId>,
    ) -> bool {
        let work = self.work.relationship_sources::<AgentWork>(to);
        self.inboxes
            .iter_many(work)
            .flatten()
            .any(|(sent, _, _, report, restored)| {
                let names = |id| sent.author.request.as_ref() == Some(id);
                sent.author.from.as_ref() == Some(&from.0)
                    && request.is_none_or(|id| (report || restored) && names(id))
            })
    }

    /// Whether a message has arrived. A wait takes queued messages with
    /// the next model call, whether the wait or the message came first.
    pub(super) fn steer(&mut self, to: Entity, from: &AgentId) -> bool {
        let work = self.work.relationship_sources::<AgentWork>(to);
        let mut inbox = self.inboxes.iter_many_mut(work).matched();
        let mut found = false;
        while let Some((mut message, _, accepted, ..)) = inbox.fetch_next() {
            if accepted && message.author.from.as_ref() == Some(&from.0) {
                found = true;
                if message.mode == DeliveryMode::Queue {
                    message.mode = DeliveryMode::Steer;
                }
            }
        }
        found
    }

    /// If an accepted message that joins the turn already waits in `to`'s inbox, the text
    /// that ends a `wait` on `awaited` at once.
    pub(super) fn pending_steer(&self, to: Entity, awaited: &AgentId) -> Option<String> {
        let work = self.work.relationship_sources::<AgentWork>(to);
        self.inboxes
            .iter_many(work)
            .flatten()
            .find(|(message, _, accepted, ..)| *accepted && message.mode.joins_turn())
            .map(|(message, ..)| wait_woken_by(&message.author, awaited))
    }

    /// End every open `wait` of `to` when an accepted message arrives that
    /// joins its turn.
    fn release_steering_waits(&mut self, to: Entity, author: &Author) {
        let work = self.work.relationship_sources::<AgentWork>(to);
        let open: Vec<(Entity, Entity)> = work
            .filter_map(|call| {
                let (&Awaits(awaited), &ForAgent(waiter)) = self.waits.get(call).ok()?;
                (waiter == to).then_some((call, awaited))
            })
            .collect();
        for (call, awaited) in open {
            let Ok(target) = self.agents.get_inner(awaited) else {
                continue;
            };
            let output = wait_woken_by(author, target.id);
            self.commands.entity(call).remove::<Awaits>();
            self.answer(call, answered(output));
        }
    }

    /// End waits on delivery to one recipient, or at turn end for waiters
    /// with no report or message still due.
    fn release_waits(&mut self, sender: Entity, end: WaitEnd) {
        let (Ok(by), Ok(agent)) = (
            self.awaited_by.get_inner(sender),
            self.agents.get_inner(sender),
        ) else {
            return;
        };
        let short = agent.id.short();
        let mut released = false;
        for call in by.iter() {
            let Ok((_, of)) = self.waits.get(call) else {
                continue;
            };
            let output = match end {
                WaitEnd::Delivered(to) | WaitEnd::Taken(to) if to != of.0 => continue,
                WaitEnd::Delivered(_) => format!("`{short}` sent you a message; it follows."),
                _ if self.on_its_way(of.0, agent.id, None) => continue,
                // Pending mail can justify a wait that would otherwise cycle.
                // Once taken, only keep waiting for a reachable report.
                WaitEnd::Taken(to) => {
                    if self.last(to, agent.id).is_some() && !self.reaches(sender, to, false) {
                        continue;
                    }
                    format!("A plugin handled the message from `{short}`.")
                }
                WaitEnd::Turn if self.last(of.0, agent.id).is_some() => continue,
                WaitEnd::Turn => format!("`{short}` ended its turn without a message for you."),
            };
            self.commands.entity(call).remove::<Awaits>();
            self.answer(call, answered(output));
            released = true;
        }
        if released && let WaitEnd::Delivered(to) = end {
            self.steer(to, agent.id);
        }
    }
}

/// Tells `agent`, a subagent with [`Peers`], about them, as the subagent role
/// does, while it has `message` and `wait` to reach them:
/// again whenever its access is set, as when a restore inserts the saved one
/// after its other components, or the kernel keeps it within its parent's.
/// Decided as the commands apply, so two calls in one flush give one role.
fn brief_peer(set: On<Insert<(Peers, ToolAccess)>>, mut commands: Commands) {
    let agent = set.entity;
    commands.queue(move |world: &mut World| {
        let reaches = world
            .get::<ToolAccess>(agent)
            .filter(|_| world.get::<Peers>(agent).is_some())
            .is_some_and(|access| access.allows(MESSAGE) && access.allows(WAIT));
        let shown = world.get::<AgentSections>(agent).and_then(|sections| {
            sections.iter().find(|&e| {
                world
                    .get::<PromptSection>(e)
                    .is_some_and(|s| s.tag == PEER_TAG)
            })
        });
        match (reaches, shown) {
            (true, None) => {
                world.spawn(role(agent, 1, PEER_TAG, PEER_ROLE));
            }
            (false, Some(section)) => {
                world.despawn(section);
            }
            _ => {}
        }
    });
}

/// The tag of the peer role's prompt section.
const PEER_TAG: &str = "peer_role";

/// Tells a subagent its [`Environment`] in a prompt section of its own,
/// after the app's facts about the machine.
fn brief_environment(
    added: On<Add<Environment>>,
    known: Query<&Environment>,
    mut commands: Commands,
) {
    let Ok(Environment(text)) = known.get(added.entity) else {
        return;
    };
    let text = format!("What the agent that started you knows of your environment:\n{text}");
    let tag = "known_environment";
    let section = PromptSection::new(PromptSection::ORDER_ENVIRONMENT + 1, tag, text);
    commands.spawn((Name::new(tag), section, SectionOf(added.entity)));
}

/// The prompt section of `agent`'s role `tag`, `after` other roles.
fn role(agent: Entity, after: i32, tag: &'static str, text: &str) -> impl Bundle {
    let section = PromptSection::new(PromptSection::ORDER_ROLE + after, tag, text);
    (Name::new(tag), section, SectionOf(agent))
}

/// A result was lost after the turn's latest model request was built.
/// An answer to that request cannot report the unfinished work as done.
#[derive(Component)]
struct LostResult;

/// Silent delivery, gate takeover and supersession can all leave the
/// worker without a next turn. Supersession settles without an outcome.
fn background_ended(
    event: On<Add<(Started, Outcome, Settled)>>,
    results: Query<(&BackgroundResult, Has<Started>, Has<Outcome>, Has<Settled>)>,
    workers: Query<(Option<&ActiveTurn>, &Lifecycle), With<Subtask>>,
    mut agents: Agents,
) {
    // Only the first of the three transitions retires the receipt.
    let agent = match results.get(event.entity) {
        Ok((result, true, false, false))
            if agents
                .inboxes
                .get(event.entity)
                .is_ok_and(|(m, ..)| m.mode == DeliveryMode::Inform) =>
        {
            result.agent()
        }
        Ok((result, false, true, false) | (result, false, false, true)) => result.agent(),
        _ => return,
    };
    let Ok((turn, Lifecycle::Working)) = workers.get(agent) else {
        return;
    };
    if let Some(turn) = turn {
        agents.commands.entity(turn.turn()).insert(LostResult);
    } else {
        agents.park(agent, true);
    }
}

/// Emit idle workers' stop notes before the kernel snapshots the inboxes.
/// Acceptance of its cancellation messages would be too late to save them.
/// One that is [`CutOff`] goes on after the restart.
fn stop_background_workers(
    workers: Query<(Entity, &Lifecycle), (With<Subtask>, Without<ActiveTurn>, Without<CutOff>)>,
    background: BackgroundWork,
    mut commands: Commands,
) {
    for (agent, state) in &workers {
        if matches!(state, Lifecycle::Working) && background.awaiting(agent) {
            commands.entity(agent).insert(stopped_result());
        }
    }
}

fn stopped_result() -> Lifecycle {
    let why = "the last result did not resume the waiting agent";
    let stopped = not_finished(why, true, &Touches::Independent);
    Lifecycle::Finished(ReportBody::StopNote(format!("{stopped} {NO_ANSWER}")))
}

/// A subagent stays working until its background calls return, then waits
/// for any outstanding reports. One a stop reached reports a
/// [`ReportBody::StopNote`] and waits on no one.
fn step_on_turn_end(
    settled: On<Add<Settled>>,
    turns: Query<(&TurnOutcome, &ForAgent, Has<Restored>, Has<LostResult>)>,
    idle: Query<&Conversation, (With<Subtask>, Without<ActiveTurn>)>,
    mut agents: Agents,
) {
    let Ok((outcome, &ForAgent(agent), restored, lost)) = turns.get(settled.entity) else {
        return;
    };
    agents.release_waits(agent, WaitEnd::Turn);
    let Ok(conversation) = idle.get(agent) else {
        return;
    };
    // A restored turn that ends stopped ended with the restart.
    let early = matches!(outcome, TurnOutcome::Stopped(stop)
        if restored || !stop.alone());
    if !early && agents.park(agent, lost && matches!(outcome, TurnOutcome::Answered(_))) {
        return;
    }
    let step = ended(finished(conversation, false).0, early);
    agents.commands.entity(agent).insert(step);
}

/// The last step of a subagent that reports `text`, as a note when `stopped`.
fn ended(text: String, stopped: bool) -> Lifecycle {
    Lifecycle::Finished(match stopped {
        true => ReportBody::StopNote(text),
        false => ReportBody::Reply(text),
    })
}

/// One report per asker, naming the newest request it covers. A stopped
/// worker sends a note that starts no turn.
fn report_when_finished(inserted: On<Insert<Lifecycle>>, mut agents: Agents) {
    let agent = inserted.entity;
    let Ok(sender) = agents.agents.get(agent) else {
        return;
    };
    let Some(Lifecycle::Finished(body)) = sender.lifecycle else {
        return;
    };
    let mut from = Author::agent(sender.id.clone(), None);
    if let Some(title) = sender.title.filter(|_| sender.subtask) {
        from = from.titled(title.0.clone());
    }
    let (text, mode) = match body {
        ReportBody::Reply(text) => (text, DeliveryMode::Steer),
        ReportBody::StopNote(text) => {
            from.kind = AuthorKind::Plugin(ORIGIN.to_owned());
            (text, DeliveryMode::Inform)
        }
    };
    for asker in &agents.agents {
        let Some(last) = agents.last(asker.entity, sender.id) else {
            continue;
        };
        let mut author = from.clone();
        author.request = Some(last.clone());
        let mut report = agents.commands.spawn((
            Incoming::new(text.as_str(), mode).with_author(author),
            ForAgent(asker.entity),
            Report,
        ));
        if sender.recovered {
            report.insert(Restored);
        }
    }
    agents.commands.entity(agent).try_remove::<Recovered>();
    agents.release_waits(agent, WaitEnd::Turn);
}

impl Agents<'_, '_> {
    /// A steering report on its way will wake the asker. A stopped worker's note
    /// will not, whether it appears before or after the asker's turn ends.
    fn park(&mut self, agent: Entity, settled: bool) -> bool {
        // A receipt is not an answer. The call hands this obligation to
        // its message before a gate can take the result.
        if self.background.awaiting(agent) {
            return true;
        }
        let empty = Awaiting::default();
        let ledger = self.ledgers.get(agent).unwrap_or(&empty);
        if !settled && ledger.0.is_empty() {
            return false;
        }
        let mut open = std::borrow::Cow::Borrowed(ledger);
        // At report insertion the reverse AgentWork link may still be deferred.
        for (report, of, _, is_report, _) in &self.inboxes {
            if is_report && of.0 == agent && report.mode == DeliveryMode::Inform {
                open.to_mut().settle(&report.author);
            }
        }
        if let Some(next) = open
            .0
            .iter()
            .find_map(|r| r.to.find_in(self.agents.iter().map(|a| (a.entity, a.id))))
        {
            self.commands
                .entity(agent)
                .insert(Lifecycle::WaitingOn(next));
        } else {
            self.commands.entity(agent).insert(stopped_result());
        }
        true
    }
}

/// Report emission, acceptance and takeover have different consequences.
/// Only acceptance or takeover settles debt. Shutdown can leave no pass to
/// accept a stop note, so propagate it as soon as it appears.
fn settle_report(
    arrived: On<Add<(Report, Started, Outcome)>>,
    restored: Query<Has<Admitted>, With<Restored>>,
    done: Query<(&Incoming, &ForAgent, Has<Report>), (With<Outcome>, Without<Started>)>,
    mut agents: Agents,
) {
    let event = arrived.entity;
    let (message, &ForAgent(to), report, end) = match agents.inboxes.get(event) {
        Ok((m, of, started, report, _)) => {
            (m, of, report, started.then_some(WaitEnd::Delivered(of.0)))
        }
        Err(_) => {
            let Ok((m, of, report)) = done.get(event) else {
                return;
            };
            (m, of, report, Some(WaitEnd::Taken(of.0)))
        }
    };
    let mode = message.mode;
    let author = message.author.clone();
    let taken = matches!(end, Some(WaitEnd::Taken(_)));
    // A `wait` would keep back a message that comes after the calls too.
    let delivered_steer = matches!(end, Some(WaitEnd::Delivered(_))) && mode.joins_turn();
    if delivered_steer && !agents.awaited_by.is_empty() {
        agents.release_steering_waits(to, &author);
    }
    let Some(from) = &author.from else {
        return;
    };
    let restored = restored.get(event).ok();
    // One judged only after the restart starts no turn.
    let judged = restored == Some(true);
    let silent = mode == DeliveryMode::Inform || taken || judged;
    // Restored inbox messages carry their author but no transient Report marker.
    let settled = end.is_some()
        && (report || restored.is_some())
        && agents
            .ledgers
            .get_mut(to)
            .is_ok_and(|mut open| open.settle(&author));
    let reconsider = (report || judged) && silent && (settled || end.is_none());
    // A wait can depend on an older message even after a newer report
    // settled the whole prefix. Recheck the recipient on every takeover.
    if let Some(end) = end
        && !delivered_steer
        && !agents.awaited_by.is_empty()
        && let Some(sender) = agents.agents.iter_inner().find(|a| a.id.0 == *from)
    {
        agents.release_waits(sender.entity, end);
    }
    if reconsider
        && let Ok(asker) = agents.agents.get(to)
        && asker.subtask
        && !asker.busy
        && matches!(asker.lifecycle, None | Some(Lifecycle::WaitingOn(_)))
    {
        agents.park(to, settled);
    }
}

/// After a restore, takes off each agent's [`Awaiting`] the requests whose
/// report is in its conversation (those its agent had accepted settled as
/// they came back) or whose agent is gone. An idle subagent that owes a
/// report and waits on no one reports again, unless its report came back and
/// is still to be judged.
fn report_after_restore(
    agents: Query<(Entity, &AgentId), With<Conversation>>,
    mut ledgers: Query<(Entity, &Conversation, &mut Awaiting)>,
    messages: Query<(&Incoming, &ForAgent), With<Restored>>,
    idle: Query<(Entity, &Conversation), (With<Subtask>, Without<ActiveTurn>, Without<CutOff>)>,
    mut commands: Commands,
) {
    let ids: std::collections::HashMap<_, _> =
        agents.iter().map(|(entity, id)| (id, entity)).collect();
    let mut owing = bevy_ecs::entity::EntityHashSet::default();
    for (asker, conversation, mut awaiting) in &mut ledgers {
        let before = awaiting.0.len();
        if before == 0 {
            continue;
        }
        // Restoration can only remove requests. Mark the ledger only when it shrank.
        let open = awaiting.bypass_change_detection();
        for author in conversation.entries().filter_map(|entry| entry.author) {
            open.settle(author);
        }
        open.0.retain(|r| ids.contains_key(&r.to));
        let mut owed = Awaiting(open.0.clone());
        for (message, _) in messages.iter().filter(|(_, of)| of.0 == asker) {
            owed.settle(&message.author);
        }
        owing.extend(owed.0.iter().filter_map(|r| ids.get(&r.to).copied()));
        if open.0.len() != before {
            awaiting.set_changed();
        }
    }
    for (agent, conversation) in &idle {
        let waiting = ledgers.get(agent).is_ok_and(|(.., a)| !a.0.is_empty());
        if owing.contains(&agent) && !waiting {
            // What it said last answers no request it has not read.
            // Rig's own tell it of its calls and ask nothing.
            let unread = |(message, of): (&Incoming, &ForAgent)| {
                let author = &message.author;
                of.0 == agent && author.request.is_some() && author.kind != AuthorKind::Rig
            };
            let (text, stopped) = finished(conversation, messages.iter().any(unread));
            let end = (Recovered, ended(text, stopped));
            commands.entity(agent).insert(end);
        }
    }
}

pub(super) fn final_answer(log: &Conversation) -> Option<String> {
    let TurnEnd::Answered { answer } = log.turns().next_back()?.1.end? else {
        return None;
    };
    log.messages().get(log.index_of(answer?)?)?.final_answer()
}

/// What a subagent whose last turn ended as `conversation` reports: its
/// answer, or why there is none and what it said last, and whether a stop
/// ended the turn, worded as rig-core's [`not_finished`]; that a restart did
/// if a message it was sent is `unread`.
fn finished(conversation: &Conversation, unread: bool) -> (String, bool) {
    let failed = |why: &str| match last_words(conversation) {
        Some(said) => format!("{why}\n\nIt had said: {said}\n\n{NO_ANSWER}"),
        None => format!("{why} {NO_ANSWER}"),
    };
    let end = conversation
        .turns()
        .next_back()
        .and_then(|(_, turn)| turn.end)
        .filter(|_| !unread);
    let by = match end {
        Some(TurnEnd::Answered { .. }) => {
            let answer = final_answer(conversation);
            let none = "Failed: the subagent ended without a final message.";
            return (answer.unwrap_or_else(|| failed(none)), false);
        }
        Some(TurnEnd::Failed { why, .. }) => return (failed(&format!("Failed: {why}")), false),
        Some(TurnEnd::Stopped { by, .. }) => by,
        None => Some(StopCause::Restarted),
    };
    let why = match by {
        Some(StopCause::User) => "the user stopped the subagent before it answered".to_owned(),
        Some(StopCause::Restarted) => {
            "the session restarted before the subagent answered".to_owned()
        }
        Some(cause) => cause.to_string(),
        None => "the subagent was stopped before it answered".to_owned(),
    };
    let why = not_finished(&why, true, &Touches::Independent);
    (failed(&why), true)
}

/// What the model said last in the conversation's last request: the text
/// of its last message with text since the last message that was not a
/// tool's result.
fn last_words(conversation: &Conversation) -> Option<String> {
    for message in conversation.messages().iter().rev() {
        match &**message {
            Message::Assistant(reply) => {
                let parts = reply.content.iter().filter_map(AssistantContent::as_text);
                let text: Vec<&str> = parts
                    .map(str::trim)
                    .filter(|text| !text.is_empty())
                    .collect();
                if !text.is_empty() {
                    return Some(text.join("\n\n"));
                }
            }
            Message::User { content }
                if content.iter().all(|part| part.as_tool_result().is_some()) => {}
            _ => return None,
        }
    }
    None
}
