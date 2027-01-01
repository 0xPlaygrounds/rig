//! The agents of a session, read and written to from the user's other
//! machines. The plugin answers requests inside the app that runs the session,
//! with a terminal view or without one. All it shows and keeps is in the
//! session's own log.
//!
//! ```no_run
//! use rig_harness::prelude::*;
//! use rig_node::{Node, NodePlugin};
//!
//! let mut app = App::new();
//! app.add_plugins(NodePlugin::new("this node", "this session"));
//! app.finish();
//! let client = app.world().resource::<Node>().client();
//! ```

mod queue;
mod rows;

use std::collections::{BTreeMap, VecDeque};
use std::sync::Mutex;
use std::sync::mpsc::Receiver;

use bevy_ecs::system::SystemParam;
use rig_harness::ask::TypedElsewhere;
use rig_harness::prelude::*;
use rig_harness::rig_core::conversation::{
    Aside, AsideId, Change, Conversation as Saved, Entry, MessageId, RequestId,
};
use rig_harness::rig_core::tool::feedback::not_finished;
use rig_harness::rig_core::tool::{ToolErrorKind, ToolOutput, content_hash};
use rig_harness::rig_ecs::session_log::{SessionLog, SessionStore};
use rig_harness::rig_ecs::{Persist, WriteLogs};
use rig_memory::{summarized_in_log, summary_in};
use rig_nodes::{Op, Origin, Reject, Reply, Request, Row};
use serde::{Deserialize, Serialize};
use tokio::sync::oneshot;

pub use queue::{Admit, Client};
use queue::{Asked, PLACES, queue};
use rows::{Live, UNCERTAIN, first_change, rows};

/// The kind of the aside that keeps a command that was taken. An append with
/// one is on disk before it returns (`rig_memory::SYNCED_KINDS`).
const TAKEN: &str = "rig.taken";
/// The same once the agent has the message, or the turn was stopped.
const DONE: &str = "rig.taken.done";
/// How many changes back a reader can be and still get only those.
const KEPT_CHANGES: usize = 256;

/// The result of a call whose answer was lost, in words that tell the model
/// and the person that its effect is uncertain.
///
/// ```
/// assert!(rig_node::lost().is_error());
/// ```
pub fn lost() -> ToolResult {
    let text = not_finished("the result was lost", true, &Touches::Independent);
    let text = format!("{text} {UNCERTAIN}");
    ToolResult::failed(
        ToolExecutionError::new(ToolErrorKind::Other, text.clone())
            .with_model_output(ToolOutput::text(text)),
    )
}

/// Adds the word to the result of a call that was cut off while it ran: by a
/// stop, a restart, a timeout or a lost network. Rig and the tools only say
/// that it may have partly run.
fn say_uncertain(
    answered: On<Add<Outcome>>,
    mut calls: Query<(&mut Outcome, Has<Started>, Has<Interrupted>), With<ToolRequest>>,
) {
    let Ok((mut outcome, started, interrupted)) = calls.get_mut(answered.entity) else {
        return;
    };
    let result = outcome.tool_result();
    let cut = [
        ToolErrorKind::Cancelled,
        ToolErrorKind::Timeout,
        ToolErrorKind::Network,
    ];
    let text = result.output().render();
    if !(started || interrupted)
        || !cut.iter().any(|kind| result.is_error_kind(*kind))
        || text.contains(UNCERTAIN)
    {
        return;
    }
    if let Some(answer) = outcome.review() {
        let text = format!("{text} {UNCERTAIN}");
        *answer = result.with_output(ToolOutput::text(text)).into();
    }
}

/// A command that was taken, as an aside of the agent's conversation.
#[derive(Serialize, Deserialize)]
struct Taken {
    peer: String,
    id: String,
    /// The hash of all it asked.
    asked: String,
}

/// On a message from another machine, until the agent has it.
#[derive(Component)]
struct SentBy {
    peer: String,
    receipt: AsideId,
}

/// What the readers of an agent were given.
#[derive(Component, Default)]
struct View {
    /// What the rows were made of: the conversation, the rest, and how many
    /// summaries.
    made_of: Option<(u64, Live, usize)>,
    rows: Vec<Row>,
    through: u64,
    /// Each change: what `through` became, and the first row that changed.
    changes: VecDeque<(u64, usize)>,
}

/// What the summaries of an agent's conversation replaced.
#[derive(Component, Default)]
struct Replaced(BTreeMap<MessageId, Vec<Entry>>);

/// The commands of this frame, answered once it is saved.
#[derive(Resource, Default)]
struct Waiting(Vec<(Entity, oneshot::Sender<Reply>)>);

/// This session, as other machines name it.
#[derive(Resource)]
pub struct Node {
    node: String,
    session: String,
    client: Client,
    asked: Mutex<Receiver<Asked>>,
    /// The last `through` given. It begins above those of every earlier run.
    last: u64,
    /// The machines whose waiting messages are to be dropped.
    removed: Vec<String>,
}

impl Node {
    /// What asks this session.
    pub fn client(&self) -> Client {
        self.client.clone()
    }

    /// Drops what the machine `peer` sent and no agent has begun. Its right to
    /// ask is the transport's to take, first.
    pub fn remove(&mut self, peer: impl Into<String>) {
        self.removed.push(peer.into());
    }
}

/// Answers other machines. It needs the kernel's `AgentPlugin` and
/// `SessionLogPlugin`.
pub struct NodePlugin {
    node: String,
    session: String,
}

impl NodePlugin {
    /// For the session `session` of the machine `node`, by the names the
    /// targets of requests give them.
    pub fn new(node: impl Into<String>, session: impl Into<String>) -> Self {
        let (node, session) = (node.into(), session.into());
        Self { node, session }
    }
}

impl Plugin for NodePlugin {
    fn build(&self, app: &mut App) {
        app.add_observer(say_uncertain)
            .add_observer(begun)
            .init_resource::<Waiting>()
            .add_systems(PostStartup, read_replaced)
            .add_systems(PreUpdate, answer)
            .add_systems(Persist, (keep_replaced, confirm).chain().after(WriteLogs));
    }

    /// Once the app has the wake of its loop.
    fn finish(&self, app: &mut App) {
        let wake = app.world_mut().get_resource_or_init::<Wake>().clone();
        let (client, asked) = queue(wake);
        app.insert_resource(Node {
            node: self.node.clone(),
            session: self.session.clone(),
            client,
            asked: Mutex::new(asked),
            last: now_ms(),
            removed: Vec::new(),
        });
    }
}

/// Keeps what a compaction takes out of a conversation, for the readers.
fn keep_replaced(
    mut changed: MessageReader<ConversationChanged>,
    store: Option<Res<SessionStore>>,
    agents: Query<&AgentId>,
    mut commands: Commands,
) {
    for ConversationChanged { agent, change } in changed.read() {
        let compacts = summary_in(&change.change).is_some();
        if !compacts && !matches!(change.change, Change::Reset { .. }) {
            continue;
        }
        // The log has it, as this frame is written.
        if let (Some(store), Ok(id)) = (&store, agents.get(*agent))
            && let Ok(replaced) = summarized_in_log(&*store.0, &id.0)
        {
            commands.entity(*agent).try_insert(Replaced(replaced));
        }
    }
}

/// The same of a session that was opened again.
fn read_replaced(
    store: Option<Res<SessionStore>>,
    agents: Query<(Entity, &AgentId)>,
    mut commands: Commands,
) {
    let Some(store) = store else { return };
    for (agent, id) in &agents {
        if let Ok(replaced) = summarized_in_log(&*store.0, &id.0)
            && !replaced.is_empty()
        {
            commands.entity(agent).try_insert(Replaced(replaced));
        }
    }
}

/// The agent has the message, so its receipt needs nothing to prove it.
fn begun(
    delivered: On<Add<DeliveredAs>>,
    messages: Query<(&SentBy, &ForAgent)>,
    mut agents: Query<&mut Conversation>,
) {
    if let Ok((from, agent)) = messages.get(delivered.entity)
        && let Ok(mut conversation) = agents.get_mut(agent.0)
        && let Some(receipt) = conversation.aside(from.receipt).cloned()
    {
        let receipt = Aside {
            kind: DONE.to_owned(),
            ..receipt
        };
        conversation.replace_aside(from.receipt, receipt);
    }
}

#[derive(SystemParam)]
struct Agents<'w, 's> {
    agents: Query<
        'w,
        's,
        (
            Entity,
            &'static AgentId,
            &'static mut Conversation,
            Option<&'static ActiveTurn>,
            Option<&'static mut View>,
            Option<&'static Replaced>,
        ),
        With<Agent>,
    >,
    turns: Query<'w, 's, (&'static Turn, Option<&'static Calls>)>,
    tools: Query<
        'w,
        's,
        (
            &'static ForAgent,
            &'static InReply,
            Has<Started>,
            Option<&'static Outcome>,
        ),
        With<ToolRequest>,
    >,
    partials: Query<'w, 's, &'static Partial, With<TurnCall>>,
    messages: Query<
        'w,
        's,
        (
            Entity,
            &'static Incoming,
            &'static ForAgent,
            &'static Effect,
            &'static Decision,
        ),
        (Without<Outcome>, Without<Settled>),
    >,
    commands: Commands<'w, 's>,
}

impl Agents<'_, '_> {
    /// Brings the view of `agent` up to date, and gives it to `read` with the
    /// turn that runs.
    fn view<T>(
        &mut self,
        agent: Entity,
        last: &mut u64,
        read: impl FnOnce(&View, Option<u64>) -> T,
    ) -> Option<T> {
        let (_, _, conversation, active, view, replaced) = self.agents.get_mut(agent).ok()?;
        let active = active.and_then(|active| self.turns.get(active.turn()).ok());
        let calls = active.and_then(|(_, calls)| calls);
        let partials = calls.into_iter().flat_map(Calls::iter);
        let partials = partials.filter_map(|call| self.partials.get(call).ok());
        let mut live = Live {
            partial: partials.map(|partial| partial.text.as_str()).collect(),
            ..Live::default()
        };
        for (_, at, started, outcome) in self.tools.iter().filter(|(of, ..)| of.0 == agent) {
            let outcome = outcome.map(|outcome| {
                let result = outcome.tool_result();
                (!result.is_success(), result.output().render())
            });
            live.calls.push((at.at(), started, outcome));
        }
        for (_, message, _, effect, decision) in
            (self.messages.iter()).filter(|(_, _, of, ..)| of.0 == agent)
        {
            if !decision.is_decided() {
                let text = message.joined_text();
                let (id, author) = (effect.id().as_u64(), message.author.clone());
                live.waiting.push((id, author, text));
            }
        }
        live.waiting.sort_by_key(|(id, ..)| *id);
        let mut fresh = View::default();
        let (mut kept, known) = match view {
            Some(view) => (Some(view), true),
            None => (None, false),
        };
        let view = kept.as_deref_mut().unwrap_or(&mut fresh);
        let none = BTreeMap::new();
        let replaced = replaced.map_or(&none, |replaced| &replaced.0);
        let made_of = Some((conversation.revision(), live, replaced.len()));
        if view.made_of != made_of {
            let live = made_of.as_ref().map(|(_, live, _)| live);
            let now = rows(&conversation, replaced, live.unwrap_or(&Live::default()));
            if let Some(at) = first_change(&view.rows, &now).or((!known).then_some(0)) {
                *last += 1;
                view.through = *last;
                view.changes.push_back((*last, at));
                if view.changes.len() > KEPT_CHANGES {
                    view.changes.pop_front();
                }
                view.rows = now;
            }
            view.made_of = made_of;
        }
        let answer = read(view, active.map(|(turn, _)| turn.index));
        if !known {
            self.commands.entity(agent).try_insert(fresh);
        }
        Some(answer)
    }
}

/// What a reader that stands at `after` needs.
fn since(view: &View, turn: Option<u64>, after: Option<u64>) -> Reply {
    let through = view.through;
    // All that came after it is known only if the first of it is.
    let known = after.filter(|after| {
        *after == through
            || view
                .changes
                .front()
                .is_some_and(|(first, _)| first <= after)
    });
    let Some(after) = known.filter(|after| *after <= through) else {
        let rows = view.rows.clone();
        return Reply::Snapshot {
            through,
            turn,
            rows,
        };
    };
    let later = view.changes.iter().filter(|(change, _)| *change > after);
    let at = later.map(|(_, at)| *at).min().unwrap_or(view.rows.len());
    Reply::Delta {
        after,
        through,
        turn,
        at,
        rows: view.rows.get(at..).unwrap_or_default().to_vec(),
    }
}

/// The receipt of `id` from `peer`, and whether the message it is for is known
/// to have come in.
fn receipt(conversation: &Saved, peer: &str, id: &str) -> Option<(AsideId, Taken, bool)> {
    conversation.asides().rev().find_map(|(at, aside)| {
        let done = aside.kind == DONE;
        let taken: Taken = aside.read(if done { DONE } else { TAKEN })?;
        (taken.peer == peer && taken.id == id).then_some((at, taken, done))
    })
}

/// Answers what was asked since the last frame, at most as much as can wait.
fn answer(
    mut node: ResMut<Node>,
    mut agents: Agents,
    mut waiting: ResMut<Waiting>,
    messages: Query<(Entity, &SentBy, Has<DeliveredAs>)>,
) {
    let node = &mut *node;
    for peer in node.removed.drain(..) {
        for (message, from, begun) in &messages {
            if from.peer == peer && !begun {
                // The copy kept for a restart goes with it.
                agents.commands.entity(message).try_despawn();
            }
        }
    }
    for _ in 0..PLACES {
        let asked = match node.asked.get_mut() {
            Ok(asked) => asked.try_recv(),
            Err(broken) => broken.into_inner().try_recv(),
        };
        let Ok(asked) = asked else { break };
        let (admitted, reply) = asked.take();
        let (peer, Request { target, op }) = match admitted {
            Ok(admitted) => admitted,
            Err(why) => {
                let _ = reply.send(Reply::Rejected(why));
                continue;
            }
        };
        let found = agents
            .agents
            .iter()
            .find(|(_, id, ..)| id.0 == target.agent);
        let found = found.filter(|_| target.node == node.node && target.session == node.session);
        let Some(agent) = found.map(|(agent, ..)| agent) else {
            let _ = reply.send(Reply::Rejected(Reject::Missing));
            continue;
        };
        if let Op::Read { after } = op {
            let read = agents.view(agent, &mut node.last, |view, turn| since(view, turn, after));
            let _ = reply.send(read.unwrap_or(Reply::Rejected(Reject::Missing)));
            continue;
        }
        match agents.command(agent, peer, op, &messages) {
            Ok(()) => waiting.0.push((agent, reply)),
            Err(why) => {
                let _ = reply.send(Reply::Rejected(why));
            }
        }
    }
}

impl Agents<'_, '_> {
    /// Does `op` for `peer`, or finds that it did. Answered once it is saved.
    fn command(
        &mut self,
        agent: Entity,
        peer: String,
        op: Op,
        messages: &Query<(Entity, &SentBy, Has<DeliveredAs>)>,
    ) -> Result<(), Reject> {
        let asked = serde_json::to_vec(&op).map_err(|_| Reject::Invalid)?;
        let asked = content_hash(&asked).0;
        let (Op::Submit { id, .. } | Op::Cancel { id, .. }) = &op else {
            return Err(Reject::Invalid);
        };
        if id.trim().is_empty() {
            return Err(Reject::Invalid);
        }
        let (_, _, mut conversation, active, ..) =
            self.agents.get_mut(agent).map_err(|_| Reject::Missing)?;
        if let Some((at, taken, done)) = receipt(&conversation, &peer, id) {
            if taken.asked != asked {
                return Err(Reject::Conflict);
            }
            // After a crash the receipt can be there without its message.
            let held = messages.iter().any(|(_, from, _)| from.receipt == at);
            return (done || held).then_some(()).ok_or(Reject::Uncertain);
        }
        let taken = Taken {
            peer: peer.clone(),
            id: id.clone(),
            asked,
        };
        let value = serde_json::to_value(taken).map_err(|_| Reject::Invalid)?;
        let keep = |conversation: &mut Saved, kind: &str| {
            let last = conversation.entries().next_back().map(|entry| entry.id);
            let receipt = Aside::new(kind, Author::plugin("rig-node"), value);
            conversation.add_aside(receipt.after(last))
        };
        match op {
            Op::Submit {
                id,
                text,
                from,
                queue,
            } => {
                if text.trim().is_empty() {
                    return Err(Reject::Invalid);
                }
                let receipt = keep(&mut conversation, TAKEN);
                let author = Author {
                    request: Some(RequestId(format!("{peer} {id}"))),
                    ..match from {
                        Origin::Person => Author::user(),
                        Origin::Program { name } => Author::plugin(name),
                    }
                };
                let mode = match queue {
                    true => DeliveryMode::Queue,
                    false => DeliveryMode::Steer,
                };
                // Literal, so that a `/` at its start runs nothing.
                let message = Incoming::new(text, mode).with_author(author).literal();
                let from = SentBy { peer, receipt };
                self.commands
                    .spawn((message, ForAgent(agent), from, TypedElsewhere));
            }
            Op::Cancel { turn, .. } => {
                let runs = active.and_then(|active| self.turns.get(active.turn()).ok());
                if runs.is_none_or(|(runs, _)| runs.index != turn) {
                    return Err(Reject::Stale);
                }
                keep(&mut conversation, DONE);
                self.commands.trigger(StopTurn::new(agent));
            }
            Op::Read { .. } => return Err(Reject::Invalid),
        }
        Ok(())
    }
}

/// Answers the commands of the frame, now that the log has them.
fn confirm(
    mut waiting: ResMut<Waiting>,
    mut node: ResMut<Node>,
    log: Option<Res<SessionLog>>,
    mut agents: Agents,
) {
    if waiting.0.is_empty() {
        return;
    }
    let saved = log.is_some_and(|log| log.failure().is_none());
    for (agent, reply) in waiting.0.drain(..) {
        let through = agents.view(agent, &mut node.last, |view, _| view.through);
        let answer = match through.filter(|_| saved) {
            Some(through) => Reply::Accepted { through },
            None => Reply::Rejected(Reject::Uncertain),
        };
        let _ = reply.send(answer);
    }
}

#[cfg(test)]
mod tests;
