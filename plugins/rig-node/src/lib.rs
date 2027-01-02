//! The agents of a session, read and written to from the user's other
//! machines. The plugin answers requests inside the app that runs the session,
//! with a terminal view or without one. All it shows and keeps is in the
//! session's own log.
//!
//! ```no_run
//! use rig_harness::prelude::*;
//!
//! App::new().add_plugins(rig_node::RigNodePlugin);
//! ```

#![cfg(unix)]

mod files;
mod host;
mod list;
mod notices;
mod owner;
mod queue;
mod rows;

use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};

use bevy_ecs::change_detection::Tick;
use bevy_ecs::system::SystemParam;
use rig_harness::ask::TypedElsewhere;
use rig_harness::host::session::{MarkSaved, ResumeWithoutMessages};
use rig_harness::prelude::*;
use rig_harness::rig_core::conversation::{
    Aside, Change, Conversation as Saved, Entry, MessageId, RequestId,
};
use rig_harness::rig_core::tool::{ToolContext, ToolErrorKind, ToolOutput, content_hash};
use rig_harness::rig_ecs::fork::AgentForked;
use rig_harness::rig_ecs::session_log::{SessionLog, SessionStore};
use rig_harness::rig_ecs::{Persist, WriteLogs};
use rig_memory::{summarized_in_log, summary_in};
use rig_nodes::{Cursor, Op, Origin, Reject, Reply, Request, Row, RowKind};
use serde::{Deserialize, Serialize};
use tokio::sync::oneshot;

use list::{Lines, listed};
pub use queue::Client;
use queue::{Asked, PLACES, Senders, queue};
use rows::{Ended, Live, UNCERTAIN, first_change, newest, rows, status, unanswered};

/// Shares this session with the machines paired by the launcher daemon.
#[derive(Default)]
pub struct RigNodePlugin;

/// The kind of the aside that keeps a command that was taken.
const TAKEN: &str = "rig.taken";
/// How many bytes of a row go in one part. Escaped once more, as JSON in JSON,
/// they are at most twice as many.
const PART: usize = 192 * 1024;
/// How many changes back a reader can be and still get only those.
const KEPT_CHANGES: usize = 256;

/// Saves of a call without a result of its own whether it ran, as [`Ended`]. Once
/// it began, only an answer of the tool itself says that it failed. After anything
/// else, such as a stop, a restart, a timeout or a server that went, nobody knows
/// what it did, and the result says so. What a restart brought back is known.
fn mark_ended(
    answered: On<Add<Outcome>>,
    mut calls: Query<
        (
            &mut Outcome,
            Option<&Published>,
            Option<&Footprint>,
            (Has<Settled>, Has<Started>, Has<Interrupted>, Has<Restored>),
        ),
        With<ToolRequest>,
    >,
    mut commands: Commands,
) {
    let Ok((mut outcome, published, footprint, state)) = calls.get_mut(answered.entity) else {
        return;
    };
    let (settled, started, interrupted, restored) = state;
    let result = outcome.tool_result();
    if settled || result.is_success() {
        return;
    }
    // A tool that only reads has no mark that it began.
    let reads = footprint.is_some_and(|footprint| footprint.0.reads_only());
    let began = started || interrupted || restored && reads;
    let cut = [
        ToolErrorKind::Cancelled,
        ToolErrorKind::Timeout,
        ToolErrorKind::Network,
        ToolErrorKind::Provider,
    ];
    let cut = outcome.0.is_err() || cut.iter().any(|kind| result.is_error_kind(*kind));
    let ended = match (began, cut) {
        (false, _) => Ended::Refused,
        (true, true) => Ended::Uncertain,
        (true, false) => return,
    };
    let facts = published.map(|published| published.0.clone());
    let mut facts = ToolContext::new().with_result_context(facts.unwrap_or_default());
    if facts.insert_result(ended).is_ok() {
        let facts = Published(facts.into_result_context());
        commands.entity(answered.entity).try_insert(facts);
    }
    if ended == Ended::Uncertain
        && let Some(answer) = outcome.review()
    {
        let text = format!("{} {UNCERTAIN}", result.output().render());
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

/// Names the command `id` of `peer` on the message it sent. It is saved with the
/// message, while it waits and in the conversation, so it says whose the message
/// is and whether it came in, also after a restart.
fn name(peer: &str, id: &str) -> RequestId {
    RequestId(format!("node {peer} {id}"))
}

/// What the readers of an agent were given.
#[derive(Component, Default)]
struct View {
    /// A reset or a new archive can replace another of the same size and revision.
    history: Option<(u64, Tick, Option<Tick>)>,
    live: Live,
    tail: usize,
    rows: Vec<Row>,
    turn: Option<u64>,
    through: u64,
    /// Each change: what `through` became, and the first row that changed.
    changes: VecDeque<(u64, usize)>,
}

impl View {
    fn refresh(
        &mut self,
        conversation: &Saved,
        replaced: &BTreeMap<MessageId, Vec<Entry>>,
        changed: (Tick, Option<Tick>),
        live: Live,
        turn: Option<u64>,
        last: &mut u64,
    ) {
        let history = Some((conversation.revision(), changed.0, changed.1));
        let same = self.history == history;
        if same && self.live == live && self.turn == turn {
            return;
        }
        // A notice can sit between old entries, and a result can change an earlier call.
        let (from, now) =
            if same && self.live.calls == live.calls && self.live.notices == live.notices {
                (self.tail, rows::tail(&live))
            } else {
                let (now, tail) = rows(conversation, replaced, &live, None);
                self.tail = tail;
                (0, now)
            };
        let change = first_change(self.rows.get(from..).unwrap_or_default(), &now);
        if change.is_some() || self.history.is_none() || self.turn != turn {
            let at = from + change.unwrap_or(now.len());
            if from == 0 {
                self.rows = now;
            } else {
                self.rows.truncate(from);
                self.rows.extend(now);
            }
            *last += 1;
            self.through = *last;
            self.changes.push_back((*last, at));
            if self.changes.len() > KEPT_CHANGES {
                self.changes.pop_front();
            }
            self.turn = turn;
        }
        self.live = live;
        self.history = history;
    }
}

/// What the summaries of an agent's conversation replaced.
#[derive(Component, Default)]
struct Replaced(BTreeMap<MessageId, Vec<Entry>>);

/// The commands of this frame, answered once it is saved.
#[derive(Resource, Default)]
struct Waiting(
    Vec<(Entity, oneshot::Sender<Reply>)>,
    /// The machines whose messages were dropped.
    Vec<oneshot::Sender<()>>,
);

/// This session, as other machines name it.
#[derive(Resource)]
pub struct Node {
    node: String,
    session: String,
    client: Client,
    asked: Mutex<Receiver<Asked>>,
    /// Another one each time the session starts ([`Cursor::run`]).
    run: String,
    /// The last place given to a reader.
    last: u64,
}

impl Node {
    /// What asks this session.
    pub fn client(&self) -> Client {
        self.client.clone()
    }
}

/// Answers requests without an identity or links of its own, for tests that bring
/// them. It needs the kernel's `AgentPlugin` and
/// `SessionLogPlugin`, and the harness's `ActivityPlugin`.
#[cfg(any(test, feature = "test-utils"))]
pub struct NodePlugin {
    node: String,
    session: String,
    known: Vec<String>,
}

#[cfg(any(test, feature = "test-utils"))]
impl NodePlugin {
    /// For the session `session` of the machine `node`, by the names the
    /// targets of requests give them. `known` are the other machines that are
    /// let in now. What any other has waiting from an earlier run is dropped
    /// before an agent can begin it. `node` itself is always known.
    pub fn new<T: Into<String>>(
        node: impl Into<String>,
        session: impl Into<String>,
        known: impl IntoIterator<Item = T>,
    ) -> Self {
        Self {
            node: node.into(),
            session: session.into(),
            known: known.into_iter().map(Into::into).collect(),
        }
    }
}

#[cfg(any(test, feature = "test-utils"))]
impl Plugin for NodePlugin {
    fn build(&self, app: &mut App) {
        systems(app);
    }

    /// Once the app has the wake of its loop.
    fn finish(&self, app: &mut App) {
        let (node, session) = (self.node.clone(), self.session.clone());
        join(app, node, session, self.known.clone());
    }
}

/// What a [`Node`] needs. Without one it does nothing.
fn systems(app: &mut App) {
    app.add_observer(mark_ended)
        .add_observer(mark_started)
        .add_observer(fork_replaced)
        .init_resource::<Waiting>()
        .init_resource::<files::Files>()
        .add_systems(First, files::Files::expire)
        .add_systems(PostStartup, (reopen_replaced, come_back))
        .add_systems(
            PreUpdate,
            (
                forget.run_if(resource_exists::<Senders>),
                answer.run_if(resource_exists::<Node>),
            )
                .chain(),
        )
        .add_systems(
            Persist,
            (keep_replaced, confirm.run_if(resource_exists::<Node>))
                .chain()
                .after(WriteLogs)
                .after(MarkSaved),
        );
}

/// Answers as `node` from now on. `known` are the other machines that are let in.
fn join(app: &mut App, node: String, session: String, mut known: Vec<String>) -> Client {
    known.push(node.clone());
    let wake = app.world_mut().get_resource_or_init::<Wake>().clone();
    let (client, asked) = queue(wake, known);
    let_in(app, client.senders());
    app.insert_resource(Node {
        node,
        session,
        client: client.clone(),
        asked: Mutex::new(asked),
        run: uuid::Uuid::new_v4().to_string(),
        last: 0,
    });
    client
}

/// Reads what the summaries in the log of an agent stand for, for the readers and
/// for the receipts of messages among it.
fn read_replaced(
    agent: Entity,
    store: Option<&SessionStore>,
    agents: &Query<&AgentId>,
    commands: &mut Commands,
) {
    if let (Some(store), Ok(id)) = (store, agents.get(agent))
        && let Ok(replaced) = summarized_in_log(&*store.0, &id.0)
    {
        commands.entity(agent).try_insert(Replaced(replaced));
    }
}

/// Once the frame that compacted or replaced a conversation is in its log.
fn keep_replaced(
    mut changed: MessageReader<ConversationChanged>,
    store: Option<Res<SessionStore>>,
    agents: Query<&AgentId>,
    mut commands: Commands,
) {
    for ConversationChanged { agent, change } in changed.read() {
        let compacts = summary_in(&change.change).is_some();
        if compacts || matches!(change.change, Change::Reset { .. }) {
            read_replaced(*agent, store.as_deref(), &agents, &mut commands);
        }
    }
}

/// The same of the agents of a session that was opened again.
fn reopen_replaced(
    all: Query<Entity, With<AgentId>>,
    store: Option<Res<SessionStore>>,
    agents: Query<&AgentId>,
    mut commands: Commands,
) {
    for agent in &all {
        read_replaced(agent, store.as_deref(), &agents, &mut commands);
    }
}

/// The same of a fork, whose log has what its source had.
fn fork_replaced(
    forked: On<AgentForked>,
    store: Option<Res<SessionStore>>,
    agents: Query<&AgentId>,
    mut commands: Commands,
) {
    read_replaced(forked.fork, store.as_deref(), &agents, &mut commands);
}

const CONTINUED: &str = "rig-node.continued";

/// A completed or detached call can be gone by the time the person goes on.
#[derive(Component)]
struct UsedTool;

fn mark_started(
    started: On<Add<Started>>,
    calls: Query<&CallOf, With<ToolRequest>>,
    mut commands: Commands,
) {
    if let Ok(of) = calls.get(started.entity) {
        commands.entity(of.0).try_insert(UsedTool);
    }
}

/// Only the peer that gave this turn its last request may interrupt it.
fn continues_turn(log: &Saved, turn: &Turn, peer: &str, earlier: &str) -> bool {
    let Some(start) = log.index_of(turn.start) else {
        return false;
    };
    let mut last = None;
    for entry in log.entries().skip(start).filter(|e| e.is_request()) {
        let Some((source, id)) = sent(entry.author) else {
            return false;
        };
        if source != peer || !entry.is_users_own() {
            return false;
        }
        last = Some(id);
    }
    last == Some(earlier)
}

fn interrupt(
    commands: &mut Commands,
    agent: Entity,
    log: &Saved,
    turn: &Turn,
    calls: Option<&Calls>,
) {
    // A normal stop saves the interrupted draft. Here it never became an answer.
    for call in calls.into_iter().flat_map(Calls::iter) {
        commands.entity(call).try_remove::<Partial>();
    }
    commands.trigger(StopTurn::plugin_alone(
        agent,
        CONTINUED,
        "the person continued speaking",
    ));
    // A tool waiting at the gate has an assistant entry already. The stop pairs it
    // with a not-run result. Withdraw just that pair, never another request.
    if turn.reply.is_some()
        && let Some(last) = log.entries().next_back()
        && let rig_harness::rig_core::message::Message::Assistant(reply) = last.message
        && reply.tool_calls().next().is_some()
    {
        let proposal = last.id;
        commands.queue(move |world: &mut World| {
            let Some(mut log) = world.get_mut::<Conversation>(agent) else {
                return;
            };
            if let Some(at) = log.index_of(proposal)
                && log.entries().len() == at + 2
                && log.entries().next_back().is_some_and(|entry| {
                    !entry.is_request() && entry.message.results().next().is_some()
                })
            {
                log.splice(at.., [], Author::plugin(CONTINUED));
            }
        });
    }
}

#[derive(SystemParam)]
struct Agents<'w, 's> {
    files: ResMut<'w, files::Files>,
    agents: Query<
        'w,
        's,
        (
            Entity,
            &'static AgentId,
            &'static mut Conversation,
            Option<&'static ActiveTurn>,
            Option<&'static mut View>,
            Option<Ref<'static, Replaced>>,
            (Option<&'static AgentTitle>, Option<&'static Name>),
            &'static Activity,
        ),
        With<Agent>,
    >,
    notices: Option<Res<'w, notices::Notices>>,
    turns: Query<'w, 's, (&'static Turn, Option<&'static Calls>)>,
    tools: Query<
        'w,
        's,
        (
            &'static ForAgent,
            &'static InReply,
            Has<Started>,
            Option<&'static Outcome>,
            Option<&'static Published>,
        ),
        With<ToolRequest>,
    >,
    used: Query<'w, 's, (), With<UsedTool>>,
    partials: Query<'w, 's, &'static Partial, With<TurnCall>>,
    /// The messages no agent has in its conversation yet.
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
    /// Brings the view of `agent` up to date, and gives it to `read`.
    fn view<T>(
        &mut self,
        agent: Entity,
        last: &mut u64,
        read: impl FnOnce(&View) -> T,
    ) -> Option<T> {
        let (_, id, conversation, active, view, replaced, ..) = self.agents.get_mut(agent).ok()?;
        let active = active.and_then(|active| self.turns.get(active.turn()).ok());
        let calls = active.and_then(|(_, calls)| calls);
        let partials = calls.into_iter().flat_map(Calls::iter);
        let partials = partials.filter_map(|call| self.partials.get(call).ok());
        let mut live = Live::default();
        if let Some(notices) = &self.notices {
            live.notices = notices.lines(id);
        }
        for partial in partials {
            live.partial.push_str(&partial.text);
            live.reasoning.push_str(&partial.reasoning);
            for pending in &partial.calls {
                let function = &pending.call.function;
                let arguments = pending
                    .streaming
                    .as_ref()
                    .map_or_else(|| function.raw_arguments(), |(_, json)| json.clone());
                live.opening
                    .push((function.name.as_str().to_owned(), arguments));
            }
        }
        for (_, at, started, outcome, published) in
            self.tools.iter().filter(|(of, ..)| of.0 == agent)
        {
            let outcome = outcome.map(|outcome| {
                let result = outcome.tool_result();
                let facts = published.map(|published| &published.0);
                let status = status(!result.is_success(), facts);
                (status, result.output().render())
            });
            live.calls.push((at.at(), started, outcome));
        }
        for (_, message, _, effect, decision) in
            (self.messages.iter()).filter(|(_, _, of, ..)| of.0 == agent)
        {
            if !decision.is_decided() {
                let mut text = message.joined_text();
                for part in &message.parts {
                    if let MessagePart::Attachment(file) = part {
                        if !text.is_empty() {
                            text.push('\n');
                        }
                        text.push_str(&format!("[{}]", file.label));
                    }
                }
                let (id, author) = (effect.id().as_u64(), message.author.clone());
                let kind = match active.is_none() && goes_along(message) {
                    true => RowKind::Kept,
                    false => RowKind::Waiting,
                };
                live.waiting.push((id, author, text, kind));
            }
        }
        live.waiting.sort_by_key(|(id, ..)| *id);
        let mut fresh = View::default();
        let (mut kept, known) = match view {
            Some(view) => (Some(view), true),
            None => (None, false),
        };
        let view = kept.as_deref_mut().unwrap_or(&mut fresh);
        let changed = (
            conversation.last_changed(),
            replaced.as_ref().map(|it| it.last_changed()),
        );
        let none = BTreeMap::new();
        let replaced = replaced.as_ref().map_or(&none, |replaced| &replaced.0);
        let turn = active.map(|(turn, _)| turn.index);
        view.refresh(&conversation, replaced, changed, live, turn, last);
        let answer = read(view);
        if !known {
            self.commands.entity(agent).try_insert(fresh);
        }
        Some(answer)
    }

    /// A part of the row `id` of `agent`, from the byte `from` on, if it is
    /// still as it was for a reader that stood at `at`.
    fn whole(
        &mut self,
        agent: Entity,
        node: (&mut u64, &str),
        at: &Cursor,
        id: &str,
        from: usize,
    ) -> Result<Reply, Reject> {
        let (last, run) = node;
        let live = self.view(agent, last, |view| {
            let place = view.rows.iter().position(|row| row.id == id);
            let place = place.ok_or(Reject::Missing)?;
            let same = changed_since(view, at.at).is_some_and(|first| first > place);
            (same && at.run == run)
                .then(|| view.live.clone())
                .ok_or(Reject::Stale)
        });
        let live = live.ok_or(Reject::Missing)??;
        let found = self.agents.get(agent).map_err(|_| Reject::Missing)?;
        let (_, _, conversation, _, _, replaced, ..) = found;
        let none = BTreeMap::new();
        let replaced = replaced.as_ref().map_or(&none, |replaced| &replaced.0);
        let (rows, _) = rows(conversation, replaced, &live, Some(id));
        let row = rows
            .iter()
            .find(|row| row.id == id)
            .ok_or(Reject::Missing)?;
        let row = serde_json::to_string(row).map_err(|_| Reject::Invalid)?;
        let rest = row.get(from..).ok_or(Reject::Invalid)?;
        let (text, more) = rest.split_at(rest.floor_char_boundary(PART));
        Ok(Reply::Part {
            text: text.to_owned(),
            more: !more.is_empty(),
        })
    }
}

/// The first row that changed since the place `at` of this run, or `None` if it
/// is not known any more. What came after `at` is all there only if something
/// before it is.
fn changed_since(view: &View, at: u64) -> Option<usize> {
    let known = view.changes.front().is_some_and(|(first, _)| *first <= at);
    let later = view.changes.iter().filter(|(change, _)| *change > at);
    let first = later.map(|(_, row)| *row).min().unwrap_or(view.rows.len());
    (known && at <= view.through).then_some(first.min(view.rows.len()))
}

/// What a reader that stands at `after` needs.
fn since(view: &View, run: &str, after: Option<Cursor>) -> Reply {
    let (turn, at) = (view.turn, view.through);
    let through = Cursor {
        run: run.to_owned(),
        at,
    };
    let after = after.filter(|after| after.run == run);
    let at = after.and_then(|after| changed_since(view, after.at));
    let tail = |at: usize| view.rows.get(at..).unwrap_or_default();
    match at.filter(|at| newest(tail(*at)) == 0) {
        Some(at) => Reply::Delta {
            through,
            turn,
            at,
            rows: tail(at).to_vec(),
        },
        None => {
            let first = newest(&view.rows);
            Reply::Snapshot {
                through,
                turn,
                first,
                rows: tail(first).to_vec(),
            }
        }
    }
}

/// The rows above `before`, for a reader for whom they have not changed.
fn older(view: &View, run: &str, at: &Cursor, before: usize) -> Reply {
    let same = changed_since(view, at.at).is_some_and(|first| first >= before);
    match view.rows.get(..before).filter(|_| same && at.run == run) {
        Some(above) => {
            let first = newest(above);
            let rows = above.get(first..).unwrap_or_default().to_vec();
            Reply::Older { first, rows }
        }
        None => Reply::Rejected(Reject::Stale),
    }
}

/// What was asked when the command `id` of `peer` was taken, if it was.
fn taken(conversation: &Saved, peer: &str, id: &str) -> Option<String> {
    conversation.asides().rev().find_map(|(_, aside)| {
        let taken: Taken = aside.read(TAKEN)?;
        (taken.peer == peer && taken.id == id).then_some(taken.asked)
    })
}

/// Whether what is taken now is saved: the session has a store, was read from
/// it, and its log goes on.
#[derive(SystemParam)]
struct Log<'w> {
    store: Option<Res<'w, SessionStore>>,
    restored: Option<Res<'w, SessionRestored>>,
    log: Option<Res<'w, SessionLog>>,
    paths: Option<Res<'w, SessionPaths>>,
}

impl Log<'_> {
    fn saves(&self) -> bool {
        let log = self.log.as_ref().is_some_and(|log| log.failure().is_none());
        self.store.is_some() && self.restored.is_some() && log
    }

    /// Has the disk keep all that was saved so far, and says whether it does, and
    /// whether the session is found again.
    fn keeps(&self) -> bool {
        let found = self.paths.as_ref().is_none_or(|paths| paths.is_saved());
        found && self.saves() && self.log.as_ref().is_some_and(|log| log.sync().is_ok())
    }
}

/// Has the session go on without the links, by what is saved in the folder `dir` of
/// the node. While that cannot be read, what other machines sent waits.
fn go_on_apart(app: &mut App, dir: PathBuf) {
    let_in(app, Senders::Saved(dir));
}

/// Has each turn ask `senders` before it takes what a machine sent.
fn let_in(app: &mut App, senders: Senders) {
    let asked = senders.clone();
    let may = move |author: &Author| {
        let peer = sender(Some(author))?;
        Some(asked.may(peer) == Some(true))
    };
    app.insert_resource(InboxGate(Arc::new(may)))
        .insert_resource(senders);
}

/// A command was taken before the first answer, so there is something to come
/// back to.
fn come_back(agents: Query<&Conversation>, mut commands: Commands) {
    let taken = |it: &Conversation| it.asides().any(|(_, aside)| aside.kind == TAKEN);
    if agents.iter().any(taken) {
        commands.insert_resource(ResumeWithoutMessages);
    }
}

/// The machine that sent a message and the id it gave it, if one did ([`name`]).
fn sent(author: Option<&Author>) -> Option<(&str, &str)> {
    let request = author?.request.as_ref()?;
    request.0.strip_prefix("node ")?.split_once(' ')
}

/// Whether `message` starts no turn and waits for one, as the kernel has it with what
/// a restart or a failed turn left.
fn goes_along(message: &Incoming) -> bool {
    message.mode == DeliveryMode::Inform
}

/// The machine that sent a message, if one did.
fn sender(author: Option<&Author>) -> Option<&str> {
    sent(author).map(|(peer, _)| peer)
}

/// Drops what machines have waiting that were taken out. No turn would take it, so
/// this only clears up. Who takes one out hears of it once that is saved.
fn forget(
    senders: Res<Senders>,
    node: Option<Res<Node>>,
    messages: Query<(Entity, &Incoming), (Without<Outcome>, Without<Settled>)>,
    mut waiting: ResMut<Waiting>,
    mut commands: Commands,
) {
    // Taken first: what comes after this look is for the next frame.
    let removed = node.map_or_else(Vec::new, |node| node.client.removed());
    for (message, sent) in &messages {
        let peer = sender(Some(&sent.author));
        if peer.is_some_and(|peer| senders.may(peer) == Some(false)) {
            // The copy that is kept for a restart goes with it.
            commands.entity(message).try_despawn();
        }
    }
    waiting.1.extend(removed);
}

/// That no agent begins before the sources of tools are in or failed.
#[derive(Resource)]
struct Patient;

/// The sources of tools that are still coming, such as MCP servers.
#[derive(SystemParam)]
struct Coming<'w, 's> {
    patient: Option<Res<'w, Patient>>,
    sources: Query<'w, 's, &'static Name, With<Starting>>,
}

impl Coming<'_, '_> {
    /// Their names, if agents wait for them.
    fn names(&self) -> Option<String> {
        self.patient.as_ref()?;
        let names = self.sources.iter().map(Name::as_str);
        let names = names.map(|name| name.strip_prefix("mcp:").unwrap_or(name));
        let names = names.collect::<Vec<_>>().join(", ");
        (!names.is_empty()).then_some(names)
    }
}

/// Has the agents begin only once every tool is there or failed: who writes from
/// another machine does not see that one is still coming. The terminal and the
/// readers say what they wait for. Each source limits how long.
fn wait_for_tools(app: &mut App) {
    app.run_after_start()
        .insert_resource(Patient)
        .add_message::<Notice>()
        .add_systems(Update, say_coming);
}

/// Says once in the terminal what the agents wait for.
fn say_coming(coming: Coming, mut notices: MessageWriter<Notice>, mut said: Local<bool>) {
    if let Some(names) = coming.names().filter(|_| !*said) {
        *said = true;
        let text = format!("The agents begin once {names} is ready or failed.");
        notices.write(Notice::info(None, text));
    }
}

/// Answers what was asked since the last frame, at most as much as can wait.
fn answer(
    mut node: ResMut<Node>,
    senders: Res<Senders>,
    mut agents: Agents,
    mut waiting: ResMut<Waiting>,
    log: Log,
    coming: Coming,
    mut lines: Lines,
) {
    let node = &mut *node;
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
        senders.let_in(&peer);
        if target.node == node.node && matches!(op, Op::List | Op::ListAbout) {
            let sources = coming.names();
            let rows = agents.agents.iter();
            let rows = rows.map(|(agent, id, conversation, _, _, _, names, activity)| {
                let mut waits = agents.messages.iter();
                let waits = waits.any(|(_, message, of, ..)| of.0 == agent && goes_along(message));
                listed(
                    id,
                    names,
                    (activity, lines.behind(agent, activity)),
                    (conversation, waits),
                    sources.as_deref(),
                    (op == Op::ListAbout)
                        .then(|| lines.of(agent, activity))
                        .flatten(),
                )
            });
            let mut rows: Vec<_> = rows.collect();
            rows.drain(..newest(&rows));
            let _ = reply.send(Reply::Agents {
                session: node.session.clone(),
                agents: rows,
            });
            continue;
        }
        let found = agents
            .agents
            .iter()
            .find(|(_, id, ..)| id.0 == target.agent);
        let found = found.filter(|_| target.node == node.node && target.session == node.session);
        let Some(agent) = found.map(|(agent, ..)| agent) else {
            let _ = reply.send(Reply::Rejected(Reject::Missing));
            continue;
        };
        let run = &node.run;
        let read = match op {
            Op::Read { after } => agents.view(agent, &mut node.last, |it| since(it, run, after)),
            Op::Older { at, before } => {
                agents.view(agent, &mut node.last, |it| older(it, run, &at, before))
            }
            Op::Whole { at, row, from } => {
                let part = agents.whole(agent, (&mut node.last, run), &at, &row, from);
                Some(part.unwrap_or_else(Reply::Rejected))
            }
            _ if !log.saves() => Some(Reply::Rejected(Reject::Unsaved)),
            op => {
                match agents.command(agent, peer, op) {
                    Ok(()) => waiting.0.push((agent, reply)),
                    Err(why) => {
                        let _ = reply.send(Reply::Rejected(why));
                    }
                }
                continue;
            }
        };
        let _ = reply.send(read.unwrap_or(Reply::Rejected(Reject::Missing)));
    }
}

impl Agents<'_, '_> {
    /// Does `op` for `peer`, or finds that it did. Answered once it is saved.
    fn command(&mut self, agent: Entity, peer: String, op: Op) -> Result<(), Reject> {
        let bytes = serde_json::to_vec(&op).map_err(|_| Reject::Invalid)?;
        let asked = content_hash(&bytes).0;
        let (Op::Submit { id, .. } | Op::Cancel { id, .. }) = &op else {
            return Err(Reject::Invalid);
        };
        if id.trim().is_empty() {
            return Err(Reject::Invalid);
        }
        let (_, _, mut conversation, active, _, replaced, ..) =
            self.agents.get_mut(agent).map_err(|_| Reject::Missing)?;
        if let Some(before) = taken(&conversation, &peer, id) {
            if before != asked {
                return Err(Reject::Conflict);
            }
            // A crash can have kept the receipt and lost the message.
            let name = name(&peer, id);
            let sent = |author: Option<&Author>| {
                author.is_some_and(|author| author.request.as_ref() == Some(&name))
            };
            let mut replaced = replaced.iter().flat_map(|it| it.0.values().flatten());
            let here = matches!(op, Op::Cancel { .. })
                || conversation.entries().any(|entry| sent(entry.author))
                || unanswered(&conversation).any(|(_, author, _)| sent(Some(author)))
                || replaced.any(|entry| sent(entry.author.as_ref()))
                || (self.messages.iter())
                    .any(|(_, message, of, ..)| of.0 == agent && sent(Some(&message.author)));
            return here.then_some(()).ok_or(Reject::Uncertain);
        }
        let taken = Taken {
            peer: peer.clone(),
            id: id.clone(),
            asked,
        };
        let value = serde_json::to_value(taken).map_err(|_| Reject::Invalid)?;
        self.commands.insert_resource(ResumeWithoutMessages);
        let keep = |conversation: &mut Saved| {
            let last = conversation.entries().next_back().map(|entry| entry.id);
            let receipt = Aside::new(TAKEN, Author::plugin("rig-node"), value);
            conversation.add_aside(receipt.after(last));
        };
        match op {
            Op::Submit {
                attached,
                continues,
                id,
                mut text,
                from,
                queue,
            } => {
                if text.trim().is_empty() && attached.is_empty()
                    || !attached.is_empty() && continues.is_some()
                {
                    return Err(Reject::Invalid);
                }
                if let Some(earlier) = continues {
                    if queue || from != Origin::Person || earlier.trim().is_empty() || earlier == id
                    {
                        return Err(Reject::Invalid);
                    }
                    let current = active
                        .map(ActiveTurn::turn)
                        .filter(|t| !self.used.contains(*t));
                    if let Some((turn, calls)) = current.and_then(|t| self.turns.get(t).ok())
                        && continues_turn(&conversation, turn, &peer, &earlier)
                    {
                        interrupt(&mut self.commands, agent, &conversation, turn, calls);
                    } else {
                        text = format!("[This continues my earlier message.]\n{text}");
                    }
                }
                let parts = self.files.take(&peer, agent, &attached)?;
                keep(&mut conversation);
                let author = Author {
                    request: Some(name(&peer, &id)),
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
                let mut message = Incoming::new(text, mode).with_author(author).literal();
                message.parts.extend(parts);
                self.commands
                    .spawn((message, ForAgent(agent), TypedElsewhere, Promised));
            }
            Op::Cancel { turn, .. } => {
                let runs = active.and_then(|active| self.turns.get(active.turn()).ok());
                if runs.is_none_or(|(runs, _)| runs.index != turn) {
                    return Err(Reject::Stale);
                }
                keep(&mut conversation);
                self.commands.trigger(StopTurn::new(agent));
            }
            _ => return Err(Reject::Invalid),
        }
        Ok(())
    }
}

/// Answers the commands and removals of the frame, once the disk keeps all of it:
/// what was sent and its receipt can be in two writes.
fn confirm(mut waiting: ResMut<Waiting>, mut node: ResMut<Node>, log: Log, mut agents: Agents) {
    if waiting.0.is_empty() && waiting.1.is_empty() {
        return;
    }
    let kept = log.keeps();
    for done in waiting.1.drain(..).filter(|_| kept) {
        let _ = done.send(());
    }
    for (agent, reply) in waiting.0.drain(..) {
        let through = agents.view(agent, &mut node.last, |view| view.through);
        let answer = match through.filter(|_| kept) {
            Some(at) => Reply::Accepted {
                through: Cursor {
                    run: node.run.clone(),
                    at,
                },
            },
            None => Reply::Rejected(Reject::Uncertain),
        };
        let _ = reply.send(answer);
    }
}

#[cfg(test)]
mod tests;
