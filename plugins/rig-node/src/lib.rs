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

mod companion;
mod host;
mod list;
mod queue;
mod rows;
mod tab;

use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::mpsc::Receiver;

use bevy_ecs::system::SystemParam;
use rig_harness::ask::TypedElsewhere;
use rig_harness::host::session::{MarkSaved, ResumeWithoutMessages};
use rig_harness::prelude::*;
use rig_harness::rig_core::completion::Message;
use rig_harness::rig_core::conversation::{
    Aside, Change, Conversation as Saved, Entry, MessageId, RequestId,
};
use rig_harness::rig_core::tool::{ToolContext, ToolErrorKind, ToolOutput, content_hash};
use rig_harness::rig_ecs::fork::AgentForked;
use rig_harness::rig_ecs::session_log::{SessionLog, SessionStore};
use rig_harness::rig_ecs::{Persist, WriteLogs};
use rig_memory::{summarized_in_log, summary_in};
use rig_nodes::{Cursor, Op, Origin, PairedNode, Reject, Reply, Request, Row};
use serde::{Deserialize, Serialize};
use tokio::sync::oneshot;

pub use host::RigNodePlugin;
use list::listed;
pub use queue::{Admit, Client};
use queue::{Asked, PLACES, queue};
use rows::{Ended, Live, UNCERTAIN, first_change, newest, rows};

/// The kind of the aside that keeps a command that was taken.
const TAKEN: &str = "rig.taken";
/// The same of a message that waits until it is known who is paired.
const HELD: &str = "rig.node.held";
/// How many bytes of a row go in one part. Escaped once more, as JSON in JSON,
/// they are at most twice as many.
const PART: usize = 192 * 1024;
/// How many changes back a reader can be and still get only those.
const KEPT_CHANGES: usize = 256;

/// Saves of a call without a result of its own whether it ran, as [`Ended`]. The
/// result of one that was cut off while it ran, by a stop, a restart, a timeout
/// or a lost network, says that its effect is uncertain. Rig and the tools only
/// say that it may have partly run.
fn mark_ended(
    answered: On<Add<Outcome>>,
    mut calls: Query<
        (
            &mut Outcome,
            Option<&Published>,
            Has<Started>,
            Has<Interrupted>,
        ),
        With<ToolRequest>,
    >,
    mut commands: Commands,
) {
    let Ok((mut outcome, published, started, interrupted)) = calls.get_mut(answered.entity) else {
        return;
    };
    let result = outcome.tool_result();
    let cut = [
        ToolErrorKind::Cancelled,
        ToolErrorKind::Timeout,
        ToolErrorKind::Network,
    ];
    let ended = match started || interrupted {
        _ if result.is_success() => return,
        false => Ended::Refused,
        true if cut.iter().any(|kind| result.is_error_kind(*kind)) => Ended::Uncertain,
        true => return,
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
    /// What the rows were made of: the conversation, the rest, and how many
    /// summaries.
    made_of: Option<(u64, Live, usize)>,
    rows: Vec<Row>,
    turn: Option<u64>,
    through: u64,
    /// Each change: what `through` became, and the first row that changed.
    changes: VecDeque<(u64, usize)>,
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
        .add_observer(fork_replaced)
        .init_resource::<Waiting>()
        .add_systems(
            PostStartup,
            (
                reopen_replaced,
                come_back,
                forget_unknown.run_if(resource_exists::<Known>),
            ),
        )
        .add_systems(
            PreUpdate,
            (forget, answer).chain().run_if(resource_exists::<Node>),
        )
        .add_systems(
            Update,
            look_again
                .before(AgentLoop)
                .run_if(resource_exists::<Apart>),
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
    let (client, asked) = queue(wake);
    app.insert_resource(Known(Some(known)))
        .insert_resource(Node {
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
            (Option<&'static AgentTitle>, Option<&'static Name>),
            &'static Activity,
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
            Option<&'static Published>,
        ),
        With<ToolRequest>,
    >,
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
        let (_, _, conversation, active, view, replaced, ..) = self.agents.get_mut(agent).ok()?;
        let active = active.and_then(|active| self.turns.get(active.turn()).ok());
        let calls = active.and_then(|(_, calls)| calls);
        let partials = calls.into_iter().flat_map(Calls::iter);
        let partials = partials.filter_map(|call| self.partials.get(call).ok());
        let mut live = Live {
            idle: active.is_none(),
            partial: partials.map(|partial| partial.text.as_str()).collect(),
            ..Live::default()
        };
        for (_, at, started, outcome, published) in
            self.tools.iter().filter(|(of, ..)| of.0 == agent)
        {
            let outcome = outcome.map(|outcome| {
                let result = outcome.tool_result();
                let ended = published.and_then(|published| Ended::of(&published.0));
                (!result.is_success(), ended, result.output().render())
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
        let turn = active.map(|(turn, _)| turn.index);
        if view.made_of != made_of || view.turn != turn {
            let live = made_of.as_ref().map(|(_, live, _)| live);
            let now = rows(
                &conversation,
                replaced,
                live.unwrap_or(&Live::default()),
                None,
            );
            let change = first_change(&view.rows, &now);
            let change = change.or((!known || view.turn != turn).then_some(now.len()));
            if let Some(at) = change {
                *last += 1;
                view.through = *last;
                view.changes.push_back((*last, at));
                if view.changes.len() > KEPT_CHANGES {
                    view.changes.pop_front();
                }
                (view.rows, view.turn) = (now, turn);
            }
            view.made_of = made_of;
        }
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
            let live = view.made_of.as_ref().map(|(_, live, _)| live.clone());
            live.filter(|_| same && at.run == run).ok_or(Reject::Stale)
        });
        let live = live.ok_or(Reject::Missing)??;
        let found = self.agents.get(agent).map_err(|_| Reject::Missing)?;
        let (_, _, conversation, _, _, replaced, ..) = found;
        let none = BTreeMap::new();
        let replaced = replaced.map_or(&none, |replaced| &replaced.0);
        let rows = rows(conversation, replaced, &live, Some(id));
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

/// The machines that were let in as the session started. None if that cannot be
/// read.
#[derive(Resource)]
struct Known(Option<Vec<String>>);

/// The folder of the node, in a session without the links: another Rig can take a
/// machine out at any time, and only what is saved there says so.
#[derive(Resource)]
struct Apart(PathBuf);

/// Has the session go on without the links.
fn without_links(app: &mut App, dir: PathBuf) {
    app.insert_resource(Known(PairedNode::known(&dir).ok()))
        .insert_resource(Apart(dir));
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

/// The machine that sent a message, if one did.
fn sender(author: Option<&Author>) -> Option<&str> {
    sent(author).map(|(peer, _)| peer)
}

/// What no model was asked yet.
#[derive(SystemParam)]
struct Unasked<'w, 's> {
    messages: Query<
        'w,
        's,
        (Entity, &'static Incoming, &'static ForAgent),
        (Without<Outcome>, Without<Settled>),
    >,
    agents: Query<'w, 's, (Entity, &'static mut Conversation, Has<ActiveTurn>), With<Agent>>,
    commands: Commands<'w, 's>,
}

impl Unasked<'_, '_> {
    /// Takes away what the machines that are `gone` sent, and returns how much.
    /// With `hold` each message stays in its agent's log until
    /// [`release`](Self::release).
    fn forget(&mut self, gone: impl Fn(&str) -> bool, hold: bool) -> usize {
        let gone = |author: Option<&Author>| sender(author).is_some_and(&gone);
        let keep = |conversation: &mut Saved, message: &Incoming| {
            let value = serde_json::to_value(message).unwrap_or_default();
            let last = conversation.entries().next_back().map(|entry| entry.id);
            let held = Aside::new(HELD, Author::plugin("rig-node"), value);
            conversation.add_aside(held.after(last));
        };
        let mut count = 0;
        for (message, sent, of) in &self.messages {
            if gone(Some(&sent.author)) {
                if hold && let Ok((_, mut conversation, _)) = self.agents.get_mut(of.0) {
                    keep(&mut conversation, sent);
                }
                // The copy that is kept for a restart goes with it.
                self.commands.entity(message).try_despawn();
                count += 1;
            }
        }
        // After a restart an idle agent has what waited at the end of its
        // conversation, for its next turn.
        for (_, mut conversation, busy) in &mut self.agents {
            if busy {
                continue;
            }
            let from = conversation.start_of(conversation.turn_start());
            let halt = conversation.halted();
            let mut taken = Vec::new();
            for at in (from..conversation.messages().len()).rev() {
                let author = conversation.author(at).cloned();
                if let Some(author) = author.filter(|author| gone(Some(author))) {
                    let message = conversation.messages().get(at);
                    let text = message.map(|message| said(message)).unwrap_or_default();
                    let message = Incoming::new(text, DeliveryMode::Steer).with_author(author);
                    taken.push(message.literal());
                    conversation.splice(at..at + 1, Vec::new(), Author::plugin("rig-node"));
                    if let Some(halt) = halt {
                        conversation.halt(halt);
                    }
                }
            }
            count += taken.len();
            for message in taken.iter().rev().filter(|_| hold) {
                keep(&mut conversation, message);
            }
        }
        count
    }

    /// Whether anything of another machine waits.
    fn waits(&self) -> bool {
        let mut messages = self.messages.iter();
        messages.any(|(_, sent, _)| sender(Some(&sent.author)).is_some())
            || self.agents.iter().any(|(_, conversation, busy)| {
                let from = conversation.start_of(conversation.turn_start());
                let mut all = from..conversation.messages().len();
                !busy && all.any(|at| sender(conversation.author(at)).is_some())
            })
    }

    /// Leaves only what the machines sent that are `known`. If nobody can say who
    /// is, it holds back all of it, and says so.
    fn only(&mut self, known: &Known, notices: &mut MessageWriter<Notice>) {
        let Some(known) = &known.0 else {
            let held = self.forget(|_| true, true);
            if held > 0 {
                let text = format!(
                    "Messages from your other machines are held back: {held}. Who is paired \
                     cannot be read now. They come back when this session starts and it can."
                );
                notices.write(Notice::warn(None, text));
            }
            return;
        };
        self.forget(|peer| !known.iter().any(|known| known == peer), false);
    }

    /// Brings back what was held for the machines that are `known`, as a restart
    /// does, and drops the rest of it.
    fn release(&mut self, known: impl Fn(&str) -> bool) {
        for (agent, mut conversation, _) in &mut self.agents {
            let held = conversation.asides();
            let held = held.filter_map(|(id, aside)| Some((id, aside.read::<Incoming>(HELD)?)));
            for (id, message) in held.collect::<Vec<_>>() {
                conversation.remove_aside(id);
                if sender(Some(&message.author)).is_some_and(&known) {
                    self.commands.spawn((message, ForAgent(agent), Restored));
                }
            }
        }
    }
}

/// The text of what a machine sent.
fn said(message: &Message) -> String {
    let Message::User { content } = message else {
        return String::new();
    };
    let texts = content.iter().filter_map(|part| match part {
        UserContent::Text(text) => Some(text.text.as_str()),
        _ => None,
    });
    texts.collect::<Vec<_>>().join("\n")
}

/// Drops what is left from an earlier run of a machine that is not known any
/// more, or holds all of it back if nobody can say. It runs before the first pass
/// of the agents.
fn forget_unknown(
    known: Res<Known>,
    mut unasked: Unasked,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    if let Some(known) = &known.0 {
        unasked.release(|peer| known.iter().any(|known| known == peer));
    }
    unasked.only(&known, &mut notices);
    commands.remove_resource::<Known>();
}

/// The same while the session runs without the links, as long as something of
/// another machine waits: right before the agents begin, so that nothing of one
/// that was taken out meanwhile goes to a model.
fn look_again(place: Res<Apart>, mut unasked: Unasked, mut notices: MessageWriter<Notice>) {
    if unasked.waits() {
        let known = Known(PairedNode::known(&place.0).ok());
        unasked.only(&known, &mut notices);
    }
}

/// Drops what removed machines have waiting.
fn forget(node: Res<Node>, mut unasked: Unasked, mut waiting: ResMut<Waiting>) {
    let removed = node.client.removed();
    if !removed.is_empty() {
        unasked.forget(
            |peer| removed.iter().any(|(removed, _)| removed == peer),
            false,
        );
        waiting.1.extend(removed.into_iter().map(|(_, done)| done));
    }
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
    mut agents: Agents,
    mut waiting: ResMut<Waiting>,
    log: Log,
    coming: Coming,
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
        if target.node == node.node && op == Op::List {
            let sources = coming.names();
            let rows = agents.agents.iter();
            let rows = rows.map(|(_, id, conversation, _, _, _, names, activity)| {
                listed(id, names, activity, conversation, sources.as_deref())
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
                id,
                text,
                from,
                queue,
            } => {
                if text.trim().is_empty() {
                    return Err(Reject::Invalid);
                }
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
                let message = Incoming::new(text, mode).with_author(author).literal();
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
