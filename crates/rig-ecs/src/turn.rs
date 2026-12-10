//! The turn loop. A user message spawns a turn entity, [`TurnOf`] its
//! agent; its model and tool calls are effect entities [`CallOf`] the turn.
//!
//! The turn's own model call is a [`TurnCall`]: the kernel builds its
//! [`ModelRequest`] from the agent when it is admitted, plugins edit it in
//! Prepare, and Start fits it to its model and sends it. The reply's tool
//! calls are [`ToolRequest`] effects that run side by side unless their
//! [`Footprint`]s conflict ([`Waiting`]); once all settled, their results go
//! back in call order and the next `TurnCall` is spawned.
//!
//! A failed call gets the [`RetryPolicy`]'s [`RetryVerdict`] in Arrive,
//! which Review may edit or act on; Commit then backs off ([`Backoff`]) and
//! retries, or ends the turn, and a call refused before it was sent ends
//! it: the user's unanswered message goes back to the views. Every end is
//! a [`TurnOutcome`] proposed on the turn; [`StopTurn`] ends it at once.

use std::collections::{HashMap, HashSet};
use std::mem;
use std::sync::Arc;
use std::time::{Duration, UNIX_EPOCH};

use async_channel::{Receiver, Sender};
use bevy_ecs::lifecycle::HookContext;
use bevy_ecs::prelude::*;
use bevy_ecs::query::QueryData;
use bevy_ecs::system::SystemParam;
use bevy_ecs::world::DeferredWorld;
use bevy_log::{info, warn};
use bevy_reflect::prelude::*;
use bevy_tasks::{IoTaskPool, TaskPool};
use bevy_time::DelayedCommandsExt;
use futures::StreamExt;
use rig_core::completion::message::{turn_delivered_no_answer, turn_failure};
use rig_core::completion::{
    self, CompletionRequest, CompletionResponse, GenerationOptions, Message, Section,
    UnsupportedOption, Usage,
};
use rig_core::conversation::pairing::close_pending_with;
use rig_core::conversation::{
    Author, AuthorKind, CallRef, Entry, Halt, MessageId, ResultFacts, StopCause, TurnEnd,
    is_attachment_text,
};
use rig_core::effect::{self, Decider, EffectId, EffectKind, Family};
use rig_core::error::{ErrorKind, ErrorReport};
use rig_core::message::{
    AssistantContent, AssistantMessage, CallId, StopReason, ToolCall, UserContent,
};
use rig_core::now_ms;
use rig_core::serve::{Reply, stream_truncated};
use rig_core::streaming::{Item, Part, Relayed, StreamEvent};
use rig_core::tool::{
    CancelReason, ToolErrorKind, ToolExecutionError, ToolResult, Touches, feedback,
};
use rig_memory::Anchor;
use web_time::Instant;

use super::agent::{
    ActiveTurn, Agent, AgentId, CacheKey, CallOf, Calls, ContextStale, Conversation, EffectParent,
    LastUsage, Notice, Partial, Spawned, Stop, StopReached, StopScope, StopTurn, SystemPrompt,
    ToolAccess, Turn, TurnFailure, TurnOf, TurnOutcome,
};
use super::inbox::{
    DeliveryMode, Inboxes, Incoming, Unanswered, carry_on, deliver, keep_on_the_way,
};
use super::model::{Connection, ReasoningSetting};
use super::prompt::{PromptSection, SectionOf};
use super::requests::Requests;
use super::restore::{CarryOn, Interrupted, KeptFacts, Restored, commit_results, mark_settled};
use super::retry::{RetryPolicy, Verdict};
use super::session_log::{ConversationChanged, SessionLog, save_conversation};
#[cfg(doc)]
use super::stage::Stage;
use super::stage::{
    Admitted, CallCancel, Decision, Effect, ForAgent, HoldOf, Holds, IfStopped, Outcome, Published,
    Settled, Started, SupersededBy, Supersedes, Waiting, apply_decision, cancel, release,
    stop_running,
};
use super::tasks::{Draining, Leaving, Running, Wake};
use super::tools::{
    Footprint, HostsProgram, InReply, NoProgramTools, ResultFilter, ToolDef, ToolRequest, offered,
};

#[cfg(test)]
mod tests;

/// The purpose of the effect of an agent's own model call in a turn.
pub const PURPOSE: &str = "turn";

/// The notice when the agent has no model to call.
pub(crate) const NO_MODEL: &str = "No model is connected; pick one first.";

/// A turn's recovery so far: the failed calls retried since its last reply.
/// On a plugin's own model call of a turn ([`CallOf`]), such as a summary,
/// it asks the kernel to retry that call as it retries a turn's, and counts
/// that call's retries apart from the turn's: the call sent again carries
/// the count on, with the request, name and purpose and nothing else, so
/// the plugin moves its own markers with
/// [`follow_successor`](super::stage::follow_successor). On a [`TurnCall`]
/// it does nothing.
#[derive(Component, Reflect, Clone, Copy, Debug, Default)]
#[reflect(Component, Default)]
pub struct Recovery {
    /// Retries since the last reply.
    pub retries: u32,
}

/// The wait before a failed [`TurnCall`], or a call with a [`Recovery`] of
/// its own, is sent again, on the hold the
/// kernel puts on it ([`HoldOf`]). Once the wait passed on Bevy's clock, a
/// delayed command despawns the hold and spawns a new call that
/// supersedes the failed one ([`SupersededBy`]), unless the hold is gone by then, as
/// interrupting the turn makes it.
#[derive(Component, Reflect, Clone, Debug)]
#[reflect(Component, from_reflect = false)]
pub struct Backoff {
    /// Which retry this wait is for, from 1.
    pub attempt: u32,
    /// When the call is sent again.
    #[reflect(ignore)]
    pub until: Instant,
}

impl Backoff {
    /// The wait for retry `attempt`, ending `delay` from now.
    pub fn after(attempt: u32, delay: Duration) -> Self {
        Self {
            attempt,
            // The kernel's verdict never waits past what the clock counts;
            // a plugin that edits one past it gets a retry at once.
            until: Instant::now()
                .checked_add(delay)
                .unwrap_or_else(Instant::now),
        }
    }

    /// Whole seconds left to wait, rounded up.
    pub fn seconds_left(&self) -> u64 {
        let left = self.until.saturating_duration_since(Instant::now());
        left.as_secs() + u64::from(left.subsec_nanos() > 0)
    }
}

/// A model call: an effect entity whose request is `request`, sent to
/// `connection`, else to the model of the agent it is [`ForAgent`]. Its
/// [`Outcome`] is rig-core's `Outcome::Completion` (see
/// [`Outcome::completion`]). Prepare may change the request and the
/// connection; after its Edit phase the kernel puts the connection the
/// call goes to on it as [`Adapted`], which the Adapt phases change. Start
/// fits the request to that connection (an option the model cannot take
/// is left out, as none), sends it streamed, and records on the call
/// where it went ([`SentTo`]). A [`TurnCall`] or [`SideCall`] has its
/// request built by the kernel when it is admitted, with its system prompt
/// in parts ([`ModelRequest::prompt`]) and its conversation
/// ([`ModelRequest::history`]) beside it; a plugin's own call, such as a
/// summary, brings its own with [`ModelRequest::new`].
#[derive(Component, Reflect, Clone)]
#[reflect(opaque, Component, Clone)]
#[require(Effect)]
pub struct ModelRequest {
    /// The request, shared with the effect from Start on; edit it with
    /// [`Self::request_mut`].
    pub request: Arc<CompletionRequest>,
    /// The model it goes to, when not its agent's, such as a fallback
    /// model; `Models::connect` makes one. Read once, after
    /// [`PrepareSystems::Edit`](super::stage::PrepareSystems::Edit), into
    /// the call's [`Adapted`]; a later change goes there.
    pub connection: Option<Connection>,
    /// The system prompt of a request the kernel built, in parts, until
    /// Start puts it in front of the request's messages; `None`
    /// for a request a plugin brought whole, and from Start on.
    pub prompt: Option<completion::SystemPrompt>,
    /// The messages of a request the kernel built, until Start puts them
    /// in the request (after the system prompt), in place of what
    /// `request.chat_history` holds: a view of its agent's conversation
    /// without its asides (rig-core's `Conversation::request_view`), whose
    /// edits are never saved and never reach the agent. A Prepare system
    /// edits it as a conversation, so each edit names its author and the
    /// entries it kept keep their ids:
    /// `history.splice(0..0, examples, Author::plugin("few-shot"))`.
    /// Its [`unsaved`](rig_core::conversation::Conversation::unsaved)
    /// changes are who changed the request, and how, until Start; an id
    /// of an entry a plugin added belongs to this request alone. `None`
    /// for a request a plugin brought whole, and from Start on.
    pub history: Option<rig_core::conversation::Conversation>,
}

impl ModelRequest {
    /// A call of `request`, on its agent's model.
    pub fn new(request: impl Into<Arc<CompletionRequest>>) -> Self {
        Self {
            request: request.into(),
            connection: None,
            prompt: None,
            history: None,
        }
    }

    /// The request to edit, such as in Prepare: copied first only while
    /// something else shares it.
    pub fn request_mut(&mut self) -> &mut CompletionRequest {
        Arc::make_mut(&mut self.request)
    }

    /// This call, sent to `connection`.
    #[must_use]
    pub fn on(self, connection: Connection) -> Self {
        Self {
            connection: Some(connection),
            ..self
        }
    }
}

/// On a model call the kernel started: the [`Adapted`] connection it went
/// to, which its request was fitted to, moved here by Start. Its spec says
/// what that model finally takes, such as tools an adapter made it read as
/// text, and its handler is the adapted one. From Start on, the call's
/// [`ModelRequest::request`] is the request as sent to that handler (a
/// layer of the handler may still change what the provider gets). Read it
/// in Review, or once the call settled, to learn what the adapters made of
/// the call rather than guess.
#[derive(Component, Clone)]
pub struct SentTo(pub Connection);

/// The connection a model call goes to, put on it by the kernel after
/// [`PrepareSystems::Edit`](super::stage::PrepareSystems::Edit): its
/// [`ModelRequest::connection`], else its agent's model at that moment, so
/// the call keeps it while held or waiting. Systems in
/// [`PrepareSystems::Adapt`](super::stage::PrepareSystems::Adapt), then
/// [`PrepareSystems::AdaptOutermost`](super::stage::PrepareSystems::AdaptOutermost),
/// change it in place, `Query<&mut Adapted, Added<Admitted>>`: wrap its
/// handler, such as with a stream transform, and change its spec to say
/// what the wrapped model takes, such as tools it reads as text. Fit
/// measures the request against it ([`Adapted::sent`]) and Start sends the
/// request to it, then moves it into [`SentTo`]. A call admitted without a
/// model gets none, and Start answers it with an error, even if its agent
/// was connected meanwhile: a connection put on it later would skip the
/// adapters and Fit. A successor is admitted and adapted anew; one that is
/// [`Rebuilt`] starts from the connection its predecessor's request named.
#[derive(Component, Clone)]
pub struct Adapted(pub Connection);

/// The turn's own model call, [`CallOf`] its turn: built from its agent
/// when admitted (unless spawned with a [`ModelRequest`]), after the
/// messages sent to the agent meanwhile are delivered, and its reply goes
/// into the agent's conversation and carries the turn on or ends it. Its
/// reply streams into its [`Partial`].
#[derive(Component, Reflect, Clone, Copy, Debug, Default)]
#[reflect(Component, Default)]
#[require(Effect, Partial, Name = Name::new("model call"))]
pub struct TurnCall;

/// On a [`TurnCall`] or [`SideCall`] spawned to send again the one call it
/// supersedes ([`SupersededBy`]), such as a retry: its request is built
/// anew and goes to the connection that call's request named, so a call a
/// plugin routed stays on its route, provided the router leaves successors
/// alone. Without it, a successor's request names its agent's model.
#[derive(Component, Reflect, Clone, Copy, Debug, Default)]
#[reflect(Component, Default)]
pub struct Rebuilt;

/// A model call whose request the kernel builds from the agent this names
/// when it is admitted, as a turn's request would be (system prompt,
/// conversation, tools, options), and that is not part of any turn, such
/// as a side question or a preview of the context. Prepare then edits it,
/// such as by adding a question; its [`Outcome`] is the plugin's to take.
#[derive(Component, Reflect, Clone, Copy, Debug)]
#[reflect(Component)]
#[require(Effect)]
pub struct SideCall(pub Entity);

/// On a model call whose handler failed: what the [`RetryPolicy`] says,
/// put by the kernel in Arrive with its turn's [`Recovery`], or, for a call
/// that is not a [`TurnCall`] and has one, its own. Review may read
/// it, edit it in place (`Query<&mut RetryVerdict>`), or take the failure over
/// by superseding the call; for a [`TurnCall`], Commit carries out what is
/// left: `Retry` waits a [`Backoff`] and sends a new call, `GaveUp`,
/// `Overflow` and `Final` end the turn and give the user's message back.
/// A call with a [`Recovery`] of its own is retried the same way, with its
/// request as it is, and any other verdict is its owner's to read.
/// A call refused before it was sent gets none.
#[derive(Component, Clone, Debug)]
pub struct RetryVerdict(pub Verdict);

/// The feed of a model call's stream, read in [`Stage::Arrive`]. It holds
/// at most [`FEED_ITEMS`]: a frame that falls behind slows the reply's read
/// rather than growing memory.
#[derive(Component)]
pub(crate) struct Feed(Receiver<Fed>);

/// The most items of a model call's stream that wait for a frame.
const FEED_ITEMS: usize = 1024;

/// What a model call's stream feeds its entity: an item of any kind came
/// at this time, the reply's end too, with its event, if it is one; or
/// the usage its provider reported so far.
pub(crate) enum Fed {
    Item(web_time::SystemTime, Option<StreamEvent>),
    Usage(Usage),
}

/// On a model call whose provider reported usage before its reply ended:
/// the latest report, all the reply used until then, such as its input
/// counted as the reply starts. A reply that ended carries its own whole
/// usage; a call stopped or superseded before has only this.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct ReportedUsage(pub Usage);

/// An event of a model call's reply as it came, any model call, written in
/// order before the call's outcome is applied: what streamed in
/// [`Stage::Arrive`], a
/// part's start (a tool call's name), its fragments of text, reasoning or
/// argument JSON, and its end (a finished tool call, with its id and
/// arguments). The event's part tells parallel tool calls apart. Every
/// event a call streamed is written, a superseded or settled call's too.
/// A reply whose text did not stream, such as one a plugin answered in
/// place, one a reviewer edited or a failure a reviewer took over, is
/// written in [`Stage::Commit`] just before the call settles, as Review
/// left it, once: the whole reply, one start, fragment and end per part,
/// when nothing streamed, else only its text, in parts after the streamed
/// ones. Text that streamed, even part of it, is never written again, and
/// a superseded call gets none.
/// Bevy keeps a message at least two frames, so a reader in `PostUpdate`
/// sees the last events of a reply that settled this frame. A
/// [`TurnCall`]'s events also add up in its [`Partial`].
#[derive(Message, Clone, Debug)]
pub struct StreamDelta {
    /// The model call.
    pub effect: Entity,
    /// The agent it is [`ForAgent`], if any.
    pub agent: Option<Entity>,
    /// What streamed.
    pub event: StreamEvent,
}

/// When a model call's stream sent its first and its latest item of any
/// kind, such as text, a tool call or the reply's end, and how many it
/// sent: the time to the first token beside its [`Started`], stalls, and
/// when the reply ended. On the call from its first item until it is
/// despawned.
#[derive(Component, Clone, Copy, Debug)]
pub struct StreamTiming {
    /// The wall-clock time of the first item.
    pub first: web_time::SystemTime,
    /// The wall-clock time of the latest item; the reply's end once it
    /// ended.
    pub last: web_time::SystemTime,
    /// How many items came, the end included.
    pub items: u64,
}

/// On a turn one of whose model calls streamed an event: when the first
/// did, the turn's time to its first token. A reply that only ended
/// streamed none.
#[derive(Component, Clone, Copy, Debug)]
pub struct FirstStreamed(pub web_time::SystemTime);

/// Model calls wait on the network: they run on the IO pool.
pub(crate) fn model_pool() -> &'static IoTaskPool {
    IoTaskPool::get_or_init(TaskPool::default)
}

/// Spawns the next model call of `turn`, for `agent`.
pub(crate) fn spawn_turn_call(commands: &mut Commands, turn: Entity, agent: Entity) {
    commands.spawn((TurnCall, CallOf(turn), ForAgent(agent)));
}

/// Fills in a new turn's [`Turn`] from a turn record it opens in its
/// agent's conversation. A [`Restored`] turn is the agent's last turn
/// carried on, with that turn's record while it is open. The turn is
/// [`ForAgent`] its agent from the start, so it is part of the agent's
/// work and its end inserts nothing but [`Settled`].
pub(crate) fn start_turn(mut world: DeferredWorld, context: HookContext) {
    let Some(&TurnOf(agent)) = world.get::<TurnOf>(context.entity) else {
        return;
    };
    world
        .commands()
        .entity(context.entity)
        .try_insert(ForAgent(agent));
    let restored = world.get::<Restored>(context.entity).is_some();
    let Some(mut conversation) = world.get_mut::<Conversation>(agent) else {
        return;
    };
    let last = conversation.turns().next_back().map(|(_, record)| record);
    let record = match last.filter(|record| restored && record.end.is_none()) {
        Some(record) => record,
        None => conversation.open_turn(),
    };
    if let Some(mut turn) = world.get_mut::<Turn>(context.entity) {
        turn.index = record.index;
        turn.start = record.start;
    }
}

/// How `outcome` ends a turn in its record, the answer being the last
/// entry of `conversation`.
fn turn_end(outcome: &TurnOutcome, conversation: &Conversation) -> TurnEnd {
    match outcome {
        TurnOutcome::Answered(_) => {
            let last = conversation.entries().next_back();
            let answer = last.filter(|entry| matches!(entry.message, Message::Assistant(_)));
            TurnEnd::Answered {
                answer: answer.map(|entry| entry.id),
            }
        }
        TurnOutcome::Failed(failure) => TurnEnd::Failed {
            why: failure.why().to_owned(),
            class: Some(failure.class()),
            code: failure.code().map(str::to_owned),
            http_status: failure.http_status(),
        },
        TurnOutcome::Stopped(stop) => TurnEnd::Stopped {
            by: Some(stop.cause().clone()),
            at: None,
            calls: Vec::new(),
        },
    }
}

/// Fails `turn` with `failure`, unless the turn already ends some other
/// way, also by a command queued before this one, such as a stop.
pub(crate) fn fail(commands: &mut Commands, turn: Entity, failure: TurnFailure) {
    commands
        .entity(turn)
        .queue_silenced(move |mut turn: EntityWorldMut| {
            if !turn.contains::<TurnOutcome>() {
                turn.insert(TurnOutcome::Failed(failure));
            }
        });
}

/// The error a turn that failed for `why` shows: the reason as a sentence.
fn failure_notice(why: &str) -> String {
    let why = why.strip_suffix(['.', '?', '!']).unwrap_or(why);
    let mut chars = why.chars();
    let first = chars.next().map(char::to_uppercase);
    let why: String = first.into_iter().flatten().chain(chars).collect();
    format!("{why}.")
}

/// What a failed turn tells the user to do next when no text of theirs
/// goes back to the views, `taken` saying whether a message of theirs was
/// taken out ([`take_unanswered`]). A view that puts a text back says so.
fn way_on(taken: bool) -> &'static str {
    if taken {
        "Your message was taken out of the conversation: send it again, or switch models first."
    } else {
        "Send a message to go on, or switch models first."
    }
}

/// Takes the users' messages no model answered out of `conversation`, in
/// one splice, and returns the text of each of the local user's own
/// ([`EntryRef::is_users_own`](rig_core::conversation::EntryRef::is_users_own))
/// that has one, in the order they were sent; `None` when no message was
/// taken. They follow the last reply that counts, or the note that the
/// user stopped a request; failed replies among them go too, and the
/// results that reply asked for stay, wherever they are, with any notes an
/// earlier version wrote on cleared outputs beside them. A titled user's message, such as a chat bridge's or a skill's,
/// goes without coming back; an agent's or a plugin's keeps its place. A
/// text is what the conversation holds, after Prepare, its text blocks
/// joined; what is not text, such as an image or a file attached, does
/// not come back.
fn take_unanswered(conversation: &mut Conversation) -> Option<Vec<String>> {
    // A reply that failed, or that the token limit cut off before it
    // answered, which a restored session may hold.
    let failed = |message: &Message| {
        matches!(message, Message::Assistant(reply) if match &reply.stop {
            Some(StopReason::Length) => turn_delivered_no_answer(&reply.content),
            stop => stop.as_ref().is_some_and(StopReason::is_failure),
        })
    };
    let settled = conversation.entries().rev().find(|entry| {
        entry.is_stop_marker()
            || matches!(entry.message, Message::Assistant(_)) && !failed(entry.message)
    });
    let from = settled.as_ref().map_or(0, |settled| settled.index + 1);
    // The results that reply asked for stay with it, wherever they are.
    let owed: Vec<&CallId> = match settled.map(|settled| settled.message) {
        Some(Message::Assistant(reply)) => reply.tool_calls().map(|call| &call.id).collect(),
        _ => Vec::new(),
    };
    let (mut taken, mut texts, mut kept) = (false, Vec::new(), Vec::new());
    // Whether anything is left out, such as a stored failed reply.
    let mut changed = false;
    for entry in conversation.entries().skip(from) {
        let users = entry
            .author
            .is_none_or(|author| author.kind == AuthorKind::User);
        let (Message::User { content }, true) = (entry.message, users) else {
            if failed(entry.message) {
                changed = true;
            } else {
                kept.extend(conversation.entry(entry.index));
            }
            continue;
        };
        let is_owed = |item: &UserContent| matches!(item, UserContent::ToolResult(result) if owed.contains(&&result.call));
        // A text is notes only beside a result that stays; any other is asked.
        let holds_owed = content.iter().any(is_owed);
        let (results, asked): (Vec<&UserContent>, Vec<&UserContent>) =
            content.iter().partition(|item| match item {
                UserContent::ToolResult(_) => true,
                UserContent::Text(text) => holds_owed && is_output_notes(&text.text),
                _ => false,
            });
        let results: Vec<UserContent> = results
            .into_iter()
            .filter(|item| is_owed(item) || matches!(item, UserContent::Text(_)))
            .cloned()
            .collect();
        changed |= results.len() < content.len();
        if let Some(mut entry) = conversation
            .entry(entry.index)
            .filter(|_| !results.is_empty())
        {
            entry.message = Arc::new(Message::User { content: results });
            kept.push(entry);
        }
        if asked.is_empty() {
            continue;
        }
        taken = true;
        if entry.is_users_own() {
            let text: Vec<&str> = asked
                .iter()
                .filter_map(|item| match item {
                    UserContent::Text(text) if !is_attachment_text(&text.text) => {
                        Some(text.text.as_str())
                    }
                    _ => None,
                })
                .collect();
            texts.extend((!text.is_empty()).then(|| text.join("\n\n")));
        }
    }
    if changed {
        conversation.restore(from.., kept, Author::rig());
    }
    taken.then_some(texts)
}

/// Whether `text` holds the notes an earlier version wrote beside tool outputs it cleared, in
/// the shape it wrote them, which a session saved then may still have: they stay with their
/// results.
fn is_output_notes(text: &str) -> bool {
    text.starts_with(
        "<cleared-output-notes>\nNotes on the tool outputs above, written before they were \
         cleared:\n",
    ) && text.ends_with("\n</cleared-output-notes>")
}

/// Stops the agent's running turn at once, and, unless the stop is
/// [`plugin_alone`](StopTurn::plugin_alone), the running turns of every
/// agent below it in [`Spawned`], even when the agent itself is idle:
/// stopping follows ancestry, so work meant to outlive its parent is
/// spawned without [`SpawnedBy`](super::agent::SpawnedBy). Each agent's
/// turn stops as [`Stopper::stop`] says, and each agent reached gets one
/// [`StopReached`] once its turn is gone ([`Reaching`]), idle agents after
/// every running one, unless the stop is a plugin's of its turn alone,
/// which also leaves the agents' [`Requests`]; any other ends them.
/// The conversations are written to the log at once, in one flush, so a
/// log that ends mid-turn means a crash, a turn a plugin carries on
/// ([`CarryOn`]) or a log that stopped (shown once, as every log failure
/// is); a stop never waits on the log. Unless it is a plugin's of its turn
/// alone, it drops at once the work earlier stops left [`Draining`] for
/// the agents it reaches, so a second stop forces what the first let clean
/// up, while what this stop cancels may drain.
pub(crate) fn on_stop_turn(
    interrupt: On<StopTurn>,
    (spawned, requests, drains): (
        Query<&Spawned>,
        Query<&Requests>,
        Query<(Entity, &Draining)>,
    ),
    (inboxes, connections): (Inboxes, Query<&Connection>),
    ending: Query<&TurnOutcome>,
    mut stopper: Stopper,
) {
    let (root, cause) = (interrupt.event_target(), &interrupt.cause);
    if let StopScope::Alone { carry_on: carries } = interrupt.scope {
        // A plugin's own turn that is done goes on with what was sent
        // meanwhile, unless it is failed or stopped already.
        if carries
            && let Ok((_, mut conversation, active)) = stopper.agents.get_mut(root)
            && !ending
                .get(active.turn())
                .is_ok_and(TurnOutcome::is_stopping)
            && let Some(next) = carry_on(inboxes.of(root))
        {
            let (turn, connection) = (active.turn(), connections.get(root).ok());
            let into = (Some(turn), &mut stopper.commands);
            let notices = &mut stopper.notices;
            deliver(root, connection, next, &mut conversation, notices, into);
            spawn_turn_call(&mut stopper.commands, turn, root);
        } else if stopper.stop(root, cause.clone(), true) {
            // A plugin ending one turn alone stops no agent: nothing to tell.
            let _ = stopper.log.flush();
        }
        return;
    }
    let below = spawned.iter_descendants::<Spawned>(root);
    let reached: Vec<(Entity, bool)> = std::iter::once(root)
        .chain(below)
        .map(|agent| (agent, stopper.agents.contains(agent)))
        .collect();
    // Only drains already there: those this stop makes are spawned as its
    // commands apply.
    let of_reached = |agent: Entity| reached.iter().any(|&(reached, _)| reached == agent);
    for (drain, _) in drains
        .iter()
        .filter(|(_, d)| d.agent().is_some_and(of_reached))
    {
        stopper.commands.entity(drain).try_despawn();
    }
    // Each running agent's cause is queued before anything a `StopReached`
    // observer stops can queue its own; a turn another stop is still
    // settling keeps that stop's cause if it reached below.
    for &(agent, _) in reached.iter().filter(|&&(_, running)| running) {
        let reaching = Reaching(cause.clone());
        stopper.commands.entity(agent).try_insert_if_new(reaching);
    }
    let mut stopped = false;
    for &(agent, _) in &reached {
        stopped |= stopper.stop(agent, cause.clone(), false);
    }
    for &(agent, _) in reached.iter().filter(|&&(_, running)| !running) {
        stopper.commands.trigger(StopReached {
            entity: agent,
            cause: cause.clone(),
            idle: true,
        });
    }
    let agents = reached.iter().map(|&(agent, _)| agent);
    for requests in requests.iter_many(agents).flatten() {
        requests.end(&mut stopper.commands);
    }
    // A failed write stops the logging, which the frame's log write shows;
    // the turns stop all the same, and nothing more starts unsaved.
    if stopped {
        let _ = stopper.log.flush();
    }
}

/// On an agent whose running turn a [`StopTurn`] that reaches below
/// reached: the stop's cause, sent as its [`StopReached`] once the turn is
/// gone, however it went ([`reach_once_gone`]). The first such stop's
/// cause stands.
#[derive(Component)]
pub(crate) struct Reaching(StopCause);

/// Sends the [`StopReached`] the agent's [`Reaching`] holds, as its turn
/// goes. It arrives once [`ActiveTurn`] is gone.
pub(crate) fn reach_once_gone(
    gone: On<Remove<ActiveTurn>>,
    reaching: Query<&Reaching>,
    mut commands: Commands,
) {
    let agent = gone.entity;
    if let Ok(Reaching(cause)) = reaching.get(agent) {
        commands.entity(agent).try_remove::<Reaching>();
        commands.trigger(StopReached {
            entity: agent,
            cause: cause.clone(),
            idle: false,
        });
    }
}

/// What stopping a turn reads and writes ([`Stopper::stop`]).
#[derive(SystemParam)]
pub(crate) struct Stopper<'w, 's> {
    agents: Query<
        'w,
        's,
        (
            &'static AgentId,
            &'static mut Conversation,
            &'static ActiveTurn,
        ),
    >,
    turns: Query<'w, 's, (&'static mut Turn, Option<&'static Calls>)>,
    replies: Query<'w, 's, ReplyCall>,
    partials:
        Query<'w, 's, &'static Partial, (With<TurnCall>, Without<Settled>, Without<SupersededBy>)>,
    log: Res<'w, SessionLog>,
    committed: MessageWriter<'w, ConversationChanged>,
    commands: Commands<'w, 's>,
    notices: MessageWriter<'w, Notice>,
    exiting: Option<Res<'w, Exiting>>,
    filter: Option<Res<'w, ResultFilter>>,
}

impl Stopper<'_, '_> {
    /// Stops each of `agents`' running turn for `cause`, for its agent
    /// only, not those below, as [`stop`](Self::stop) does, and writes the
    /// log once. No [`StopReached`] is sent.
    pub(crate) fn stop_each(&mut self, agents: Vec<Entity>, cause: &StopCause) {
        let mut stopped = false;
        for agent in agents {
            stopped |= self.stop(agent, cause.clone(), false);
        }
        if stopped {
            let _ = self.log.flush();
        }
    }

    /// Whether `agent`'s turn was stopped or ended and the rest of that
    /// waits in commands: its record has ended while the turn is still on.
    fn settling(&self, agent: Entity) -> bool {
        self.agents.get(agent).is_ok_and(|(_, conversation, _)| {
            conversation
                .turns()
                .next_back()
                .is_some_and(|(_, record)| record.end.is_some())
        })
    }

    /// Stops `agent`'s running turn, for `cause`; whether it had one. What
    /// a streaming reply had sent ([`Partial::stopped`]) is kept as the
    /// model's message, aborted, so the model reads its text as no answer
    /// and none of its tool calls runs, and the user's request is halted:
    /// [`Halt::Kept`] for a plugin's stop, else [`Halt::Stopped`], unless
    /// its call was superseded; every tool call of the last reply gets a
    /// result ([`stopped_answer`]), and every call of the turn that has not
    /// settled is answered so and settled, whatever held it gone. The turn
    /// ends [`TurnOutcome::Stopped`], in its record too, set before its
    /// calls settle, so a call's owner sees it stopped them; the record
    /// names the last entry and the places of the calls the stop cut: those
    /// it answered and the streamed ones. The conversation is saved at
    /// once, and the views told, unless the app exits. A turn whose record
    /// has ended is not stopped again: the rest of a stop waits in
    /// commands, and another stop, such as one a [`StopReached`] observer
    /// makes, can come before they apply.
    pub(crate) fn stop(&mut self, agent: Entity, cause: StopCause, alone: bool) -> bool {
        if self.settling(agent) {
            return false;
        }
        let Ok((id, mut conversation, active)) = self.agents.get_mut(agent) else {
            return false;
        };
        let why = cause.to_string();
        let turn = active.turn();
        let (reply, calls) = match self.turns.get_mut(turn) {
            Ok((mut state, calls)) => (state.reply.take(), calls),
            Err(_) => (None, None),
        };
        let of_turn = || calls.into_iter().flat_map(Calls::iter);
        // A call a plugin started before its reply ended is cancelled below
        // with the turn, and neither it nor a result is kept; the rest of
        // what streamed never ran.
        let started: Vec<&CallId> = self
            .replies
            .iter_many(of_turn())
            .flatten()
            .filter(|call| call.started)
            .map(|call| &call.request.call.id)
            .collect();
        let mut content: Vec<AssistantContent> = self
            .partials
            .iter_many(of_turn())
            .flatten()
            .flat_map(Partial::stopped)
            .collect();
        content.retain(
            |item| !matches!(item, AssistantContent::ToolCall(call) if started.contains(&&call.id)),
        );
        let reply = reply
            .zip(calls)
            .map(|(reply, calls)| reply_calls(reply, calls, &self.replies))
            .unwrap_or_default();
        // The calls the stop cut short: not one a gate decided, nor a
        // restored one that had finished.
        let mut cut: Vec<CallRef> = reply
            .iter()
            .filter(|slot| slot.call.outcome.is_none() && !slot.call.decision.is_decided())
            .filter(|slot| !matches!(slot.call.interrupted, Some(Interrupted::Settled(_))))
            .map(|slot| slot.at.at())
            .collect();
        let filter = self.filter.as_deref();
        let mut stopped_calls: HashMap<Entity, StoppedCall> = HashMap::new();
        for slot in &reply {
            let call = &slot.call;
            if call.settled || stopped_calls.contains_key(&call.entity) {
                continue;
            }
            let (source, raw) = match call.outcome {
                Some(outcome) => (StopSource::Existing, outcome.clone()),
                None => stopped_answer(&why, call),
            };
            let reviewed = filter.and_then(|filter| (filter.0)(&raw));
            stopped_calls.insert(
                call.entity,
                StoppedCall {
                    raw,
                    reviewed,
                    source,
                },
            );
        }
        let results = reply_entry(reply, |call| {
            if let Some(stopped) = stopped_calls.get(&call.entity) {
                return Some(stopped.reviewed.as_ref().unwrap_or(&stopped.raw).clone());
            }
            match call.outcome {
                Some(outcome) => Some(outcome.clone()),
                None => Some(stopped_answer(&why, call).1),
            }
        });
        if let Some(results) = results {
            commit_results(&mut conversation, results);
        }
        // The streamed calls are kept never run: an aborted reply owes no
        // results, and the stop's record names them.
        if !content.is_empty() {
            let aborted = AssistantMessage::aborted(None, content, format!("stopped: {why}"));
            let reply = conversation.push(Message::Assistant(aborted.clone()));
            cut.extend(CallRef::calls(reply, &aborted).map(|(at, _)| at));
        }
        conversation.halt(match cause {
            StopCause::Plugin { .. } => Halt::Kept,
            _ => Halt::Stopped,
        });
        // The stop is drawn under the turn's last entry; a turn that has
        // none, stopped before it added or answered anything, has no place.
        // Ids only grow, so this holds after an edit, such as a compaction,
        // moved what the turn began at.
        let start = conversation
            .turns()
            .next_back()
            .map(|(_, record)| record.start);
        let last = conversation.entries().next_back();
        let at = last
            .filter(|last| start.is_some_and(|start| last.id >= start))
            .map(|last| last.id);
        conversation.end_turn(TurnEnd::Stopped {
            by: Some(cause.clone()),
            at,
            calls: cut,
        });
        let saved = save_conversation(&self.log, agent, id, &mut conversation);
        self.committed.write_batch(saved);
        // A plugin says why it stopped a turn itself.
        let said = match cause {
            _ if self.exiting.is_some() => None,
            StopCause::User => Some("Stopped."),
            StopCause::Restarted => {
                Some("Stopped the turn left unfinished when the session ended.")
            }
            StopCause::Exit(_) | StopCause::Plugin { .. } => None,
        };
        if let Some(said) = said {
            self.notices.write(Notice::info(agent, said));
        }
        let calls: Vec<Entity> = calls.into_iter().flat_map(Calls::iter).collect();
        let reason = CancelReason::from(cause.clone());
        self.commands.queue(move |world: &mut World| {
            // The outcome goes on first, as `stop_calls` finds it, so what
            // observes a call settling sees that its turn stopped.
            if let Ok(mut turn) = world.get_entity_mut(turn) {
                turn.insert(TurnOutcome::Stopped(Stop { cause, alone }));
            }
            // Each call settles answered as the conversation has it, applying
            // the pre-evaluated filter result for reply calls only when the
            // live Outcome still equals the reviewed raw value; any
            // observer-installed, edited, or replaced outcome (including a
            // replaced gate Decision) is re-filtered fresh.
            let mut deferred_reviews: Vec<(Entity, Outcome, Option<Outcome>)> = Vec::new();
            let mut refilter_tools: Vec<Entity> = Vec::new();
            for &call in &calls {
                if let Some(stopped) = stopped_calls.remove(&call) {
                    let unsettled = world
                        .get_entity(call)
                        .is_ok_and(|e| e.contains::<Effect>() && !e.contains::<Settled>());
                    if unsettled {
                        match stopped.source {
                            StopSource::Existing => {}
                            StopSource::Decided => apply_decision(world, call),
                            StopSource::Fallback => {
                                if let Ok(mut entity) = world.get_entity_mut(call)
                                    && !entity.contains::<Outcome>()
                                {
                                    entity.insert(stopped.raw.clone());
                                }
                            }
                        }
                        deferred_reviews.push((call, stopped.raw, stopped.reviewed));
                    }
                } else {
                    answer_stopped(world, call, &why);
                    let unsettled_tool = world.get::<Settled>(call).is_none()
                        && world.get::<ToolRequest>(call).is_some();
                    if unsettled_tool {
                        refilter_tools.push(call);
                    }
                }
            }
            let mut to_apply: Vec<(Entity, Outcome)> = Vec::new();
            for (call, raw, reviewed) in deferred_reviews {
                if world.get::<Settled>(call).is_some() {
                    continue;
                }
                match world.get::<Outcome>(call) {
                    Some(live) if same_outcome(live, &raw) => {
                        if let Some(reviewed) = reviewed {
                            to_apply.push((call, reviewed));
                        }
                    }
                    Some(_) => refilter_tools.push(call),
                    None => {}
                }
            }
            if !refilter_tools.is_empty()
                && let Some(filter) = world.get_resource::<ResultFilter>().cloned()
            {
                for call in refilter_tools {
                    if world.get::<Settled>(call).is_none()
                        && let Some(outcome) = world.get::<Outcome>(call)
                        && let Some(filtered) = (filter.0)(outcome)
                    {
                        to_apply.push((call, filtered));
                    }
                }
            }
            if !to_apply.is_empty() {
                // Advance the change tick so overwriting Outcome after
                // inserting raw preserves raw provenance in EffectRecord.
                world.increment_change_tick();
                for (call, reviewed) in to_apply {
                    if let Some(mut outcome) = world.get_mut::<Outcome>(call) {
                        *outcome = reviewed;
                    }
                }
            }
            for call in calls {
                cancel(world, call, &why, reason.clone());
            }
            if let Ok(mut turn) = world.get_entity_mut(turn) {
                turn.despawn_related::<Holds>();
            }
            if let Ok(mut turn) = world.get_entity_mut(turn) {
                turn.remove::<TurnOf>().insert(Settled);
            }
        });
        true
    }
}

/// How a stopped unsettled tool call's raw answer was produced.
enum StopSource {
    /// Already had an [`Outcome`] before the stop.
    Existing,
    /// Decided by a gate; apply via [`apply_decision`] to preserve `decided_by`.
    Decided,
    /// Fallback answer (`IfStopped`, `Interrupted::Settled`, or cancelled).
    Fallback,
}

/// Whether two [`Outcome`] values carry the same answer, including any
/// non-serialized native tool error source a [`ResultFilter`] can downcast.
fn same_outcome(left: &Outcome, right: &Outcome) -> bool {
    match (&left.0, &right.0) {
        (Err(left), Err(right)) => left == right,
        (Ok(left), Ok(right)) => {
            same_tool_source(left, right)
                && serde_json::to_value(left)
                    .ok()
                    .zip(serde_json::to_value(right).ok())
                    .is_some_and(|(left, right)| left == right)
        }
        _ => false,
    }
}

/// Whether two [`effect::Answered`] values share the same `#[serde(skip)]`
/// concrete [`ToolExecutionError`](rig_core::tool::ToolExecutionError) source.
fn same_tool_source(left: &effect::Answered, right: &effect::Answered) -> bool {
    fn source(answered: &effect::Answered) -> Option<&(dyn std::error::Error + 'static)> {
        match answered {
            effect::Answered::ToolResult { result } => result
                .error()
                .or_else(|| result.refusal())
                .and_then(std::error::Error::source),
            _ => None,
        }
    }
    match (source(left), source(right)) {
        (None, None) => true,
        (Some(left), Some(right)) => std::ptr::addr_eq(left, right),
        _ => false,
    }
}

/// One evaluation of an unsettled stopped call's answer and optional
/// [`ResultFilter`] review, projected to both the conversation save and
/// deferred settlement.
struct StoppedCall {
    raw: Outcome,
    reviewed: Option<Outcome>,
    source: StopSource,
}

/// What a stop for `why` answers a call of the reply with that has no
/// answer ([`stop_fallback`]), and how.
fn stopped_answer(why: &str, call: &ReplyCallItem) -> (StopSource, Outcome) {
    let ran = (true, call.started, call.restored, call.footprint);
    match stop_fallback(
        why,
        call.if_stopped,
        call.decision.get(),
        call.interrupted,
        ran,
    ) {
        Fallback::Decided(decided) => (StopSource::Decided, decided.clone()),
        Fallback::Answer(answer) => (StopSource::Fallback, answer),
    }
}

/// Answers `call`, an unsettled effect without an answer, as a stop or a
/// failure for `why` does ([`stop_fallback`]): a decision as Start would.
fn answer_stopped(world: &mut World, call: Entity, why: &str) {
    let Ok(entity) = world.get_entity(call) else {
        return;
    };
    if !entity.contains::<Effect>() || entity.contains::<Settled>() || entity.contains::<Outcome>()
    {
        return;
    }
    let decided = entity.get::<Decision>().and_then(Decision::get);
    let ran = (
        entity.contains::<ToolRequest>(),
        entity.contains::<Started>(),
        entity.contains::<Restored>(),
        entity.get::<Footprint>(),
    );
    match stop_fallback(why, entity.get(), decided, entity.get(), ran) {
        Fallback::Decided(_) => apply_decision(world, call),
        Fallback::Answer(answer) => {
            if let Ok(mut call) = world.get_entity_mut(call) {
                call.insert(answer);
            }
        }
    }
}

/// How a call a stop or a failure cuts short is answered.
enum Fallback<'a> {
    /// With the decision a gate made.
    Decided(&'a Outcome),
    /// With this.
    Answer(Outcome),
}

/// How a stop or a failure for `why` answers a call that has no answer:
/// with what it says if stopped ([`IfStopped`]), else what a gate
/// `decided`, else, for a call a restore carried over settled
/// ([`Interrupted`]), the result it settled with before the session
/// stopped, else as cancelled, a tool call as
/// [`not_finished`](feedback::not_finished) says.
fn stop_fallback<'a>(
    why: &str,
    if_stopped: Option<&IfStopped>,
    decided: Option<&'a Outcome>,
    interrupted: Option<&Interrupted>,
    (tool, started, restored, footprint): (bool, bool, bool, Option<&Footprint>),
) -> Fallback<'a> {
    if let Some(IfStopped(outcome)) = if_stopped {
        return Fallback::Answer(outcome.clone());
    }
    if let Some(decided) = decided {
        return Fallback::Decided(decided);
    }
    if let Some(Interrupted::Settled(result)) = interrupted {
        return Fallback::Answer(result.clone().into());
    }
    let ran = may_have_run(started, interrupted.is_some(), restored, footprint);
    let said = match tool {
        true => not_finished_text(why, ran, footprint),
        false => why.to_owned(),
    };
    Fallback::Answer(Outcome(Err(ErrorReport::new(ErrorKind::Cancelled, said))))
}

/// Whether a call a stop cuts short may have run: it started, a restore
/// found it marked started, or it is a restored call that only reads,
/// whose start the log does not mark.
fn may_have_run(
    started: bool,
    interrupted: bool,
    restored: bool,
    footprint: Option<&Footprint>,
) -> bool {
    let reads = footprint.is_some_and(|footprint| footprint.0.reads_only());
    started || interrupted || (restored && reads)
}

/// What a tool call that did not finish, for `why`, the model reads
/// ([`feedback::not_finished`]); a call with no [`Footprint`] yet may
/// change anything.
fn not_finished_text(why: &str, started: bool, footprint: Option<&Footprint>) -> String {
    let footprint = footprint.cloned().unwrap_or_default();
    feedback::not_finished(why, started, &footprint.0)
}

/// The result of a tool call that did not finish, for `why`
/// ([`not_finished_text`]).
pub(crate) fn not_finished(why: &str, started: bool, footprint: Option<&Footprint>) -> ToolResult {
    let text = not_finished_text(why, started, footprint);
    ToolResult::failed(ToolExecutionError::new(ToolErrorKind::Cancelled, text))
}

/// Builds the tool-results conversation entry for `slots` using `answer_of` to
/// select each call's outcome, with what each call published
/// ([`ReplyCallItem::facts`]). `None` when that leaves no result.
fn reply_entry(
    slots: Vec<ReplySlot>,
    answer_of: impl Fn(&ReplyCallItem) -> Option<Outcome>,
) -> Option<Entry> {
    let facts: ResultFacts = slots
        .iter()
        .filter_map(|slot| {
            let facts = slot.call.facts().filter(|facts| !facts.is_empty())?;
            let facts = facts.with_at(slot.at.at());
            Some((slot.asked.call.id.clone(), facts))
        })
        .collect();
    let results: Vec<_> = slots
        .into_iter()
        .filter_map(|slot| {
            let result = answer_of(&slot.call)?.tool_result();
            Some(slot.asked.call.answer(&result))
        })
        .collect();
    (!results.is_empty()).then(|| Entry::new(Message::tool_results(results)).with_facts(facts))
}

/// The results of a reply's tool calls, in call order: each answered
/// call's result, else what it says its result is if stopped
/// ([`IfStopped`]), else what `missing` gives it, else nothing for it, a
/// call that never settled through `filter`; with what each call published
/// ([`ReplyCallItem::facts`]).
/// `None` when that leaves no result.
fn reply_results(
    slots: Vec<ReplySlot>,
    missing: impl Fn(&ReplyCallItem) -> Option<Outcome>,
    filter: Option<&ResultFilter>,
) -> Option<Entry> {
    reply_entry(slots, |call| {
        let outcome = match call.outcome {
            Some(outcome) => outcome.clone(),
            None => {
                let stopped = call.if_stopped.map(|stopped| stopped.0.clone());
                stopped.or_else(|| missing(call))?
            }
        };
        let filtered = filter
            .filter(|_| !call.settled)
            .and_then(|filter| (filter.0)(&outcome));
        Some(filtered.unwrap_or(outcome))
    })
}

/// How long exit waits for running calls to be cancelled. A cancellation
/// waits for a pool thread to drop the call's future, which records its
/// effect as cancelled before the last flush and ends what it started,
/// such as a command's processes; a plugin tool that blocks in `poll` must
/// not stall the exit, so whatever misses this is dropped.
const EXIT_GRACE: Duration = Duration::from_secs(1);

/// Inserted when the app exits, before its turns stop: why they stop, as
/// their records and their calls' results say it, such as "the run was
/// interrupted". The harness inserts it from its exit reason; without it,
/// the exit inserts the default, "the run ended". A message still on its
/// way is kept for the restart rather than handed back.
#[derive(Resource, Clone, Debug, PartialEq, Eq)]
pub struct Exiting(pub String);

impl Default for Exiting {
    fn default() -> Self {
        Self("the run ended".to_owned())
    }
}

/// On exit (`/quit` or a signal; `/reload` and switching sessions wait for
/// idle agents) stops every running turn as the user's stop does, for the
/// [`Exiting`] reason, so a restart finds nothing to carry on; a turn a
/// plugin lets [`CarryOn`] is left unended for the restart, the results its
/// reply's calls got logged. Every [`Running`] task, a plugin's too, is
/// taken first and cancelled within [`EXIT_GRACE`], and each message still
/// on its way to an agent is kept in its inbox.
pub(crate) fn stop_turns_on_exit(world: &mut World) {
    let why = world.get_resource_or_init::<Exiting>().0.clone();
    let mut leaving = take_running(world, &why);
    if let Err(error) = world.run_system_cached_with(stop_for_exit, why) {
        warn!("could not stop the running turns at exit: {error}");
    }
    world.flush();
    if let Err(error) = world.run_system_cached(keep_on_the_way) {
        warn!("could not keep the messages on their way at exit: {error}");
    }
    let deadline = Instant::now() + EXIT_GRACE;
    loop {
        leaving = leaving.into_iter().filter_map(Leaving::poll).collect();
        // On the web the calls run on this thread: waiting cannot help them.
        if leaving.is_empty() || cfg!(target_family = "wasm") || Instant::now() >= deadline {
            break;
        }
        #[cfg(not(target_family = "wasm"))]
        std::thread::sleep(Duration::from_millis(2));
    }
    if let Err(error) = world.run_system_cached(log_answered_results) {
        warn!("could not log the results of the turns left for the restart: {error}");
    }
    let left: Vec<Entity> = world
        .query_filtered::<Entity, With<TurnOf>>()
        .iter(world)
        .collect();
    for turn in left {
        world.despawn(turn);
    }
    world.flush();
}

/// Stops each running turn no plugin lets [`CarryOn`], for `why`.
fn stop_for_exit(
    In(why): In<String>,
    turns: Query<&TurnOf, Without<CarryOn>>,
    mut stopper: Stopper,
) {
    let agents: Vec<Entity> = turns.iter().map(|&TurnOf(agent)| agent).collect();
    stopper.stop_each(agents, &StopCause::Exit(why));
}

/// Logs the results the calls of the replies left for the restart got so
/// far, in call order; the restart answers the rest.
fn log_answered_results(
    turns: Query<(&TurnOf, &Turn, &Calls)>,
    replies: Query<ReplyCall>,
    mut agents: Query<&mut Conversation>,
    filter: Option<Res<ResultFilter>>,
) {
    for (&TurnOf(agent), state, calls) in &turns {
        let Some(reply) = state.reply else {
            continue;
        };
        let calls = reply_calls(reply, calls, &replies);
        let results = reply_results(calls, |_| None, filter.as_deref());
        if let Ok(mut conversation) = agents.get_mut(agent)
            && let Some(results) = results
        {
            commit_results(&mut conversation, results);
        }
    }
}

/// Fires every [`CallCancel`] for the exit's `why`, an open tool call's
/// too, keeping the first reason of what was cancelled before, then takes
/// every [`Running`] task off its entity, a plugin's too, and every
/// [`Draining`] one, for the exit to wait on: each is cancelled, unless its
/// work holds a cleanup guard, when it may finish until it drops its last
/// guard or the exit's grace runs out.
fn take_running(world: &mut World, why: &str) -> Vec<Leaving> {
    let reason = CancelReason::from(StopCause::Exit(why.to_owned()));
    for cancel in world.query::<&CallCancel>().iter(world) {
        cancel.0.cancel(reason.clone());
    }
    let tasks: Vec<Entity> = world
        .query_filtered::<Entity, Or<(With<Running>, With<Draining>)>>()
        .iter(world)
        .collect();
    let mut leaving = Vec::with_capacity(tasks.len());
    for task in tasks {
        let Ok(mut task) = world.get_entity_mut(task) else {
            continue;
        };
        if let Some(running) = task.take::<Running>() {
            let scope = task.get::<CallCancel>().map(|cancel| cancel.0.clone());
            leaving.push(Leaving::new(running, scope));
        }
        if let Some(draining) = task.take::<Draining>() {
            leaving.push(Leaving::from(draining));
            task.despawn();
        }
    }
    leaving
}

/// An agent as the kernel builds a model request from it.
#[derive(QueryData)]
#[query_data(mutable)]
pub(crate) struct Builder {
    id: &'static AgentId,
    cache: Option<&'static CacheKey>,
    connection: Option<&'static Connection>,
    effort: &'static ReasoningSetting,
    prompt: &'static SystemPrompt,
    access: &'static ToolAccess,
    no_program_tools: Has<NoProgramTools>,
    conversation: &'static mut Conversation,
    parent: Option<&'static EffectParent>,
}

/// A model call whose request the kernel builds, as Admit finds it.
#[derive(QueryData)]
#[query_data(mutable)]
pub(crate) struct Unbuilt {
    entity: Entity,
    effect: &'static mut Effect,
    from: Option<&'static SideCall>,
    turn_call: Has<TurnCall>,
    restored: Has<Restored>,
    of: Option<&'static CallOf>,
    agent: Option<&'static ForAgent>,
    supersedes: Option<&'static Supersedes>,
    rebuilt: Has<Rebuilt>,
}

/// What a request is built from besides its agent: the tools and prompt
/// sections.
#[derive(SystemParam)]
pub(crate) struct Parts<'w, 's> {
    tools: Query<'w, 's, (&'static ToolDef, Has<HostsProgram>)>,
    sections: Query<'w, 's, (&'static PromptSection, Option<&'static SectionOf>)>,
}

/// Builds the [`ModelRequest`] of each [`TurnCall`] and [`SideCall`]
/// admitted this pass without one, in [`Stage::Admit`]: the agent's system
/// prompt with its prompt sections, its conversation, the tools,
/// sorted by name so the prompt cache keeps them, and its model's options
/// with its reasoning setting. A [`Rebuilt`] call goes to the connection
/// the request of the one call it supersedes named; any other goes to its
/// agent's. A turn's call first delivers the steering
/// and Inform messages its agent accepted meanwhile, unless it is
/// [`Restored`]. A call the kernel cannot build is answered with why.
pub(crate) fn build_requests(
    mut unbuilt: Query<
        Unbuilt,
        (
            Or<(With<TurnCall>, With<SideCall>)>,
            Added<Admitted>,
            Without<ModelRequest>,
            Without<Outcome>,
            Without<Started>,
        ),
    >,
    turns: Query<&TurnOf>,
    sent: Query<&ModelRequest>,
    mut agents: Query<Builder>,
    inboxes: Inboxes,
    parts: Parts,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    let mut delivered = HashSet::new();
    for mut call in &mut unbuilt {
        let turn = call.of.map(|of| of.0);
        let agent = call
            .from
            .map(|from| from.0)
            .or(call.agent.map(|agent| agent.0))
            .or_else(|| turns.get(turn?).ok().map(|of| of.0));
        let mut built = commands.entity(call.entity);
        let Some((agent, mut builder)) =
            agent.and_then(|agent| Some((agent, agents.get_mut(agent).ok()?)))
        else {
            let why = ErrorReport::new(ErrorKind::Internal, "a model call needs an agent");
            built.try_insert_if_new(Outcome(Err(why)));
            continue;
        };
        if call.agent.is_none() {
            built.try_insert(ForAgent(agent));
        }
        let effect = &mut *call.effect;
        if effect.parent.is_none() {
            effect.parent = builder.parent.map(|parent| parent.0);
        }
        let mut replaced = call.supersedes.into_iter().flat_map(Supersedes::iter);
        let kept = match (replaced.next(), replaced.next()) {
            (Some(one), None) if call.rebuilt => {
                sent.get(one).ok().and_then(|it| it.connection.as_ref())
            }
            _ => None,
        };
        let connection = kept.or(builder.connection);
        // A restored call delivers none: a restart that stops its turn
        // hands them back, and one that carries it on sends them next.
        if call.turn_call {
            effect.purpose.get_or_insert(PURPOSE.into());
        }
        if call.turn_call && !call.restored {
            let waiting = inboxes.of(agent).into_iter().filter(|(entity, message)| {
                message.mode != DeliveryMode::Queue && delivered.insert(*entity)
            });
            let conversation = &mut *builder.conversation;
            let into = (turn, &mut commands);
            deliver(agent, connection, waiting, conversation, &mut notices, into);
        }
        if call.turn_call && builder.conversation.messages().is_empty() {
            let why = ErrorReport::new(ErrorKind::Internal, "The conversation is empty.");
            commands
                .entity(call.entity)
                .try_insert_if_new(Outcome(Err(why)));
            continue;
        }
        let history = builder.conversation.request_view();
        let model = build((agent, &builder), connection, &parts, history);
        commands.entity(call.entity).try_insert(model);
    }
}

/// The request `agent`, as `builder` reads it, sends with `history` to
/// `connection`, if it has one.
fn build(
    (agent, builder): (Entity, &BuilderItem),
    connection: Option<&Connection>,
    parts: &Parts,
    history: rig_core::conversation::Conversation,
) -> ModelRequest {
    // Offered by access alone: Start takes them away from a final model
    // that calls none. Agents with `NoProgramTools` are never offered
    // `HostsProgram` tools.
    let defs = parts
        .tools
        .iter()
        .filter(|&(_, hosts_program)| !(builder.no_program_tools && hosts_program))
        .map(|(def, _)| def);
    let offered = offered(defs, builder.access);
    // The role, then the sections by order, then tag.
    let mut sections: Vec<&PromptSection> = parts
        .sections
        .iter()
        .filter(|(_, of)| of.is_none_or(|of| of.0 == agent))
        .map(|(section, _)| section)
        .collect();
    sections.sort_by(|a, b| (a.order, &a.tag).cmp(&(b.order, &b.tag)));
    let sections = sections
        .into_iter()
        .map(|section| Section::new(&section.tag, &section.text));
    let prompt = completion::SystemPrompt {
        role: builder.prompt.0.clone(),
        sections: sections.collect(),
    };
    let effort = builder.effort.0;
    let spec = connection.map(|connection| &*connection.spec);
    let options = spec.map_or_else(
        || {
            let options = GenerationOptions::default();
            match effort {
                Some(reasoning) => options.reasoning(reasoning),
                None => options,
            }
        },
        |spec| spec.default_options(effort),
    );
    let request = CompletionRequest::from(Vec::new())
        .tools(offered.iter().map(|def| def.0.clone()))
        .options(options.cache_key(CacheKey::of(builder.cache, builder.id)));
    ModelRequest {
        request: request.into(),
        connection: connection.cloned(),
        prompt: Some(prompt),
        history: Some(history),
    }
}

/// Puts on each model call admitted this pass the connection it goes to,
/// once Edit routed it: its own, else its agent's.
pub(crate) fn route_calls(
    calls: Query<(Entity, &ModelRequest, Option<&ForAgent>), Added<Admitted>>,
    agents: Query<&Connection, With<Agent>>,
    mut commands: Commands,
) {
    for (call, model, agent) in &calls {
        let own = agent.and_then(|&ForAgent(agent)| agents.get(agent).ok());
        if let Some(connection) = model.connection.as_ref().or(own) {
            commands
                .entity(call)
                .try_insert(Adapted(connection.clone()));
        }
    }
}

impl Adapted {
    /// The request Start sends for `model` to this connection: its
    /// [`history`](ModelRequest::history)'s messages, tools taken off a
    /// model that calls none, options left unset taking that model's
    /// defaults (its caching), options it does not take left out, and the
    /// [`prompt`](ModelRequest::prompt) in front. Read it in Prepare's Fit
    /// phase to measure a request as its model will get it, or in Gate to
    /// answer a call with what its model would have been sent.
    pub fn sent(&self, model: &ModelRequest) -> CompletionRequest {
        self.sending(model).0
    }

    /// The options the request Start sends for `model` leaves out: those
    /// this model does not take and those its handler's check refuses. The
    /// check builds the provider's request, so a caller that needs only
    /// [`sent`](Self::sent) does not pay for it.
    pub fn dropped(&self, model: &ModelRequest) -> Vec<UnsupportedOption> {
        let (request, mut dropped) = self.sending(model);
        let kind = EffectKind::Completion {
            request: request.into(),
            stream: true,
        };
        dropped.extend(self.0.handler.0.check(&kind));
        dropped
    }

    /// [`Self::sent`], with the options fitting left out: Start on a copy
    /// of `model`, whose messages are shared.
    fn sending(&self, model: &ModelRequest) -> (CompletionRequest, Vec<UnsupportedOption>) {
        let mut model = model.clone();
        let dropped = self.start(&mut model);
        (Arc::unwrap_or_clone(model.request), dropped)
    }

    /// Makes `model`'s request the one [`Self::sent`] says, in place, and
    /// returns the options fitting left out.
    pub(crate) fn start(&self, model: &mut ModelRequest) -> Vec<UnsupportedOption> {
        let request = Arc::make_mut(&mut model.request);
        let dropped = self.fit(request);
        let history = match model.history.take() {
            Some(history) => history.into_messages(),
            None => mem::take(&mut request.chat_history),
        };
        // The system prompt, if the request has one in parts, goes first.
        let prompt = model.prompt.take();
        let prompt = prompt.map(|prompt| Arc::new(Message::system(prompt.text())));
        request.chat_history = prompt.into_iter().chain(history).collect();
        dropped
    }

    /// Fits `request` to this connection: tools taken off a model that
    /// calls none, options left unset taking that model's defaults (its
    /// caching), options it does not take left out.
    fn fit(&self, request: &mut CompletionRequest) -> Vec<UnsupportedOption> {
        let spec = &self.0.spec;
        if !spec.tools {
            request.tools.clear();
        }
        // An option the request leaves unset is the final model's default,
        // whoever built the request for whichever model; `cache` is the
        // only default a model has, and a new one is filled the same way.
        if request.options.cache.is_none() {
            request.options.cache = spec.default_options(request.options.reasoning).cache;
        }
        spec.fit(request)
    }
}

/// Streams the reply, feeding `feed` when each item comes and with its
/// events, waking the loop for each, and
/// returns the response the provider ended it with.
pub(crate) async fn stream_reply(
    reply: Reply,
    feed: Sender<Fed>,
    wake: Wake,
) -> Result<effect::Answered, ErrorReport> {
    let mut events = reply.into_stream();
    while let Some(item) = events.next().await {
        let event = match item {
            Err(report) => return Err(report),
            // Where the reply is from, before its first item.
            Ok(Relayed::Origin(_)) => continue,
            Ok(Relayed::Done(response)) => {
                // The call may be gone, which closes the feed; the reply
                // still finishes.
                let end = Fed::Item(web_time::SystemTime::now(), None);
                feed.send(end).await.ok();
                return Ok(effect::Answered::Completion(response));
            }
            Ok(Relayed::Usage(usage)) => {
                feed.send(Fed::Usage(usage)).await.ok();
                wake.wake();
                continue;
            }
            Ok(Relayed::Item(Item::Event(event))) => Some(event),
            Ok(Relayed::Item(_)) => None,
        };
        feed.send(Fed::Item(web_time::SystemTime::now(), event))
            .await
            .ok();
        wake.wake();
    }
    Err(stream_truncated())
}

/// The channel a model call streams into: the sender for its task, and
/// the [`Feed`] for its entity.
pub(crate) fn feed() -> (Sender<Fed>, Feed) {
    let (sender, receiver) = async_channel::bounded(FEED_ITEMS);
    (sender, Feed(receiver))
}

/// What a model call's [`StreamDelta`]s carried: whether its reply's text
/// is out, and the first part position no event named, where text that
/// never streamed goes ([`write_unstreamed`]).
#[derive(Component, Clone, Copy, Default, PartialEq)]
pub(crate) struct Written {
    text: bool,
    parts: u32,
}

impl Written {
    /// Counts `event` as written.
    fn note(&mut self, event: &StreamEvent) {
        self.text |= matches!(event, StreamEvent::Text { .. });
        let next = u32::try_from(event.part().index()).map_or(u32::MAX, |at| at.saturating_add(1));
        self.parts = self.parts.max(next);
    }
}

/// Reads what each model call streamed, in [`Stage::Arrive`] after the
/// finished calls' outcomes, so a reply that finished has fed it all: its
/// [`StreamTiming`], a [`StreamDelta`] per event, in order, each event
/// into its [`Partial`], if it has one, its [`ReportedUsage`], and what
/// the deltas carried ([`Written`]).
pub(crate) fn stream_partials(
    mut calls: Query<(
        Entity,
        &Feed,
        Option<&Written>,
        Option<&mut Partial>,
        Option<&mut StreamTiming>,
        Option<&ForAgent>,
        Option<&CallOf>,
        Has<TurnCall>,
    )>,
    mut deltas: MessageWriter<StreamDelta>,
    mut commands: Commands,
) {
    for (effect, feed, was, mut partial, mut streamed, agent, of, turn_call) in &mut calls {
        let mut written = was.copied().unwrap_or_default();
        // The stamp of a call whose first item came now.
        let mut first: Option<StreamTiming> = None;
        // What came before this look, so a stream that keeps feeding never
        // holds the frame; a finished reply sent all of it before it did.
        let came = feed.0.len();
        for fed in std::iter::from_fn(|| feed.0.try_recv().ok()).take(came) {
            let (at, event) = match fed {
                Fed::Item(at, event) => (at, event),
                Fed::Usage(usage) => {
                    commands.entity(effect).try_insert(ReportedUsage(usage));
                    continue;
                }
            };
            match streamed.as_deref_mut().or(first.as_mut()) {
                Some(stamp) => {
                    stamp.last = at;
                    stamp.items += 1;
                }
                None => {
                    first = Some(StreamTiming {
                        first: at,
                        last: at,
                        items: 1,
                    });
                }
            }
            let Some(event) = event else {
                continue;
            };
            if let Some(&CallOf(turn)) = of.filter(|_| turn_call) {
                commands.entity(turn).try_insert_if_new(FirstStreamed(at));
            }
            let into = (&mut written, partial.as_deref_mut(), &mut deltas);
            emit_delta((effect, agent), event, into);
        }
        if let Some(first) = first {
            commands.entity(effect).try_insert(first);
        }
        if was.copied().unwrap_or_default() != written {
            commands.entity(effect).try_insert(written);
        }
    }
}

/// Writes, in [`Stage::Commit`] just before the kernel settles, the reply
/// text that did not stream of each model call about to settle with a
/// reply (answered, unheld, not superseded), once: the outcome as Review
/// left it, so
/// an answer a plugin gave in place, one a reviewer edited, and a failure
/// a reviewer took over all count. When nothing streamed, the whole reply
/// comes as a stream would have written it, each part of its `choice`
/// whole at its own position; else only its text parts that are not
/// empty, at the positions after the streamed ones. Text that
/// streamed, even part of it, is never written again, and a superseded
/// call gets nothing. Not when a Review system failed, as nothing settles
/// then. The call's feed goes, so a cancelled handler's late
/// items never follow.
pub(crate) fn write_unstreamed(
    mut calls: Query<
        (
            Entity,
            &Outcome,
            Option<&Written>,
            Option<&mut Partial>,
            Option<&ForAgent>,
        ),
        (
            With<ModelRequest>,
            Without<Settled>,
            Without<SupersededBy>,
            Without<Holds>,
        ),
    >,
    mut deltas: MessageWriter<StreamDelta>,
    mut commands: Commands,
) {
    for (effect, outcome, was, mut partial, agent) in &mut calls {
        let mut written = was.copied().unwrap_or_default();
        let Some(reply) = outcome.completion().filter(|_| !written.text) else {
            continue;
        };
        let after = written.parts;
        let parts = reply.choice.iter().filter(|content| {
            after == 0 || matches!(content, AssistantContent::Text(text) if !text.text.is_empty())
        });
        let parts = (after..).zip(parts);
        for event in parts.flat_map(|(at, content)| StreamEvent::whole(Part::new(at), content)) {
            let into = (&mut written, partial.as_deref_mut(), &mut deltas);
            emit_delta((effect, agent), event, into);
        }
        written.text = true;
        commands
            .entity(effect)
            .try_insert(written)
            .try_remove::<Feed>();
    }
}

/// Writes `event`, of the model call `effect` for `agent`, as a
/// [`StreamDelta`], counted as `written` and followed by its `partial`.
fn emit_delta(
    (effect, agent): (Entity, Option<&ForAgent>),
    event: StreamEvent,
    (written, partial, deltas): (
        &mut Written,
        Option<&mut Partial>,
        &mut MessageWriter<StreamDelta>,
    ),
) {
    written.note(&event);
    if let Some(partial) = partial {
        partial.follow(&event);
    }
    let agent = agent.map(|agent| agent.0);
    deltas.write(StreamDelta {
        effect,
        agent,
        event,
    });
}

/// Puts the [`RetryPolicy`]'s [`RetryVerdict`] on each model call whose
/// handler just failed, in [`Stage::Arrive`], counting its turn's
/// [`Recovery`], or, for a call that is not a [`TurnCall`] and has one, its
/// own.
pub(crate) fn judge_failures(
    failed: Query<
        (
            Entity,
            &Effect,
            &Outcome,
            Option<&CallOf>,
            (Option<&Recovery>, Has<TurnCall>),
        ),
        (With<ModelRequest>, Added<Outcome>, Without<Settled>),
    >,
    turns: Query<&Recovery>,
    policy: Res<RetryPolicy>,
    mut commands: Commands,
) {
    for (call, effect, Outcome(outcome), of, own) in &failed {
        let own = own_count(own);
        let Err(report) = outcome else {
            continue;
        };
        if !effect.ran() {
            continue;
        }
        let retries = own
            .or_else(|| of.and_then(|of| turns.get(of.0).ok()))
            .map_or(0, |recovery| recovery.retries);
        // std's clock, which a `Retry-After` date is read against, read
        // through `web_time` so it works on the web too.
        let now = UNIX_EPOCH + Duration::from_millis(now_ms());
        let verdict = policy.verdict(report, retries, now);
        commands.entity(call).try_insert(RetryVerdict(verdict));
    }
}

/// The count a failed call's retries go by when it is not its turn's: the
/// call's own [`Recovery`], unless it is a [`TurnCall`], which counts on
/// its turn whatever it carries.
fn own_count((own, turn_call): (Option<&Recovery>, bool)) -> Option<&Recovery> {
    own.filter(|_| !turn_call)
}

/// Holds each failed [`TurnCall`], and each failed model call with a
/// [`Recovery`] of its own, whose verdict, after Review, is still
/// `Retry` with a [`Backoff`], in [`Stage::Commit`] before the kernel
/// settles, and sends a new call that supersedes it once the wait passed,
/// if the hold is still there then: a turn's call built anew, another with
/// its request as it is, its name if it has one, and its purpose. Not when a Review system
/// failed, nor for a turn that is failed or stopped.
pub(crate) fn back_off(
    failed: Query<
        (
            (Entity, &Effect, &Outcome, &RetryVerdict, &CallOf),
            (Option<&Recovery>, Has<TurnCall>),
        ),
        (
            Or<(With<TurnCall>, With<Recovery>)>,
            Without<TurnOf>,
            Without<Holds>,
            Without<Settled>,
            Without<SupersededBy>,
        ),
    >,
    mut turns: Query<(&TurnOf, &mut Recovery, Option<&TurnOutcome>)>,
    policy: Res<RetryPolicy>,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    for (call, (own, turn_call)) in &failed {
        let (call, effect, Outcome(outcome), RetryVerdict(verdict), &CallOf(turn)) = call;
        let (Err(report), Verdict::Retry(delay)) = (outcome, verdict) else {
            continue;
        };
        let Ok((&TurnOf(agent), mut recovery, ending)) = turns.get_mut(turn) else {
            continue;
        };
        if ending.is_some_and(TurnOutcome::is_stopping) {
            continue;
        }
        let own = own_count((own, turn_call)).map(|own| Recovery {
            retries: own.retries + 1,
        });
        let attempt = own.map_or_else(
            || {
                recovery.retries += 1;
                recovery.retries
            },
            |own| own.retries,
        );
        let backoff = Backoff::after(attempt, *delay);
        notices.write(Notice::info(
            agent,
            format!(
                "The model call failed: {report}. Retrying in {}s (retry {}/{}).",
                backoff.seconds_left(),
                backoff.attempt,
                policy.max_retries
            ),
        ));
        let hold = commands
            .spawn((Name::new("retry wait"), backoff, HoldOf(call)))
            .id();
        let mut again = Effect::with_parent_id(effect.parent);
        again.purpose.clone_from(&effect.purpose);
        commands
            .delayed()
            .duration(*delay)
            .queue(move |world: &mut World| {
                // Interrupting the turn despawned the call and its hold.
                if world.get_entity(hold).is_err() {
                    return;
                }
                world.despawn(hold);
                let of = (CallOf(turn), ForAgent(agent), again);
                let Some(own) = own else {
                    let mut retry = world.spawn((TurnCall, Rebuilt, of));
                    retry.add_related::<SupersededBy>(&[call]);
                    return;
                };
                let Some(request) = world.get::<ModelRequest>(call).cloned() else {
                    return;
                };
                let name = world.get::<Name>(call).cloned();
                let mut retry = world.spawn((request, own, of));
                if let Some(name) = name {
                    retry.insert(name);
                }
                retry.add_related::<SupersededBy>(&[call]);
            });
    }
}

/// Answers every admitted call of a failed or stopped turn that has not
/// settled, in [`Stage::Commit`] before the kernel settles, with its
/// [`stop_fallback`] ([`answer_stopped`]): its pending decision, what it
/// says if stopped, the result a restore carried over, or as cancelled.
/// The work of a call it answers is stopped ([`stop_running`]) for the
/// stop's [`CancelReason`], or [`CancelReason::ParentEnded`] if the turn
/// failed, so work holding a cleanup guard drains. It applies no
/// [`ResultFilter`], and a failed turn's conversation keeps these answers
/// unfiltered too ([`commit_replies`]). Whatever holds them is despawned,
/// so they settle in this pass and the turn can end. A call spawned since
/// the last pass is left for Admit, where a new [`TurnCall`] carries the
/// turn on.
pub(crate) fn stop_calls(
    turns: Query<(&TurnOutcome, &Calls), With<TurnOf>>,
    calls: Query<Option<&Holds>, (With<Admitted>, Without<Settled>)>,
    mut commands: Commands,
) {
    for (ending, of) in &turns {
        let Some(why) = ending.stops() else {
            continue;
        };
        let reason = match ending {
            TurnOutcome::Stopped(stop) => CancelReason::from(stop.cause().clone()),
            _ => CancelReason::ParentEnded,
        };
        for call in of.iter() {
            if let Ok(holds) = calls.get(call) {
                release(&mut commands, holds);
                let (why, reason) = (why.clone(), reason.clone());
                commands.queue(move |world: &mut World| {
                    let answered = world.get::<Outcome>(call).is_some();
                    answer_stopped(world, call, &why);
                    if !answered && world.get::<Settled>(call).is_none() {
                        stop_running(world, call, Some(reason));
                    }
                });
            }
        }
    }
}

/// Takes each [`TurnCall`] settled this pass and not superseded, in
/// [`Stage::Commit`], its streamed [`Partial`] gone: rig-core's
/// turn-failure rule decides first, and a failed reply is not appended
/// and runs none of its tool calls; a reply without tool calls is the
/// turn's answer, unless
/// messages sent meanwhile carry it on; otherwise its tool calls are
/// spawned, all at once, and become the turn's [`Turn::reply`]. A failure
/// fails the turn as its verdict says and gives the user's message back.
/// Each end is a [`TurnOutcome`] proposed on the turn, unless it has one: a
/// failed or stopped turn takes in a reply that still came, its tool calls
/// not run, and goes no further.
pub(crate) fn commit_turn_calls(
    calls: Query<
        (
            Entity,
            &Effect,
            Option<&Outcome>,
            Option<&RetryVerdict>,
            &CallOf,
            Has<SupersededBy>,
        ),
        (With<TurnCall>, Added<Settled>),
    >,
    mut turns: Query<(&TurnOf, &mut Recovery, &mut Turn, Option<&TurnOutcome>)>,
    mut agents: Query<Answered>,
    inboxes: Inboxes,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    let mut continued: HashSet<Entity> = HashSet::new();
    for (call, effect, outcome, verdict, &CallOf(turn), superseded) in &calls {
        // What it streamed is in the conversation now, or never goes there.
        commands.entity(call).try_remove::<(Partial, Feed)>();
        let Some(Outcome(outcome)) = outcome.filter(|_| !superseded) else {
            continue;
        };
        let Ok((&TurnOf(agent), mut recovery, mut state, ending)) = turns.get_mut(turn) else {
            continue;
        };
        let Ok(mut answered) = agents.get_mut(agent) else {
            continue;
        };
        let failed = ending.and_then(TurnOutcome::stops);
        let report = match outcome {
            Ok(effect::Answered::Completion(response)) => {
                recovery.retries = 0;
                let can_continue = failed.is_none() && !continued.contains(&turn);
                let next = commit_reply(
                    (agent, turn),
                    response,
                    &mut answered,
                    (&inboxes, &mut commands),
                    &mut notices,
                    can_continue,
                );
                match (next, failed) {
                    (Next::Answered(answer), _) => {
                        if ending.is_none() && !continued.contains(&turn) {
                            let answer = TurnOutcome::Answered(answer);
                            commands.entity(turn).try_insert(answer);
                        }
                    }
                    (Next::Failed(why), _) => {
                        fail(&mut commands, turn, TurnFailure::final_failure(why));
                    }
                    (Next::Call, None) => {
                        continued.insert(turn);
                        spawn_turn_call(&mut commands, turn, agent);
                    }
                    (Next::Run(asked, calls), None) => {
                        state.reply = Some(effect.id());
                        let reply = (effect.id(), asked);
                        spawn_reply(&mut commands, (agent, turn), calls, reply, response);
                    }
                    (Next::Run(_, calls), Some(why)) => {
                        let results = close_pending_with(&calls, &format!("not run: {why}"));
                        commit_results(&mut answered.conversation, results);
                    }
                    (Next::Call, Some(_)) => {}
                }
                continue;
            }
            _ if failed.is_some() => continue,
            Ok(other) => CompletionRequest::mismatch(other),
            Err(report) => report.clone(),
        };
        // The verdict says what failed; a call refused before it was sent
        // has none, so its report does.
        let verdict = verdict.map(|verdict| &verdict.0);
        let why = match verdict {
            None => report.message.clone(),
            Some(Verdict::GaveUp(why)) => {
                format!("The model call failed: {report}. Not retrying: {why}")
            }
            Some(Verdict::Overflow) => {
                format!("The conversation does not fit the model's context window: {report}")
            }
            Some(Verdict::Retry(_) | Verdict::Final) => format!("The model call failed: {report}"),
        };
        fail(&mut commands, turn, TurnFailure::from_report(why, &report));
    }
}

/// What a turn does after a reply.
enum Next {
    /// It would end with its answer, as proposed.
    Answered(Message),
    /// The kernel would fail it, for its reason.
    Failed(String),
    /// It calls the model again, with the messages sent meanwhile.
    Call,
    /// It runs the tool calls of the reply, the entry it names.
    Run(MessageId, Vec<ToolCall>),
}

/// Appends `response`, the reply to `agent`, and says what its turn does
/// next.
fn commit_reply(
    (agent, turn): (Entity, Entity),
    response: &CompletionResponse,
    answered: &mut AnsweredItem,
    (inboxes, commands): (&Inboxes, &mut Commands),
    notices: &mut MessageWriter<Notice>,
    can_continue: bool,
) -> Next {
    let tool_calls: Vec<ToolCall> = response.tool_calls().cloned().collect();
    let failure = turn_failure(
        &response.choice,
        Some(&response.stop()),
        response.finish_reason().as_ref(),
    );
    // A failed reply stays out of the conversation, as the message it
    // failed to answer goes out of it.
    if let Some(failure) = failure {
        return Next::Failed(failure);
    }
    let reply = response.message().map(|message| {
        let through = answered.conversation.push(message);
        // A reply that reports no context, or none at all, keeps the last measure.
        if response
            .usage
            .context_tokens()
            .is_some_and(|tokens| tokens > 0)
        {
            let usage = response.usage;
            *answered.last = LastUsage(Some(Anchor { usage, through }));
            commands.entity(agent).remove::<ContextStale>();
        }
        through
    });
    if let Some(reply) = reply.filter(|_| !tool_calls.is_empty()) {
        return Next::Run(reply, tool_calls);
    }
    // What was sent meanwhile carries the turn on. Inform messages go along
    // but carry nothing on. A turn already failing, stopping, or continuing
    // takes no more.
    if can_continue && let Some(next) = carry_on(inboxes.of(agent)) {
        let connection = answered.connection;
        let conversation = &mut *answered.conversation;
        let into = (Some(turn), commands);
        deliver(agent, connection, next, conversation, notices, into);
        return Next::Call;
    }
    match answered
        .conversation
        .messages()
        .last()
        .map(|message| &**message)
    {
        Some(answer @ Message::Assistant(_)) => Next::Answered(answer.clone()),
        _ => Next::Failed("the model ended the turn without a message".to_owned()),
    }
}

/// An agent as its model's reply finds it.
#[derive(QueryData)]
#[query_data(mutable)]
pub(crate) struct Answered {
    conversation: &'static mut Conversation,
    connection: Option<&'static Connection>,
    last: &'static mut LastUsage,
}

/// Spawns a call of `turn`, for `agent`, for each of `calls`, in order,
/// asked for by the model call `reply`, whose reply is the entry `asked`:
/// each call is [`InReply`] at its place. Every call exists before any is
/// gated. A call `response` [cut off](CompletionResponse::cut_off_calls)
/// is answered as such, never run, so the model sends less rather than the
/// same call again.
pub(crate) fn spawn_reply(
    commands: &mut Commands,
    (agent, turn): (Entity, Entity),
    calls: Vec<ToolCall>,
    (reply, asked): (EffectId, MessageId),
    response: &CompletionResponse,
) {
    let cut_off: Vec<_> = response.cut_off_calls().collect();
    for (index, call) in (0..).zip(calls) {
        let refused = cut_off.iter().find(|cut| cut.id == call.id).map(|cut| {
            let name = cut.function.name.as_str();
            let why = feedback::output_limit_feedback(name, &cut.function.raw_arguments());
            Outcome(Err(ErrorReport::new(
                ErrorKind::Tool(ToolErrorKind::InvalidArgs),
                why,
            )))
        });
        let mut call = commands.spawn((
            ToolRequest { call },
            InReply::new(CallRef {
                reply: asked,
                index,
            }),
            Effect::with_parent_id(Some(reply)),
            CallOf(turn),
            ForAgent(agent),
        ));
        if let Some(refused) = refused {
            call.insert(refused);
        }
    }
}

/// A call of a model's reply, as the stages find it.
#[derive(QueryData)]
pub(crate) struct ReplyCall {
    effect: &'static Effect,
    request: &'static ToolRequest,
    in_reply: Option<&'static InReply>,
    outcome: Option<&'static Outcome>,
    if_stopped: Option<&'static IfStopped>,
    published: Option<&'static Published>,
    kept: Option<&'static KeptFacts>,
    successor: Option<&'static SupersededBy>,
    footprint: Option<&'static Footprint>,
    decision: &'static Decision,
    interrupted: Option<&'static Interrupted>,
    admitted: Has<Admitted>,
    held: Has<Holds>,
    restored: Has<Restored>,
    settled: Has<Settled>,
    started: Has<Started>,
    waiting: Has<Waiting>,
    entity: Entity,
}

/// One slot of a model's reply: the original slot's position ([`InReply`])
/// and [`ToolRequest`], paired with the resolved active call item after
/// following [`SupersededBy`].
struct ReplySlot<'a> {
    at: InReply,
    asked: &'a ToolRequest,
    call: ReplyCallItem<'a, 'a>,
}

impl ReplyCallItem<'_, '_> {
    /// What the call published, as a conversation keeps it
    /// ([`ToolResultContext::kept`](rig_core::tool::ToolResultContext::kept)),
    /// or, restored, as its mark kept it.
    fn facts(&self) -> Option<rig_core::tool::ToolResultContext> {
        let published = self.published.map(Published::kept);
        published.or_else(|| self.kept.map(|kept| kept.0.clone()))
    }
}

/// The calls of the reply `reply` among `calls`, in the reply's order:
/// for each call the model asked for ([`InReply`]), the original slot's
/// position and [`ToolRequest`] paired with the last effect that superseded it.
fn reply_calls<'a>(
    reply: EffectId,
    calls: &Calls,
    replies: &'a Query<ReplyCall>,
) -> Vec<ReplySlot<'a>> {
    let mut slots: Vec<ReplySlot<'a>> = Vec::new();
    let mut seen: Vec<InReply> = Vec::new();
    for call in calls.iter() {
        let Ok(mut call) = replies.get(call) else {
            continue;
        };
        // A successor keeps the place of the call it supersedes.
        let Some(&at) = call.in_reply.filter(|at| !seen.contains(*at)) else {
            continue;
        };
        if call.effect.parent != Some(reply) {
            continue;
        }
        seen.push(at);
        let asked = call.request;
        for _ in 0..calls.len() {
            match call
                .successor
                .and_then(|by| replies.get(by.successor()).ok())
            {
                Some(successor) => call = successor,
                None => break,
            }
        }
        slots.push(ReplySlot { at, asked, call });
    }
    slots
}

/// Whether `entity` is an active call of `reply` (following [`SupersededBy`])
/// among `calls`.
pub(crate) fn is_reply_call(
    entity: Entity,
    reply: EffectId,
    calls: &Calls,
    replies: &Query<ReplyCall>,
) -> bool {
    reply_calls(reply, calls, replies)
        .into_iter()
        .any(|slot| slot.call.entity == entity)
}

/// Why an unstarted tool call is skipped when a user steering message arrives.
const STEERED_SKIP: &str = "Skipped because a steering message arrived before this call started.";

/// Marks each call of a running reply [`Waiting`] while an earlier call
/// whose [`Footprint`] conflicts with its own is not settled, and takes
/// the mark off once none is, when [`Stage::Gate`](super::stage::Stage::Gate)
/// opens. A held call holds back the calls after it that conflict with it;
/// a refused one, once it settled, does not. A call not yet admitted may
/// change anything.
pub(crate) fn wait_in_order(
    turns: Query<(&Turn, &Calls)>,
    replies: Query<ReplyCall>,
    mut commands: Commands,
) {
    let anything = Touches::default();
    for (state, calls) in &turns {
        let Some(reply) = state.reply else {
            continue;
        };
        let mut earlier: Vec<&Touches> = Vec::new();
        let mut seen: Vec<Entity> = Vec::new();
        for slot in reply_calls(reply, calls, &replies) {
            let call = slot.call;
            if seen.contains(&call.entity) {
                continue;
            }
            seen.push(call.entity);
            let footprint = call.footprint.map_or(&anything, |footprint| &footprint.0);
            let waits = footprint.must_wait(earlier.iter().copied());
            let open = !call.started && call.outcome.is_none() && !call.settled;
            if open && waits != call.waiting {
                let mut entity = commands.entity(call.entity);
                match waits {
                    true => entity.try_insert(Waiting),
                    false => entity.try_remove::<Waiting>(),
                };
            }
            if !call.settled {
                earlier.push(footprint);
            }
        }
    }
}

/// Skips each unstarted, undecided, unheld tool call of a turn's running
/// reply when its agent has an accepted user steering message waiting in
/// its inbox, in [`GateSystems::Fallback`](super::stage::GateSystems::Fallback).
/// Calls [`Waiting`] on an earlier conflicting call are included so they
/// never start once the running call finishes; already-started calls keep
/// running.
pub(crate) fn skip_steered(
    turns: Query<(&TurnOf, &Turn, &Calls, Option<&TurnOutcome>)>,
    mut calls: ParamSet<(
        Query<ReplyCall>,
        Query<&mut Decision, (With<ToolRequest>, Without<Incoming>)>,
    )>,
    inboxes: Inboxes,
) {
    let mut to_skip = Vec::new();
    {
        let replies = calls.p0();
        for (&TurnOf(agent), state, of, ending) in &turns {
            let Some(reply) = state.reply else {
                continue;
            };
            if ending.is_some_and(TurnOutcome::is_stopping) || !inboxes.user_steering(agent) {
                continue;
            }
            let mut seen: Vec<Entity> = Vec::new();
            for slot in reply_calls(reply, of, &replies) {
                let call = slot.call;
                if seen.contains(&call.entity) {
                    continue;
                }
                seen.push(call.entity);
                let open = call.admitted
                    && !call.started
                    && call.outcome.is_none()
                    && !call.settled
                    && !call.held
                    && call.interrupted.is_none()
                    && !call.decision.is_decided();
                if open {
                    to_skip.push(call.entity);
                }
            }
        }
    }
    let mut decisions = calls.p1();
    for entity in to_skip {
        if let Ok(mut decision) = decisions.get_mut(entity) {
            decision.decide(
                Decider::plugin("rig-ecs"),
                ToolResult::skipped(STEERED_SKIP),
            );
        }
    }
}

/// Once every call of a turn's running reply settled, appends their
/// results in call order and spawns the turn's next [`TurnCall`], unless
/// the turn is failed or stopped, in [`Stage::Commit`], after the kernel
/// settled that pass's effects. Until then, the mark of each call that
/// settled says its result, for a restart.
pub(crate) fn commit_replies(
    mut turns: Query<(Entity, &TurnOf, &mut Turn, &Calls, Option<&TurnOutcome>)>,
    replies: Query<ReplyCall>,
    mut agents: Query<&mut Conversation>,
    mut commands: Commands,
) {
    for (turn, &TurnOf(agent), mut state, calls, ending) in &mut turns {
        let Some(reply) = state.reply else {
            continue;
        };
        let calls = reply_calls(reply, calls, &replies);
        let Ok(mut conversation) = agents.get_mut(agent) else {
            continue;
        };
        if calls.iter().any(|slot| !slot.call.settled) {
            for slot in calls.iter().filter(|slot| slot.call.settled) {
                if let Some(outcome) = slot.call.outcome {
                    let result = outcome.tool_result();
                    let facts = || slot.call.facts().unwrap_or_default();
                    let call = (&slot.asked.call.id, slot.at.at());
                    mark_settled(&mut conversation, call, &result, facts);
                }
            }
            continue;
        }
        state.reply = None;
        let unanswered = Outcome::from(ToolResult::failed(ToolExecutionError::other(
            "the call had no result",
        )));
        if let Some(results) = reply_results(calls, |_| Some(unanswered.clone()), None) {
            commit_results(&mut conversation, results);
        }
        if !ending.is_some_and(TurnOutcome::is_stopping) {
            spawn_turn_call(&mut commands, turn, agent);
        }
    }
}

/// Ends each turn whose [`TurnOutcome`] nothing holds and whose calls all
/// settled, in [`Stage::Commit`], before this pass's proposals are made, so
/// Review sees each proposal first: a failed turn, whoever failed it,
/// gives the user's unanswered messages back ([`take_unanswered`]) and
/// shows its error, a message left unanswered is halted, the turn is no
/// longer [`TurnOf`] its agent, and it is [`Settled`].
/// An `Answered` turn waits while a message that would carry it on is on
/// its way to its agent, and any turn waits a pass for a model call that
/// settled in this one, so [`commit_turn_calls`] takes in a reply that came
/// as a plugin failed the turn. Not when a Review system failed.
pub(crate) fn end_turns(
    turns: Query<(Entity, &TurnOf, &TurnOutcome, Option<&Calls>), Without<Holds>>,
    open: Query<(), (With<Effect>, Without<Settled>)>,
    arrived: Query<(), (With<TurnCall>, Added<Settled>)>,
    mut agents: Query<(&AgentId, &mut Conversation)>,
    inboxes: Inboxes,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    for (turn, &TurnOf(agent), outcome, calls) in &turns {
        let Ok((id, mut conversation)) = agents.get_mut(agent) else {
            continue;
        };
        if let TurnOutcome::Answered(_) = outcome
            && inboxes.coming(agent)
        {
            continue;
        }
        let waiting = |call| open.contains(call) || arrived.contains(call);
        if calls.is_some_and(|calls| calls.iter().any(waiting)) {
            continue;
        }
        if let TurnOutcome::Failed(failure) = outcome {
            if !failure.keeps_prompt() {
                let taken = take_unanswered(&mut conversation);
                notices.write(Notice::error(agent, failure_notice(failure.why())));
                match taken {
                    Some(texts) if !texts.is_empty() => {
                        commands.entity(agent).try_insert(Unanswered(texts));
                    }
                    taken => {
                        notices.write(Notice::info(agent, way_on(taken.is_some())));
                    }
                }
            }
            conversation.halt(Halt::Kept);
        }
        let end = turn_end(outcome, &conversation);
        conversation.end_turn(end);
        let how = match outcome {
            TurnOutcome::Answered(_) => "answered",
            TurnOutcome::Failed(_) => "failed",
            TurnOutcome::Stopped(_) => "stopped",
        };
        info!(agent = %id.0, "turn ended: {how}");
        commands
            .entity(turn)
            .try_remove::<TurnOf>()
            .try_insert(Settled);
    }
}

/// Takes the [`TurnOutcome`] off each turn whose [`TurnCall`] was admitted
/// this pass, in [`Stage::Admit`]: calling the model again carries the turn
/// on, whatever was proposed or decided.
pub(crate) fn carry_on_called(
    called: Query<&CallOf, (With<TurnCall>, Added<Admitted>)>,
    ending: Query<Option<&Holds>, With<TurnOutcome>>,
    mut commands: Commands,
) {
    for &CallOf(turn) in &called {
        if let Ok(holds) = ending.get(turn) {
            take_outcome(&mut commands, turn, holds);
        }
    }
}

/// Takes the outcome off `turn`, which carries on, and with it the `holds`
/// on that outcome: they were about an end that no longer comes.
pub(crate) fn take_outcome(commands: &mut Commands, turn: Entity, holds: Option<&Holds>) {
    commands.entity(turn).try_remove::<TurnOutcome>();
    release(commands, holds);
}

/// Whether `entity` is a directly spawned tool call of its turn's active reply.
fn is_reply_root(world: &World, entity: Entity) -> bool {
    let reply = world
        .get::<CallOf>(entity)
        .and_then(|of| world.get::<Turn>(of.0))
        .and_then(|turn| turn.reply);
    let parent = world.get::<Effect>(entity).and_then(|effect| effect.parent);
    reply.is_some() && parent == reply && world.get::<ToolRequest>(entity).is_some()
}

/// Whether the settled effect `entity` stays past its frame: a call of a
/// reply whose other calls still run, or a successor that superseded one,
/// which keeps its result for them.
pub(crate) fn keeps_settled(world: &World, entity: Entity) -> bool {
    if world.get::<ToolRequest>(entity).is_none() {
        return false;
    }
    if is_reply_root(world, entity) {
        return true;
    }
    let Some(supersedes) = world.get::<Supersedes>(entity) else {
        return false;
    };
    let mut stack: Vec<Entity> = supersedes.iter().collect();
    let mut seen: Vec<Entity> = vec![entity];
    while let Some(prev) = stack.pop() {
        if seen.contains(&prev) {
            continue;
        }
        seen.push(prev);
        if is_reply_root(world, prev) {
            return true;
        }
        if let Some(earlier) = world.get::<Supersedes>(prev) {
            stack.extend(earlier.iter());
        }
    }
    false
}
