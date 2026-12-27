//! The turn loop. A user message spawns a turn entity, [`TurnOf`] its
//! agent; its model and tool calls are effect entities [`CallOf`] the turn.
//!
//! The turn's own model call is a [`TurnCall`]: the kernel builds its
//! [`ModelRequest`] from the agent when it is admitted, plugins edit it in
//! Prepare, and Start fits it to its model and sends it. The reply's tool
//! calls are [`ToolRequest`] effects that run side by side unless their
//! [`Footprint`]s conflict ([`Waiting`]); once all settled, their results go
//! back in call order and the next `TurnCall` is spawned. A reply waits for
//! its calls until a steer other than a [`BackgroundResult`] arrives. A call
//! unfinished then is [`Detached`], answered with a receipt, and its result
//! reaches its agent as a message when it settles. The kernel keeps no
//! clock; [`NudgePlugin`](crate::nudge::NudgePlugin) is one.
//!
//! A failed call gets the [`RetryPolicy`]'s [`RetryVerdict`] in Arrive,
//! which Review may edit or act on; Commit then backs off ([`Backoff`]) and
//! retries, or ends the turn, and a call refused before it was sent ends
//! it: the user's unanswered message goes back to the views. Every end is
//! a [`TurnOutcome`] proposed on the turn; [`StopTurn`] ends it at once.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, UNIX_EPOCH};

use async_channel::{Receiver, Sender};
use bevy_ecs::entity::EntityHashSet;
use bevy_ecs::lifecycle::HookContext;
use bevy_ecs::prelude::*;
use bevy_ecs::query::{QueryData, QueryFilter};
use bevy_ecs::system::SystemParam;
use bevy_ecs::world::DeferredWorld;
use bevy_log::{info, warn};
use bevy_reflect::prelude::*;
use bevy_tasks::{IoTaskPool, TaskPool};
use bevy_time::DelayedCommandsExt;
use futures::StreamExt;
use rig_core::completion::message::{turn_delivered_no_answer, turn_failure};
use rig_core::completion::{
    self, CompletionRequest, CompletionResponse, GenerationOptions, Message, UnsupportedOption,
    Usage,
};
use rig_core::conversation::pairing::close_pending_with;
use rig_core::conversation::{
    Author, AuthorKind, CallRef, Entry, Halt, MessageId, StopCause, TurnEnd, is_attachment_text,
};
use rig_core::effect::{self, EffectId, EffectKind, Family};
use rig_core::error::{ErrorKind, ErrorReport};
use rig_core::message::{
    AssistantContent, AssistantMessage, CallId, StopReason, ToolResultContent, UserContent,
};
use rig_core::now_ms;
use rig_core::serve::{Reply, stream_truncated};
use rig_core::streaming::{Item, Part, Relayed, StreamEvent};
use rig_core::tool::ToolOutput;
use rig_core::tool::{
    CancelReason, ToolErrorKind, ToolExecutionError, ToolResult, ToolResultContext, Touches,
    feedback,
};
use rig_memory::Anchor;
use web_time::Instant;

use super::agent::{
    ActiveTurn, Agent, AgentId, CacheKey, CallOf, Calls, ContextStale, Conversation, EffectParent,
    LastUsage, Notice, Partial, Spawned, SpawnedBy, Stop, StopReached, StopScope, StopTurn,
    SystemPrompt, ToolAccess, Turn, TurnFailure, TurnOf, TurnOutcome,
};
use super::calls::CallRecord;
use super::inbox::{
    Attachment, DeliveryMode, Inboxes, Incoming, MessagePart, Unanswered, deliver, keep_on_the_way,
};
use super::limit::Overdue;
use super::model::{CacheSetting, Connection, ReasoningSetting};
use super::prompt::{self, PromptSection, SectionOf};
use super::requests::Requests;
use super::restore::{CarryOn, Interrupted, KeptFacts, Restored};
use super::retry::{RetryPolicy, Verdict};
use super::session_log::{SessionLog, save_conversation};
#[cfg(doc)]
use super::stage::Stage;
use super::stage::{
    Admitted, CallCancel, Decision, Effect, ForAgent, HoldOf, Holds, IfStopped, Outcome, Published,
    ReadyToSettle, ReplyWait, Settled, Started, SupersededBy, Supersedes, Waiting, apply_decision,
    cancel, release, stop_running,
};
use super::tasks::{Draining, Late, Leaving, Running, Wake, arrived};
use super::tools::{
    FinishesAfterStop, Footprint, Keyed, OriginalCall, ResultFilter, ToolDef, ToolRequest, offered,
};

mod background;
#[cfg(test)]
mod tests;

pub use background::BackgroundWork;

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
#[require(Effect, Written)]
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
/// supersedes ([`SupersededBy`]), such as a retry or model fallback: its
/// request is built anew and goes to an explicit [`Connection`] placed on the
/// call, else the connection the superseded call's request named, else its
/// agent's model. Routing plugins in
/// [`PrepareSystems::Edit`](super::stage::PrepareSystems::Edit) (such as
/// feature-flag selectors) should filter `Without<Supersedes>` so they do not
/// overwrite a fallback call's chosen connection. Without [`Rebuilt`], a
/// successor's request names its agent's model.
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
#[require(Written)]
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

/// The next model call of `turn`, for `agent`.
pub(crate) fn turn_call(turn: Entity, agent: Entity) -> impl Bundle {
    (TurnCall, CallOf(turn), ForAgent(agent))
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
        .try_insert_if_new(TurnOutcome::Failed(failure));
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
        let mut results = Vec::new();
        let mut text = Vec::new();
        for item in content {
            match item {
                UserContent::ToolResult(_) if is_owed(item) => results.push(item.clone()),
                UserContent::ToolResult(_) => {}
                UserContent::Text(t) if holds_owed && is_output_notes(&t.text) => {
                    results.push(item.clone());
                }
                _ => {
                    taken = true;
                    if let UserContent::Text(t) = item
                        && !is_attachment_text(&t.text)
                    {
                        text.push(t.text.as_str());
                    }
                }
            }
        }
        changed |= results.len() < content.len();
        if !results.is_empty()
            && let Some(mut entry) = conversation.entry(entry.index)
        {
            entry.message = Arc::new(Message::User { content: results });
            kept.push(entry);
        }
        if !text.is_empty() && entry.is_users_own() {
            texts.push(text.join("\n\n"));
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
            && let Some(next) = inboxes.carry_on(root)
        {
            let (turn, connection) = (active.turn(), connections.get(root).ok());
            let into = (Some(turn), &mut stopper.commands);
            let notices = &mut stopper.notices;
            deliver(root, connection, next, &mut conversation, notices, into);
            stopper.commands.spawn(turn_call(turn, root));
        } else if stopper.stop(root, cause.clone(), true) {
            // A plugin ending one turn alone stops no agent: nothing to tell.
            stopper.flush();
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
        .filter(|(_, d)| d.late().is_none() && d.agent().is_some_and(of_reached))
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
            idle: !stopper.detached.iter().any(|(_, call)| call.agent == agent)
                && !stopper
                    .reports
                    .iter()
                    .any(|(_, report)| report.agent() == agent),
        });
    }
    let agents = reached.iter().map(|&(agent, _)| agent);
    for requests in requests.iter_many(agents).flatten() {
        requests.end(&mut stopper.commands);
    }
    // Even if logging pauses or stops, turns stop and changes stay gated.
    if stopped {
        stopper.flush();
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
    replies: Query<'w, 's, ReplyCall, With<Decision>>,
    decisions: Query<'w, 's, &'static Decision>,
    detached: Query<'w, 's, (Entity, &'static Detached), Without<Settled>>,
    reports:
        Query<'w, 's, (Entity, &'static BackgroundResult), (Without<Outcome>, Without<Settled>)>,
    partials:
        Query<'w, 's, &'static Partial, (With<TurnCall>, Without<Settled>, Without<SupersededBy>)>,
    commands: Commands<'w, 's>,
    notices: MessageWriter<'w, Notice>,
}

impl Stopper<'_, '_> {
    /// Stops each of `agents`' running turn for `cause`, for its agent
    /// only, not those below, as [`stop`](Self::stop) does, and writes the
    /// log once. No [`StopReached`] is sent.
    pub(crate) fn stop_each(
        &mut self,
        agents: impl IntoIterator<Item = Entity>,
        cause: &StopCause,
    ) {
        let mut stopped = false;
        for agent in agents {
            stopped |= self.stop(agent, cause.clone(), false);
        }
        if stopped {
            self.flush();
        }
    }

    /// Flushes the session log after queued stop commits apply.
    pub(crate) fn flush(&mut self) {
        self.commands.queue(|world: &mut World| {
            if let Some(log) = world.get_resource::<SessionLog>() {
                let _ = log.flush();
            }
        });
    }

    /// Stops `agent`'s running turn, for `cause`; whether it had one. What
    /// a streaming reply had sent ([`Partial::stopped`]) is kept as the
    /// model's message, aborted, so the model reads its text as no answer
    /// and none of its tool calls runs, and the user's request is halted:
    /// [`Halt::Kept`] for a plugin's stop, else [`Halt::Stopped`], unless
    /// its call was superseded. The turn is claimed synchronously, then one
    /// exclusive command inserts [`TurnOutcome::Stopped`], answers unsettled
    /// calls ([`answer_stopped`]) so observers can replace outcomes or
    /// decisions, freezes every unsettled tool call's live [`Outcome`] once
    /// through [`ResultFilter`], commits and saves the conversation from
    /// that single frozen outcome, notifies views (unless exiting), cancels
    /// every call, and settles the turn. A claimed or ended turn is not
    /// stopped again while its stop command waits in commands.
    pub(crate) fn stop(&mut self, agent: Entity, cause: StopCause, alone: bool) -> bool {
        // A stop that is not of the turn alone ends what the agent left
        // running too, turn or no turn.
        if !alone {
            for (message, report) in &self.reports {
                if report.agent() == agent {
                    self.commands
                        .entity(message)
                        .queue_silenced(|mut entity: EntityWorldMut| {
                            if let Some(mut incoming) = entity.get_mut::<Incoming>() {
                                incoming.mode = DeliveryMode::Inform;
                            }
                        });
                }
            }
        }
        let left: Vec<Entity> = self
            .detached
            .iter()
            .filter(|&(_, detached)| detached.agent == agent)
            .map(|(call, _)| call)
            .collect();
        if !left.is_empty() && !alone {
            let cause = cause.clone();
            self.commands
                .queue(move |world: &mut World| stop_detached(world, left, &cause));
        }
        let Ok((id, conversation, active)) = self.agents.get(agent) else {
            return false;
        };
        if conversation
            .turns()
            .next_back()
            .is_some_and(|(_, record)| record.end.is_some())
        {
            return false;
        }
        let turn = active.turn();
        let (reply, calls) = match self.turns.get_mut(turn) {
            Ok((state, _)) if state.stopping => return false,
            Ok((mut state, calls)) => {
                state.stopping = true;
                (state.reply.take(), calls)
            }
            Err(_) => (None, None),
        };
        let id = id.clone();
        let why = cause.to_string();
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
        let content: Vec<AssistantContent> = self
            .partials
            .iter_many(of_turn())
            .flatten()
            .flat_map(Partial::stopped)
            .filter(|item| !matches!(item, AssistantContent::ToolCall(call) if started.contains(&&call.id)))
            .collect();
        let mut cut = Vec::new();
        let mut slots = Vec::new();
        let mut stopping: Vec<Entity> = of_turn().collect();
        if let Some((reply, calls)) = reply.zip(calls) {
            for slot in reply_slots(reply, calls, &self.replies) {
                let call = slot.call;
                // Neither a gate decision nor a restored result was cut short.
                if call.outcome.is_none()
                    && !self
                        .decisions
                        .get(call.entity)
                        .is_ok_and(Decision::is_decided)
                    && !matches!(call.interrupted, Some(Interrupted::Settled(_)))
                {
                    cut.push(slot.original.at);
                }
                slots.push((slot.original.clone(), slot.asked.clone(), call.entity));
                if !stopping.contains(&call.entity) {
                    stopping.push(call.entity);
                }
            }
        }
        let reason = CancelReason::from(cause.clone());
        self.commands.queue(move |world: &mut World| {
            // 1. Mark the turn stopped first so observers see why their turn
            //    ended, then answer every unsettled call of the turn.
            if let Ok(mut turn) = world.get_entity_mut(turn) {
                turn.insert(TurnOutcome::Stopped(Stop {
                    cause: cause.clone(),
                    alone,
                }));
            }
            for &call in &stopping {
                answer_stopped(world, call, &why);
            }
            // 2. Freeze outcomes after all stop-time observers have run.
            review_stopped(world, &stopping);
            // 3. Project that single frozen Outcome into the conversation,
            //    save it, and notify views before calls settle.
            let results =
                tool_results_entry(slots.iter().map(|&(ref original, ref asked, entity)| {
                    let kept = facts(world.get(entity), world.get(entity));
                    let outcome = world.get::<Outcome>(entity).map(Cow::Borrowed);
                    (original, asked, kept, outcome)
                }));
            let log = world.get_resource::<SessionLog>().cloned();
            let mut agents = world.query::<(&mut Conversation, &mut CallRecord)>();
            if let Ok((mut conversation, mut record)) = agents.get_mut(world, agent) {
                if let Some(results) = results {
                    record.answer(&mut conversation, results);
                }
                // The streamed calls are kept never run: an aborted reply
                // owes no results, and the stop's record names them.
                if !content.is_empty() {
                    let aborted =
                        AssistantMessage::aborted(None, content, format!("stopped: {why}"));
                    let reply = conversation.push(Message::Assistant(aborted));
                    if let Some(Message::Assistant(aborted)) =
                        conversation.messages().last().map(Arc::as_ref)
                    {
                        cut.extend(CallRef::calls(reply, aborted).map(|(at, _)| at));
                    }
                }
                conversation.halt(match cause {
                    StopCause::Plugin { .. } => Halt::Kept,
                    _ => Halt::Stopped,
                });
                // The stop is drawn under the turn's last entry; a turn
                // that has none, stopped before it added or answered
                // anything, has no place. Ids only grow, so this holds
                // after an edit, such as a compaction, moved what the
                // turn began at.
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
                if let Some(log) = log {
                    let saved = save_conversation(&log, agent, &id, &mut conversation);
                    world.write_message_batch(saved);
                }
            }
            // A plugin says why it stopped a turn itself.
            let said = match cause {
                _ if world.contains_resource::<Exiting>() => None,
                StopCause::User => Some("Stopped."),
                StopCause::Restarted => {
                    Some("Stopped the turn left unfinished when the session ended.")
                }
                StopCause::Exit(_) | StopCause::Plugin { .. } => None,
            };
            if let Some(said) = said {
                world.write_message(Notice::info(agent, said));
            }
            // 4. Cancel and settle every call, then end the turn entity.
            for call in stopping {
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

/// Review stopped tools before either the reply or a background message
/// can publish them. A later tick preserves the raw answers in the record.
fn review_stopped(world: &mut World, calls: &[Entity]) {
    let Some(filter) = world.get_resource::<ResultFilter>() else {
        return;
    };
    let mut changes = Vec::new();
    for &call in calls {
        if let Ok(entity) = world.get_entity(call)
            && entity.contains::<Effect>()
            && entity.contains::<ToolRequest>()
            && !entity.contains::<Settled>()
            && !entity.contains::<SupersededBy>()
            && let Some(reviewed) = entity.get::<Outcome>().and_then(|raw| (filter.0)(raw))
        {
            changes.push((call, reviewed));
        }
    }
    if !changes.is_empty() {
        world.increment_change_tick();
        for (call, reviewed) in changes {
            if let Some(mut outcome) = world.get_mut::<Outcome>(call) {
                *outcome = reviewed;
            }
        }
    }
}

/// Answers an unsettled call with its stop override, gate decision, restored
/// result, or cancellation, in that order. A superseded call gets no answer.
fn answer_stopped(world: &mut World, call: Entity, why: &str) {
    let Ok(mut entity) = world.get_entity_mut(call) else {
        return;
    };
    if !entity.contains::<Effect>()
        || entity.contains::<Settled>()
        || entity.contains::<Outcome>()
        || entity.contains::<SupersededBy>()
    {
        return;
    }
    let answer = if let Some(IfStopped(outcome)) = entity.get() {
        outcome.clone()
    } else if entity.get::<Decision>().is_some_and(Decision::is_decided) {
        return apply_decision(entity);
    } else if let Some(Interrupted::Settled(result)) = entity.get() {
        result.clone().into()
    } else {
        let said = if entity.contains::<ToolRequest>() {
            // A start mark may be for a writer that replaced the restored request.
            let footprint = entity
                .get::<Footprint>()
                .filter(|_| !entity.contains::<Interrupted>());
            // Reads have no start mark, so even an unmarked restored read may have run.
            let ran = entity.contains::<Started>()
                || entity.contains::<Interrupted>()
                || (entity.contains::<Restored>() && footprint.is_some_and(|f| f.0.reads_only()));
            not_finished_text(why, ran, footprint)
        } else {
            why.to_owned()
        };
        Outcome(Err(ErrorReport::new(ErrorKind::Cancelled, said)))
    };
    entity.insert(answer);
}

/// What a tool call that did not finish, for `why`, the model reads
/// ([`feedback::not_finished`]); a call with no [`Footprint`] yet may
/// change anything.
fn not_finished_text(why: &str, started: bool, footprint: Option<&Footprint>) -> String {
    let touches = footprint.map(|footprint| &footprint.0);
    feedback::not_finished(why, started, touches.unwrap_or(&Touches::default()))
}

/// The result of a tool call that did not finish, for `why`
/// ([`not_finished_text`]).
pub(crate) fn not_finished(why: &str, started: bool, footprint: Option<&Footprint>) -> ToolResult {
    let text = not_finished_text(why, started, footprint);
    ToolResult::failed(ToolExecutionError::new(ToolErrorKind::Cancelled, text))
}

/// Borrow the result so projecting a large attachment only copies its data once.
fn tool_result(outcome: &Outcome) -> Cow<'_, ToolResult> {
    match &outcome.0 {
        Ok(effect::Answered::ToolResult { result }) => Cow::Borrowed(result),
        _ => Cow::Owned(outcome.tool_result()),
    }
}

/// Builds the tool-results conversation entry for `slots` with what each call
/// published. `None` when that leaves no result.
fn tool_results_entry<'a, 'o>(
    slots: impl IntoIterator<
        Item = (
            &'a OriginalCall,
            &'a ToolRequest,
            Option<ToolResultContext>,
            Option<Cow<'o, Outcome>>,
        ),
    >,
) -> Option<Entry> {
    let mut facts = Vec::new();
    let mut results = Vec::new();
    for (original, asked, published, result) in slots {
        if let Some(published) = published.filter(|facts| !facts.is_empty()) {
            facts.push((original.id.clone(), published.with_at(original.at)));
        }
        if let Some(outcome) = result {
            let mut answer = asked.call.answer(&tool_result(&outcome));
            if answer.call != original.id {
                answer.call.clone_from(&original.id);
            }
            results.push(answer);
        }
    }
    (!results.is_empty())
        .then(|| Entry::new(Message::tool_results(results)).with_facts(facts.into_iter().collect()))
}

/// Project each winner exactly once per original slot, retaining its facts.
fn reply_results<'a>(
    slots: impl IntoIterator<Item = ReplySlot<'a>>,
    mut answer: impl FnMut(&ReplySlot<'a>) -> Option<Cow<'a, Outcome>>,
) -> Option<Entry> {
    tool_results_entry(slots.into_iter().map(|slot| {
        let kept = facts(slot.call.published, slot.call.kept);
        (slot.original, slot.asked, kept, answer(&slot))
    }))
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
    if let Err(error) = world.run_system_cached_with(stop_for_exit, why.clone()) {
        warn!("could not stop the running turns at exit: {error}");
    }
    world.flush();
    // An idle agent's detached calls stop too, and each agent keeps the note
    // of it in its inbox for the restart.
    let left: Vec<Entity> = world
        .query_filtered::<Entity, (With<Detached>, Without<Settled>)>()
        .iter(world)
        .collect();
    stop_detached(world, left, &StopCause::Exit(why));
    if let Err(error) = world.run_system_cached(report_detached) {
        warn!("could not report the calls left running at exit: {error}");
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
    let agents = turns.iter().map(|&TurnOf(agent)| agent);
    stopper.stop_each(agents, &StopCause::Exit(why));
}

/// Logs the results the calls of the replies left for the restart got so
/// far, in call order; the restart answers the rest.
fn log_answered_results(
    turns: Query<(&TurnOf, &Turn, &Calls)>,
    replies: Query<ReplyCall, With<Decision>>,
    mut agents: Query<(&mut Conversation, &mut CallRecord)>,
    filter: Option<Res<ResultFilter>>,
) {
    for (&TurnOf(agent), state, calls) in &turns {
        let Some(reply) = state.reply else {
            continue;
        };
        let calls = reply_slots(reply, calls, &replies);
        let results = reply_results(calls, |slot| {
            let call = &slot.call;
            let outcome = call
                .outcome
                .or_else(|| call.if_stopped.map(|stopped| &stopped.0))?;
            let reviewed = filter
                .as_deref()
                .filter(|_| !call.settled)
                .and_then(|filter| (filter.0)(outcome));
            Some(reviewed.map_or(Cow::Borrowed(outcome), Cow::Owned))
        });
        if let Ok((mut conversation, mut record)) = agents.get_mut(agent)
            && let Some(results) = results
        {
            record.answer(&mut conversation, results);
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
    cache_setting: &'static CacheSetting,
    prompt: &'static SystemPrompt,
    access: &'static ToolAccess,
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
    connection: Option<&'static Connection>,
}

/// What a request is built from besides its agent: the tools and prompt
/// sections.
#[derive(SystemParam)]
pub(crate) struct Parts<'w, 's> {
    tools: Query<'w, 's, &'static ToolDef>,
    keyed: Query<'w, 's, &'static ToolDef, With<Keyed>>,
    sections: Query<'w, 's, (&'static PromptSection, Option<&'static SectionOf>)>,
}

/// Builds the [`ModelRequest`] of each [`TurnCall`] and [`SideCall`]
/// admitted this pass without one, in [`Stage::Admit`]: the agent's system
/// prompt with its prompt sections, its conversation, the tools,
/// sorted by name so the prompt cache keeps them, and its model's options
/// with its reasoning setting. A call spawned with an explicit [`Connection`]
/// uses it (and the temporary component is removed); else a [`Rebuilt`] call
/// goes to the connection the request of the one call it supersedes named;
/// any other goes to its agent's. A turn's call first delivers the steering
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
        let connection = call.connection.or(kept).or(builder.connection);
        // A restored call delivers none: a restart that stops its turn
        // hands them back, and one that carries it on sends them next.
        if call.turn_call {
            effect.purpose.get_or_insert(PURPOSE.into());
        }
        if call.turn_call && !call.restored {
            let waiting = inboxes
                .of(agent)
                .into_iter()
                .filter_map(|(entity, _, message)| {
                    (message.mode != DeliveryMode::Queue && delivered.insert(entity))
                        .then_some((entity, message))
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
        let model = build(agent, &builder, connection, &parts);
        let mut entity = commands.entity(call.entity);
        entity.try_insert(model);
        if call.connection.is_some() {
            entity.remove::<Connection>();
        }
    }
}

/// The request and editable history for `agent` on `connection`.
fn build(
    agent: Entity,
    builder: &BuilderItem,
    connection: Option<&Connection>,
    parts: &Parts,
) -> ModelRequest {
    let offered = offered(parts.tools.iter(), builder.access);
    let prompt = prompt::system_prompt(agent, builder.prompt, parts.sections.iter());
    // Leave model-specific defaults (such as default `cache`) unset until
    // `route_calls` / `Adapted::fit` run after `PrepareSystems::Edit`, so
    // plugins that reroute `connection` get the target model's defaults.
    // An explicit agent `CacheSetting` is carried on the request and checked
    // against any rerouted model in `route_calls`.
    let mut options = match builder.effort.0 {
        Some(reasoning) => GenerationOptions::default().reasoning(reasoning),
        None => GenerationOptions::default(),
    };
    if let Some(cache) = builder.cache_setting.0 {
        options = options.cache(cache);
    }
    let mut request = CompletionRequest::from(Vec::new())
        .tools(offered.map(|def| def.0.clone()))
        .options(options.cache_key(CacheKey::of(builder.cache, builder.id)));
    request
        .tools
        .sort_by(|a, b| a.name.as_str().cmp(b.name.as_str()));
    for tool in &mut request.tools {
        if parts.keyed.iter().any(|def| def.0.name == tool.name) {
            rig_core::calls::offer(&mut Arc::make_mut(tool).parameters);
        }
    }
    ModelRequest {
        request: request.into(),
        connection: connection.cloned(),
        prompt: Some(prompt),
        history: Some(builder.conversation.request_view()),
    }
}

/// Puts on each model call admitted this pass the connection it goes to,
/// once Edit routed it: its own, else its agent's. When the final connection
/// differs from the agent's (from either a `PrepareSystems::Edit` reroute or
/// a `Rebuilt` fallback), carries the reasoning setting and drops it if the
/// target spec or wire refuses it.
pub(crate) fn route_calls(
    mut calls: Query<(Entity, &mut ModelRequest, Option<&ForAgent>), Added<Admitted>>,
    agents: Query<(Option<&Connection>, Has<SpawnedBy>), With<Agent>>,
    mut commands: Commands,
) {
    for (call, mut model, agent) in &mut calls {
        let (own, subagent) = agent
            .and_then(|&ForAgent(agent)| agents.get(agent).ok())
            .unwrap_or((None, false));
        let Some(connection) = model.connection.as_ref().or(own).cloned() else {
            continue;
        };
        let rerouted = own.is_none_or(|from| !Arc::ptr_eq(&from.spec, &connection.spec));
        if let Some(effort) = model.request.options.reasoning
            && rerouted
        {
            let carried = own
                .map_or(ReasoningSetting(Some(effort)), |from| {
                    super::model::carried(
                        &from.spec,
                        ReasoningSetting(Some(effort)),
                        &connection.spec,
                    )
                })
                .0;
            let fitted = carried.filter(|_| connection.refuses(carried).is_none());
            if fitted != Some(effort) {
                model.request_mut().options.reasoning = fitted;
            }
        }
        let default = || {
            connection
                .spec
                .agent_cache(subagent)
                .filter(|&tier| connection.refuses_cache(Some(tier)).is_none())
        };
        match model.request.options.cache {
            Some(completion::CacheRetention::None) => {
                // Keep explicit off (compaction or `/cache off`) rather than
                // turning it into a default; `spec.fit` drops it if refused.
            }
            Some(cache) if rerouted && connection.refuses_cache(Some(cache)).is_some() => {
                model.request_mut().options.cache = default();
            }
            None => {
                if let Some(tier) = default() {
                    model.request_mut().options.cache = Some(tier);
                }
            }
            Some(_) => {}
        }
        commands.entity(call).try_insert(Adapted(connection));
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

    /// Preview just the wire request, without copying the conversation's edit log.
    fn sending(&self, model: &ModelRequest) -> (CompletionRequest, Vec<UnsupportedOption>) {
        let mut request = (*model.request).clone();
        let history = model.history.as_ref().map(|log| log.messages().to_vec());
        let dropped = self.fit(&mut request, history, model.prompt.as_ref());
        (request, dropped)
    }

    /// Makes `model`'s request the one [`Self::sent`] says, consuming the editable parts.
    pub(crate) fn start(&self, model: &mut ModelRequest) {
        let history = model.history.take().map(|log| log.into_messages());
        let prompt = model.prompt.take();
        self.fit(model.request_mut(), history, prompt.as_ref());
    }

    /// Fits tools and options to the connection before composing the final history.
    fn fit(
        &self,
        request: &mut CompletionRequest,
        history: Option<Vec<Arc<Message>>>,
        prompt: Option<&completion::SystemPrompt>,
    ) -> Vec<UnsupportedOption> {
        let spec = &self.0.spec;
        if !spec.tools {
            request.tools.clear();
        }
        let dropped = spec.fit(request);
        if let Some(history) = history {
            request.chat_history = history;
        }
        if let Some(prompt) = prompt {
            let system = Arc::new(Message::system(prompt.text()));
            request.chat_history.reserve_exact(1);
            request.chat_history.insert(0, system);
        }
        dropped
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
        let fed = match item? {
            // Where the reply is from, before its first item.
            Relayed::Origin(_) => continue,
            Relayed::Done(response) => {
                // The call may be gone, which closes the feed; the reply
                // still finishes.
                let end = Fed::Item(web_time::SystemTime::now(), None);
                feed.send(end).await.ok();
                return Ok(effect::Answered::Completion(response));
            }
            Relayed::Usage(usage) => Fed::Usage(usage),
            Relayed::Item(item) => {
                let event = match item {
                    Item::Event(event) => Some(event),
                    _ => None,
                };
                Fed::Item(web_time::SystemTime::now(), event)
            }
        };
        feed.send(fed).await.ok();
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

/// Both streamed and synthesized events advance the same cursor and partial.
#[derive(QueryData)]
#[query_data(mutable)]
pub(crate) struct DeltaTarget {
    effect: Entity,
    agent: Option<&'static ForAgent>,
    written: &'static mut Written,
    partial: Option<&'static mut Partial>,
}

impl DeltaTargetItem<'_, '_> {
    fn emit(&mut self, event: StreamEvent, deltas: &mut MessageWriter<StreamDelta>) {
        self.written.text |= matches!(event, StreamEvent::Text { .. });
        let next = u32::try_from(event.part().index()).map_or(u32::MAX, |at| at.saturating_add(1));
        self.written.parts = self.written.parts.max(next);
        if let Some(partial) = &mut self.partial {
            partial.follow(&event);
        }
        deltas.write(StreamDelta {
            effect: self.effect,
            agent: self.agent.map(|agent| agent.0),
            event,
        });
    }
}

/// Reads what each model call streamed, in [`Stage::Arrive`] after the
/// finished calls' outcomes, so a reply that finished has fed it all: its
/// [`StreamTiming`], a [`StreamDelta`] per event, in order, each event
/// into its [`Partial`], if it has one, its [`ReportedUsage`], and what
/// the deltas carried ([`Written`]).
pub(crate) fn stream_partials(
    mut calls: Query<(
        DeltaTarget,
        &Feed,
        Option<&mut StreamTiming>,
        Option<&CallOf>,
        Has<TurnCall>,
    )>,
    mut deltas: MessageWriter<StreamDelta>,
    mut commands: Commands,
) {
    for (mut target, feed, mut streamed, of, turn_call) in &mut calls {
        let effect = target.effect;
        // The stamp of a call whose first item came now.
        let mut first: Option<StreamTiming> = None;
        for fed in arrived(&feed.0) {
            let (at, event) = match fed {
                Fed::Item(at, event) => (at, event),
                Fed::Usage(usage) => {
                    commands.entity(effect).try_insert(ReportedUsage(usage));
                    continue;
                }
            };
            let stamp = streamed.as_deref_mut().unwrap_or_else(|| {
                first.get_or_insert(StreamTiming {
                    first: at,
                    last: at,
                    items: 0,
                })
            });
            stamp.last = at;
            stamp.items += 1;
            let Some(event) = event else {
                continue;
            };
            if let Some(&CallOf(turn)) = of.filter(|_| turn_call) {
                commands.entity(turn).try_insert_if_new(FirstStreamed(at));
            }
            target.emit(event, &mut deltas);
        }
        if let Some(first) = first {
            commands.entity(effect).try_insert(first);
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
        (DeltaTarget, &Outcome),
        (With<ModelRequest>, ReadyToSettle, Without<SupersededBy>),
    >,
    mut deltas: MessageWriter<StreamDelta>,
    mut commands: Commands,
) {
    for (mut target, outcome) in &mut calls {
        let Some(reply) = outcome.completion().filter(|_| !target.written.text) else {
            continue;
        };
        let after = target.written.parts;
        let parts = reply.choice.iter().filter(|content| {
            after == 0 || matches!(content, AssistantContent::Text(text) if !text.text.is_empty())
        });
        let parts = (after..).zip(parts);
        for event in parts.flat_map(|(at, content)| StreamEvent::whole(Part::new(at), content)) {
            target.emit(event, &mut deltas);
        }
        target.written.text = true;
        commands.entity(target.effect).try_remove::<Feed>();
    }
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
        let Ok((&TurnOf(agent), recovery, ending)) = turns.get_mut(turn) else {
            continue;
        };
        if ending.is_some_and(TurnOutcome::is_stopping) {
            continue;
        }
        // Only a turn retry marks the turn's Recovery changed.
        let mut own = own_count((own, turn_call)).copied();
        let count = own.as_mut().unwrap_or_else(|| recovery.into_inner());
        count.retries += 1;
        let attempt = count.retries;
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
                if world.try_despawn(hold).is_err() {
                    return;
                }
                let of = (CallOf(turn), ForAgent(agent), again);
                let mut retry = if let Some(own) = own {
                    let Some(request) = world.get::<ModelRequest>(call).cloned() else {
                        return;
                    };
                    let name = world.get::<Name>(call).cloned();
                    let mut retry = world.spawn((request, own, of));
                    if let Some(name) = name {
                        retry.insert(name);
                    }
                    retry
                } else {
                    world.spawn((TurnCall, Rebuilt, of))
                };
                retry.add_related::<SupersededBy>(&[call]);
            });
    }
}

/// Answers every unsettled, admitted call of a failed or stopped turn,
/// including the active winners of its reply, in [`Stage::Commit`] before
/// the kernel settles, with its [`answer_stopped`] fallback.
/// The work of a call it answers is stopped ([`stop_running`]) for the
/// stop's [`CancelReason`], or [`CancelReason::ParentEnded`] if the turn
/// failed, so work holding a cleanup guard drains. It applies no
/// [`ResultFilter`], and a failed turn's conversation keeps these answers
/// unfiltered too ([`commit_replies`]). Whatever holds them is despawned,
/// so they settle in this pass and the turn can end. A call spawned since
/// the last pass is left for Admit, where a new [`TurnCall`] carries the
/// turn on.
pub(crate) fn stop_calls(
    turns: Query<(&TurnOutcome, &Turn, &Calls), With<TurnOf>>,
    calls: Query<Option<&Holds>, (With<Admitted>, Without<Settled>)>,
    replies: Query<ReplyCall, With<Decision>>,
    mut commands: Commands,
) {
    let mut stopping = EntityHashSet::new();
    for (ending, state, of) in &turns {
        let Some(why) = ending.stops() else {
            continue;
        };
        let reason = match ending {
            TurnOutcome::Stopped(stop) => CancelReason::from(stop.cause().clone()),
            _ => CancelReason::ParentEnded,
        };
        let winners = state
            .reply
            .into_iter()
            .flat_map(|reply| reply_slots(reply, of, &replies).map(|slot| slot.call.entity));
        for call in of.iter().chain(winners) {
            if let Ok(holds) = calls.get(call)
                && stopping.insert(call)
            {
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
                let asked = match answered.append(agent, response, &mut commands) {
                    Ok(asked) => asked,
                    Err(failure) => {
                        fail(&mut commands, turn, failure);
                        continue;
                    }
                };
                if let Some(asked) = asked.filter(|_| response.tool_calls().next().is_some()) {
                    if let Some(why) = failed {
                        let results =
                            close_pending_with(response.tool_calls(), &format!("not run: {why}"));
                        answered.conversation.push(results);
                    } else {
                        state.reply = Some(effect.id());
                        let reply = (effect.id(), asked);
                        spawn_reply(&mut commands, (agent, turn), reply, response);
                    }
                    continue;
                }
                if failed.is_none()
                    && !continued.contains(&turn)
                    && let Some(next) = inboxes.carry_on(agent)
                {
                    let into = (Some(turn), &mut commands);
                    deliver(
                        agent,
                        answered.connection,
                        next,
                        &mut answered.conversation,
                        &mut notices,
                        into,
                    );
                    continued.insert(turn);
                    commands.spawn(turn_call(turn, agent));
                    continue;
                }
                let last = answered
                    .conversation
                    .messages()
                    .last()
                    .map(|message| &**message);
                if let Some(answer @ Message::Assistant(_)) = last {
                    if ending.is_none() && !continued.contains(&turn) {
                        commands
                            .entity(turn)
                            .try_insert(TurnOutcome::Answered(answer.clone()));
                    }
                } else {
                    let failure =
                        TurnFailure::final_failure("the model ended the turn without a message");
                    fail(&mut commands, turn, failure);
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
            None => report.to_string(),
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

impl AnsweredItem<'_, '_> {
    /// A failed reply stays out of the conversation. Only a measured reply
    /// moves the anchor for the agent's last context estimate.
    fn append(
        &mut self,
        agent: Entity,
        response: &CompletionResponse,
        commands: &mut Commands,
    ) -> Result<Option<MessageId>, TurnFailure> {
        if let Some(why) = turn_failure(
            &response.choice,
            Some(&response.stop()),
            response.finish_reason().as_ref(),
        ) {
            return Err(TurnFailure::final_failure(why));
        }
        Ok(response.message().map(|message| {
            let through = self.conversation.push(message);
            let usage = response.usage;
            if usage.context_tokens().is_some_and(|tokens| tokens > 0) {
                *self.last = LastUsage(Some(Anchor { usage, through }));
                commands.entity(agent).remove::<ContextStale>();
            }
            through
        }))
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

/// Spawns a call of `turn`, for `agent`, for each tool call in `response`, in order,
/// asked for by the model call `reply`, whose reply is the entry `asked`:
/// each call is [`InReply`](super::tools::InReply) at its place. Every call exists before any is
/// gated. A call `response` [cut off](CompletionResponse::cut_off_calls)
/// is answered as such, never run, so the model sends less rather than the
/// same call again.
fn spawn_reply(
    commands: &mut Commands,
    (agent, turn): (Entity, Entity),
    (reply, asked): (EffectId, MessageId),
    response: &CompletionResponse,
) {
    let cut_off: Vec<_> = response.cut_off_calls().collect();
    for (index, call) in (0..).zip(response.tool_calls().cloned()) {
        let refused = cut_off.iter().find(|cut| cut.id == call.id).map(|cut| {
            let name = cut.function.name.as_str();
            let why = feedback::output_limit_feedback(name, &cut.function.raw_arguments());
            Outcome(Err(ErrorReport::new(
                ErrorKind::Tool(ToolErrorKind::InvalidArgs),
                why,
            )))
        });
        let at = CallRef {
            reply: asked,
            index,
        };
        let mut call = commands.spawn(ToolRequest { call }.in_reply(at, reply, turn, agent));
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
    original: Option<&'static OriginalCall>,
    outcome: Option<&'static Outcome>,
    if_stopped: Option<&'static IfStopped>,
    published: Option<&'static Published>,
    kept: Option<&'static KeptFacts>,
    successor: Option<&'static SupersededBy>,
    footprint: Option<&'static Footprint>,
    interrupted: Option<&'static Interrupted>,
    settled: Has<Settled>,
    started: Has<Started>,
    waiting: Has<Waiting>,
    overdue: Has<Overdue>,
    finishes: Has<FinishesAfterStop>,
    agent: Option<&'static ForAgent>,
    pub(crate) detached: Option<&'static Detached>,
    entity: Entity,
}

/// The identity and editable request of one original, paired with its active call.
struct ReplySlot<'a> {
    id: EffectId,
    original: &'a OriginalCall,
    asked: &'a ToolRequest,
    call: ReplyCallItem<'a, 'a>,
}

/// What a call published goes before what it had published before a restart, even when empty.
fn facts(published: Option<&Published>, kept: Option<&KeptFacts>) -> Option<ToolResultContext> {
    let kept = || kept.map(|kept| kept.0.clone());
    published.map(Published::kept).or_else(kept)
}

/// The calls of the reply `reply` among `calls`, in the reply's order:
/// for each original, follow [`SupersededBy`] to the call that answers it.
fn reply_slots<'a>(
    reply: EffectId,
    calls: &Calls,
    replies: &'a Query<ReplyCall, With<Decision>>,
) -> impl Iterator<Item = ReplySlot<'a>> {
    calls.iter().filter_map(move |entity| {
        let mut call = replies.get(entity).ok()?;
        let original = call.original?;
        if call.effect.parent != Some(reply) {
            return None;
        }
        let asked = call.request;
        let id = call.effect.id();
        // A replacement can be outside the turn. Only a repeated link is a cycle.
        let mut path = EntityHashSet::new();
        while let Some(by) = call.successor {
            let Ok(next) = replies.get(by.successor()) else {
                break;
            };
            if next.successor.is_some() && !path.insert(next.entity) {
                break;
            }
            call = next;
        }
        Some(ReplySlot {
            id,
            original,
            asked,
            call,
        })
    })
}

/// The calls blocked by any reply, and the original positions a changing
/// replacement must mark. A winner can answer replies across agents.
pub(crate) struct ReplyOrder<'a> {
    pub(crate) blocked: EntityHashSet,
    pub(crate) replacements: HashMap<Entity, Vec<(Entity, &'a OriginalCall)>>,
}

/// Resolves the replies needed for this boundary. Each winner contributes its
/// footprint at its first position per reply, but owes every original a mark.
pub(crate) fn reply_order<'a>(
    (turns, replies, drains): (
        &Query<(&TurnOf, &Turn, &Calls, Option<&TurnOutcome>)>,
        &'a Query<ReplyCall, With<Decision>>,
        &Query<&Draining>,
    ),
    conflicts: bool,
    replacements: impl Iterator<Item = Entity>,
    commands: &mut Commands,
) -> ReplyOrder<'a> {
    let mut order = ReplyOrder {
        blocked: EntityHashSet::new(),
        replacements: replacements.map(|entity| (entity, Vec::new())).collect(),
    };
    if !conflicts && order.replacements.is_empty() {
        return order;
    }
    let anything = Touches::default();
    // A call its reply left behind still waits for that reply's conflicting
    // calls, oldest first, and for no other reply's.
    let mut left: HashMap<(Entity, EffectId), Vec<_>> = HashMap::new();
    if conflicts {
        for call in replies {
            if let Some(detached) = call.detached
                && let Some(winner) = detached.winner(call.entity, replies)
                && !winner.settled
            {
                left.entry((detached.agent, detached.reply))
                    .or_default()
                    .push((detached.first, winner));
            }
        }
    }
    // But a call of a tool that finishes after a stop also waits for those of the same tool that
    // earlier replies left behind, or a stop: what was asked for last has to land last.
    let mut changes = Vec::new();
    for drain in drains {
        if let Some((agent, late)) = drain.agent().zip(drain.late()) {
            changes.push((agent, late.id, &late.call.function.name, &late.touches));
        }
    }
    for (&(agent, _), calls) in &left {
        for (id, call) in calls.iter().filter(|(_, call)| !call.overdue) {
            let touches = call.footprint.map_or(&anything, |footprint| &footprint.0);
            changes.push((agent, *id, &call.request.call.function.name, touches));
        }
    }
    let mut sequences: Vec<_> = left
        .into_iter()
        .map(|((agent, _), calls)| (agent, calls, None))
        .collect();
    for (&TurnOf(agent), state, calls, _) in turns {
        if let Some(reply) = state.reply {
            sequences.push((agent, Vec::new(), Some((reply, calls))));
        }
    }
    for (agent, mut sequence, reply) in sequences {
        sequence.sort_unstable_by_key(|(id, _)| *id);
        if let Some((reply, calls)) = reply {
            for ReplySlot {
                id, call, original, ..
            } in reply_slots(reply, calls, replies)
            {
                if let Some(slots) = order.replacements.get_mut(&call.entity) {
                    slots.push((agent, original));
                }
                sequence.push((id, call));
            }
        }
        let mut running = Vec::new();
        let mut queued = Vec::new();
        let mut seen = EntityHashSet::new();
        for (id, call) in sequence {
            // Nobody waits for one that was given up.
            if !conflicts || call.settled || call.overdue || !seen.insert(call.entity) {
                continue;
            }
            let footprint = call.footprint.map_or(&anything, |footprint| &footprint.0);
            if call.started {
                running.push(footprint);
            } else {
                queued.push((id, call, footprint));
            }
        }
        // A replacement at an earlier position can conflict with work that
        // already started farther down the reply. Running work goes first.
        for (i, (id, call, footprint)) in queued.iter().enumerate() {
            let earlier = queued.iter().take(i).map(|(.., touches)| *touches);
            let name = &call.request.call.function.name;
            let left = changes.iter().filter(|(of, before, tool, _)| {
                *of == agent && before < id && *tool == name && call.finishes
            });
            let left = left.map(|(.., touches)| *touches);
            if call.outcome.is_none()
                && footprint.must_wait(running.iter().copied().chain(earlier).chain(left))
                && order.blocked.insert(call.entity)
                && !call.waiting
            {
                let mut waits = commands.entity(call.entity);
                waits.try_insert((Waiting, ReplyWait));
            }
        }
    }
    order
}

/// On a tool call that outlived its reply. The model was answered with a
/// receipt naming the original effect id. The call is no longer [`CallOf`]
/// its old turn but still [`ForAgent`] its agent, and it keeps its place
/// among its own reply's conflicting calls; a later reply's calls do not
/// wait for it, but for those of the same tool if it [`FinishesAfterStop`]. Once it settles its result is delivered
/// to its agent as a message, which starts a turn if the agent is idle,
/// and this is removed. A stop of its agent that reaches the agents below
/// it, or the exit, cancels it; its agent then reads that it was stopped
/// with its next model call and is not woken for it.
#[derive(Component, Clone, Debug)]
#[component(on_insert = super::stage::moved::<Detached>)]
pub struct Detached {
    agent: Entity,
    // The reply and the first promise fix conflict order, within that reply,
    // even if a later effect replaces the call.
    reply: EffectId,
    first: EffectId,
    others: Vec<EffectId>,
    // The calls it was asked for as. The record of each keeps the promise.
    pub(crate) calls: Vec<CallRef>,
    stopped: bool,
}

impl Detached {
    /// The agent that reads its result.
    pub fn agent(&self) -> Entity {
        self.agent
    }

    /// The effects that its receipts name.
    pub(crate) fn receipts(&self) -> Vec<EffectId> {
        std::iter::once(self.first)
            .chain(self.others.iter().copied())
            .collect()
    }

    fn new(agent: Entity, reply: EffectId, first: EffectId, at: CallRef) -> Self {
        Self {
            agent,
            reply,
            first,
            others: Vec::new(),
            calls: vec![at],
            stopped: false,
        }
    }

    /// A shared winner owes one answer per receipt, not one per effect.
    fn attach(mut self, world: &mut World, call: Entity) {
        // A winner may also owe a result to the agent's current reply.
        let active = is_reply_root(world, call);
        let Ok(mut winner) = world.get_entity_mut(call) else {
            return;
        };
        if !active {
            winner.remove::<CallOf>();
        }
        if let Some(mut prior) = winner.get_mut::<Self>() {
            if self.first < prior.first {
                std::mem::swap(&mut self.first, &mut prior.first);
                prior.reply = self.reply;
            }
            prior.others.push(self.first);
            prior.others.extend(self.others);
            prior.calls.extend(self.calls);
            prior.stopped |= self.stopped;
        } else {
            winner.insert(self);
        }
    }

    /// A replacement cannot transfer ownership or expose another agent's output.
    fn target(
        &self,
        mut call: Entity,
        link: impl Fn(Entity) -> Option<(Entity, Option<Entity>)>,
    ) -> Option<Entity> {
        let mut seen = EntityHashSet::new();
        loop {
            let (owner, next) = link(call)?;
            if owner != self.agent {
                return None;
            }
            let Some(next) = next else { return Some(call) };
            if !seen.insert(call) {
                return None;
            }
            call = next;
        }
    }

    fn winner<'a>(
        &self,
        call: Entity,
        replies: &'a Query<ReplyCall, With<Decision>>,
    ) -> Option<ReplyCallItem<'a, 'a>> {
        let winner = self.target(call, |entity| {
            let item = replies.get(entity).ok()?;
            Some((item.agent?.0, item.successor.map(SupersededBy::successor)))
        })?;
        replies.get(winner).ok()
    }
}

/// Moves all outstanding promises straight to their owner's final replacement.
/// A broken chain is reported as stopped, without the replacement's output.
fn follow_detached(world: &mut World, call: Entity) -> Option<Entity> {
    let detached = world.get::<Detached>(call)?;
    let target = detached.target(call, |entity| {
        world.get::<ToolRequest>(entity)?;
        Some((
            world.get::<ForAgent>(entity)?.0,
            world
                .get::<SupersededBy>(entity)
                .map(SupersededBy::successor),
        ))
    });
    let Some(target) = target else {
        world.get_mut::<Detached>(call)?.stopped = true;
        return Some(call);
    };
    if target != call {
        let detached = world.entity_mut(call).take::<Detached>()?;
        detached.attach(world, target);
    }
    Some(target)
}

/// Cancels each of `calls`, detached and unsettled, for `cause`: answered
/// as a stopped call is, through the [`ResultFilter`], and marked stopped.
fn stop_detached(world: &mut World, calls: Vec<Entity>, cause: &StopCause) {
    let why = cause.to_string();
    let reason = CancelReason::from(cause.clone());
    for call in calls {
        let Some(call) = follow_detached(world, call) else {
            continue;
        };
        if world.get::<Settled>(call).is_some() {
            continue;
        }
        answer_stopped(world, call, &why);
        review_stopped(world, &[call]);
        if let Some(mut detached) = world.get_mut::<Detached>(call) {
            detached.stopped = true;
        }
        cancel(world, call, &why, reason.clone());
    }
}

/// What the model reads in place of the result of a call that is detached.
fn receipt(effect: EffectId, started: bool) -> Outcome {
    let status = if started {
        format!("This call continues in the background as `{effect}`.")
    } else {
        format!("This call is `{effect}`. It has not started.")
    };
    Outcome::from(ToolResult::success(
        format!(
            "Not finished yet. {status} Its result \
             will arrive as a message when it is done, so do not repeat it or poll for it. \
             Carry on with work that does not need it, or end your turn to wait."
        )
        .into(),
    ))
}

/// On the [`Incoming`] message that answers a background receipt. A stopped
/// call sends an [`Inform`](DeliveryMode::Inform) instead of waking its agent.
#[derive(Component, Debug)]
pub struct BackgroundResult {
    pub(crate) agent: Entity,
    pub(crate) calls: Vec<CallRef>,
}

impl BackgroundResult {
    /// The agent promised this result, independent of edits to the message.
    pub fn agent(&self) -> Entity {
        self.agent
    }

    /// The calls whose promise it keeps.
    pub(crate) fn calls(&self) -> &[CallRef] {
        &self.calls
    }
}

/// What `result` gives the model, as parts of a message.
fn result_parts(result: &ToolResult) -> impl Iterator<Item = MessagePart> + '_ {
    let content = result.output().as_content().iter();
    content.map(|part| match part {
        ToolResultContent::Image(image) => MessagePart::Attachment(Attachment {
            label: "[image]".into(),
            content: UserContent::Image(image.clone()),
        }),
        part => MessagePart::Text(part.to_text("")),
    })
}

/// A stopped call ended after all, with the [`Outcome`] on `drained`: `agent`, told only that
/// nobody knows, reads how with its next request. Not of one that gave up: that is no news.
pub(crate) fn tell_late(world: &mut World, agent: Entity, drained: Entity, late: &Late) {
    let Some(outcome) = world.get::<Outcome>(drained) else {
        return;
    };
    let result = tool_result(outcome).into_owned();
    if result.is_error_kind(ToolErrorKind::Cancelled) {
        return;
    }
    let how = match result.is_error() {
        true => "ended with an error",
        false if result.is_refused() || result.is_skipped() => "did nothing",
        false => "finished",
    };
    tell_stopped(world, agent, &result, how, late);
}

/// A stopped call went on for the whole `limit` that it had, and is dropped now.
pub(crate) fn tell_lost(world: &mut World, agent: Entity, limit: Duration, late: &Late) {
    let secs = limit.as_secs_f32();
    let why = format!("It gave no answer in {secs} seconds. It is unknown whether it was done.");
    let result = ToolResult::failed(ToolExecutionError::new(ToolErrorKind::Timeout, why));
    tell_stopped(world, agent, &result, "did not end in time", late);
}

fn tell_stopped(world: &mut World, agent: Entity, result: &ToolResult, how: &str, late: &Late) {
    let mut key = None;
    let mut agents = world.query::<(&mut Conversation, &mut CallRecord)>();
    let Ok((mut conversation, mut record)) = agents.get_mut(world, agent) else {
        return;
    };
    for at in &late.asked {
        record.ended_late(*at, result);
        key = record.key(*at);
    }
    record.settle(&mut conversation);
    let function = &late.call.function;
    let name = function.name.as_str();
    let key = key.map_or_else(String::new, |key| format!(" (key: {key})"));
    let args = function.raw_arguments();
    let mut text = format!("Your call of `{name}` {args}{key} went on after the stop, and {how}:");
    // What names the call and what came of it are read as one.
    let mut parts: Vec<_> = result_parts(result).collect();
    if let Some(MessagePart::Text(first)) = parts.first() {
        text = format!("{text} {first}");
        parts.remove(0);
    }
    let mut message = Incoming::new(text, DeliveryMode::Inform)
        .with_author(Author::rig().titled(name))
        .literal();
    message.parts.extend(parts);
    let calls = late.asked.clone();
    world.spawn((message, ForAgent(agent), BackgroundResult { agent, calls }));
}

/// The message that answers `receipts` of a call of the tool `name`: `how` it ended, why its
/// result may be out of date, the result, and the key for one more.
pub(crate) fn report(
    name: &str,
    receipts: &[EffectId],
    how: &str,
    result: Option<&ToolResult>,
    caveat: Option<String>,
    key: Option<String>,
) -> Incoming {
    let ids: Vec<_> = receipts.iter().map(|id| format!("`{id}`")).collect();
    let text = match ids.is_empty() {
        true => format!("Your call of `{name}` {how}:"),
        false => format!("Background call {} (`{name}`) {how}:", ids.join(", ")),
    };
    let mut message = Incoming::new(text, DeliveryMode::Steer)
        .with_author(Author::rig().titled(name))
        .literal();
    message.parts.extend(caveat.map(MessagePart::Text));
    if let Some(result) = result {
        message.parts.extend(result_parts(result));
    } else {
        let none = MessagePart::Text("the call had no result".into());
        message.parts.push(none);
    }
    let key = key.map(|key| MessagePart::Text(format!("key: {key}")));
    message.parts.extend(key);
    message
}

/// Resolves replacements before taking any receipt, even when the winner
/// already settled or several calls share it. A cancellation only informs.
pub(crate) fn report_detached(
    world: &mut World,
    done: &mut QueryState<Entity, (With<Detached>, With<Settled>)>,
) {
    let mut calls: Vec<_> = done.iter(world).collect();
    for call in &mut calls {
        if let Some(target) = follow_detached(world, *call) {
            *call = target;
        }
    }
    for call in calls {
        if world.get::<Settled>(call).is_none() {
            continue;
        }
        let Some(detached) = world.entity_mut(call).take::<Detached>() else {
            continue;
        };
        if world.get::<Agent>(detached.agent).is_none() {
            continue;
        }
        let request = world.get::<ToolRequest>(call);
        let outcome = world
            .get::<Outcome>(call)
            .filter(|_| world.get::<SupersededBy>(call).is_none());
        let result = outcome.map(|outcome| tool_result(outcome).into_owned());
        let cancelled = detached.stopped
            || matches!(outcome, Some(Outcome(Err(report))) if report.kind == ErrorKind::Cancelled);
        let began = world.get::<Started>(call).is_some();
        // Who stopped it does not know what it did.
        let how = match &result {
            Some(result) if result.is_skipped() => "was skipped",
            Some(result) if result.is_refused() => "was refused",
            _ if cancelled && began => "was cut short. It may have done its work",
            _ if cancelled => "did not run",
            Some(result) if result.is_error_kind(ToolErrorKind::Cancelled) => "was cut short",
            // It may have done something all the same.
            Some(result) if result.is_error() => "ended with an error",
            Some(_) => "finished",
            None => "ended",
        };
        let name = request.map_or("tool", |request| request.call.function.name.as_str());
        let name = name.to_owned();
        let (mut caveat, mut key, mut refused) = (None, None, None);
        let mut agents = world.query::<(&mut Conversation, &mut CallRecord)>();
        if let Ok((mut conversation, mut record)) = agents.get_mut(world, detached.agent) {
            for at in &detached.calls {
                let ended = || match &result {
                    Some(result) => (result.clone(), ToolResultContext::default()),
                    None => (
                        ToolResult::skipped("The call had no result."),
                        ToolResultContext::default(),
                    ),
                };
                record.ended(*at, ended, began);
                caveat = caveat.or(record.caveat(*at));
                key = record.key(*at);
                refused = refused.or(record.refusal(*at));
            }
            // It is kept until the message is.
            record.settle(&mut conversation);
        }
        let receipts = detached.receipts();
        let result = refused.or(result);
        let mut message = report(&name, &receipts, how, result.as_ref(), caveat, key);
        if cancelled {
            message.mode = DeliveryMode::Inform;
        }
        world.spawn((
            message,
            ForAgent(detached.agent),
            BackgroundResult {
                agent: detached.agent,
                calls: detached.calls,
            },
        ));
    }
}

/// Includes previous winners no longer answering any reply. A `Waiting`
/// inserted by a plugin alone is not a kernel wait.
#[derive(QueryFilter)]
pub(crate) struct WaitingCall {
    _waiting: With<Waiting>,
    _owned: With<ReplyWait>,
    _tool: With<ToolRequest>,
    _unstarted: Without<Started>,
    _unsettled: Without<Settled>,
    _unanswered: Without<Outcome>,
    _active: Without<SupersededBy>,
}

/// Only Gate can release a waiting call, so gates see it before dispatch.
pub(crate) fn wait_in_order(
    turns: Query<(&TurnOf, &Turn, &Calls, Option<&TurnOutcome>)>,
    replies: Query<ReplyCall, With<Decision>>,
    drains: Query<&Draining>,
    waiting: Query<Entity, WaitingCall>,
    mut commands: Commands,
) {
    let calls = (&turns, &replies, &drains);
    let order = reply_order(calls, true, std::iter::empty(), &mut commands);
    for entity in &waiting {
        if !order.blocked.contains(&entity) {
            commands.entity(entity).try_remove::<Waiting>();
        }
    }
}

/// Winners answering any selected turn's reply, regardless of their own agent.
pub(crate) fn reply_calls_if(
    turns: &Query<(&TurnOf, &Turn, &Calls, Option<&TurnOutcome>)>,
    replies: &Query<ReplyCall, With<Decision>>,
    select: impl Fn(Entity, Option<&TurnOutcome>) -> bool,
) -> impl Iterator<Item = Entity> {
    turns
        .iter()
        .filter_map(move |(&TurnOf(agent), state, calls, ending)| {
            let reply = state.reply?;
            select(agent, ending).then_some((reply, calls))
        })
        .flat_map(move |(reply, calls)| {
            reply_slots(reply, calls, replies).map(|slot| slot.call.entity)
        })
}

/// `outcome` as the model reads it, with the `key` for one more: a field of an object that has
/// none, else a text of its own.
fn with_key(outcome: &Outcome, key: &str) -> Outcome {
    let result = outcome.tool_result();
    let mut parts = result.output().as_content().to_vec();
    match parts.as_mut_slice() {
        [
            ToolResultContent::Json {
                value: serde_json::Value::Object(fields),
            },
        ] if !fields.contains_key("key") => {
            fields.insert("key".into(), key.into());
        }
        _ => parts.push(ToolResultContent::text(format!("key: {key}"))),
    }
    match ToolOutput::content(parts) {
        Ok(output) => Outcome::from(result.with_output(output)),
        Err(_) => outcome.clone(),
    }
}

/// Tells `record` how those of `calls` ended that settled.
fn end_settled(calls: &[ReplySlot<'_>], record: &mut CallRecord) {
    for slot in calls.iter().filter(|slot| slot.call.settled) {
        let Some(outcome) = slot.call.outcome else {
            continue;
        };
        let kept = || facts(slot.call.published, slot.call.kept).unwrap_or_default();
        let result = || (outcome.tool_result(), kept());
        record.ended(slot.original.at, result, slot.call.started);
    }
}

/// Once every call of a turn's running reply settled, appends their
/// results in call order and spawns the turn's next [`TurnCall`], unless
/// the turn is failed or stopped, in [`Stage::Commit`], after the kernel
/// settled that pass's effects. Until then, the record keeps the result of
/// each call that settled, for a restart.
pub(crate) fn commit_replies(
    mut turns: Query<(
        Entity,
        &TurnOf,
        &mut Turn,
        &Calls,
        Option<&TurnOutcome>,
        Has<Restored>,
    )>,
    replies: Query<ReplyCall, With<Decision>>,
    decisions: Query<&Decision>,
    mut agents: Query<(&mut Conversation, &mut CallRecord)>,
    inboxes: Inboxes,
    mut commands: Commands,
) {
    for (turn, &TurnOf(agent), mut state, calls, ending, restored) in &mut turns {
        let Some(reply) = state.reply else {
            continue;
        };
        let calls: Vec<_> = reply_slots(reply, calls, &replies).collect();
        // Detaching skips or releases nothing, even for held or queued calls.
        // Wait for answers already decided: never trade a result for a receipt.
        // Nor what a restart brought back: nothing of it runs by itself, and what was cut short
        // goes on nowhere.
        let leaves = |call: &ReplyCallItem| {
            call.outcome.is_none()
                && !restored
                && call.interrupted.is_none()
                && !decisions.get(call.entity).is_ok_and(Decision::is_decided)
                && call.agent.is_some_and(|of| of.0 == agent)
        };
        let unfinished = calls.iter().any(|slot| !slot.call.settled);
        // One that is overdue is waited for no longer.
        let mut waits = calls
            .iter()
            .filter(|slot| !slot.call.settled && !(slot.call.overdue && leaves(&slot.call)));
        let left = match waits.clone().next() {
            Some(_) => inboxes.interrupts(agent) && waits.all(|slot| leaves(&slot.call)),
            None => true,
        };
        if unfinished && (ending.is_some() || !left) {
            if let Ok((mut conversation, mut record)) = agents.get_mut(agent) {
                end_settled(&calls, &mut record);
                record.settle(&mut conversation);
            }
            continue;
        }
        let Ok((mut conversation, mut record)) = agents.get_mut(agent) else {
            continue;
        };
        end_settled(&calls, &mut record);
        state.reply = None;
        let results = reply_results(calls, |slot| {
            let call = &slot.call;
            if !call.settled {
                let (id, entity, at) = (slot.id, call.entity, slot.original.at);
                let says = record.says(at).filter(|_| call.overdue);
                if says.is_none() {
                    // Saved with the receipt, in one write.
                    record.promises(at, id);
                }
                commands.queue(move |world: &mut World| {
                    Detached::new(agent, reply, id, at).attach(world, entity)
                });
                if let Some(says) = says {
                    let unknown = ToolResult::failed(ToolExecutionError::other(says));
                    return Some(Cow::Owned(Outcome::from(unknown)));
                }
                return Some(Cow::Owned(receipt(id, call.started)));
            }
            // A stop override is not a result of interrupting a still-running batch.
            let stopped = call.if_stopped.filter(|_| !unfinished).map(|s| &s.0);
            let at = slot.original.at;
            if let Some(refused) = call.outcome.and_then(|_| record.refusal(at)) {
                return Some(Cow::Owned(Outcome::from(refused)));
            }
            Some(match call.outcome.or(stopped) {
                Some(outcome) => match record.key(at) {
                    Some(key) => Cow::Owned(with_key(outcome, &key)),
                    None => Cow::Borrowed(outcome),
                },
                None => Cow::Owned(Outcome::from(ToolResult::failed(
                    ToolExecutionError::other("the call had no result"),
                ))),
            })
        });
        if let Some(results) = results {
            record.answer(&mut conversation, results);
        }
        if !ending.is_some_and(TurnOutcome::is_stopping) {
            commands.spawn(turn_call(turn, agent));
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
    turns: Query<(Entity, &TurnOf, &Turn, &TurnOutcome, Option<&Calls>), Without<Holds>>,
    open: Query<(), (With<Effect>, Without<Settled>)>,
    arrived: Query<(), (With<TurnCall>, Added<Settled>)>,
    mut agents: Query<(&AgentId, &mut Conversation)>,
    inboxes: Inboxes,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    for (turn, &TurnOf(agent), state, outcome, calls) in &turns {
        // While commit_replies still has a reply to discharge, a detached
        // winner may not even be admitted, despite every direct call settling.
        if state.reply.is_some() && calls.is_some() {
            continue;
        }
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
    // Its result is not delivered yet.
    if world.get::<Detached>(entity).is_some() {
        return true;
    }
    if world.get::<Supersedes>(entity).is_none() {
        return is_reply_root(world, entity);
    }
    let mut stack = vec![entity];
    let mut seen = HashSet::new();
    while let Some(prev) = stack.pop() {
        if !seen.insert(prev) {
            continue;
        }
        if is_reply_root(world, prev) || world.get::<Detached>(prev).is_some() {
            return true;
        }
        if let Some(earlier) = world.get::<Supersedes>(prev) {
            stack.extend(earlier.iter());
        }
    }
    false
}
