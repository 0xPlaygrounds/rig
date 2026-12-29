//! The stages every effect moves through within a frame. An effect is an
//! entity whose components are its request and its outcome, such as an
//! [`EffectRequest`] and, once answered, an [`Outcome`]; generic components
//! say how far it got. Each run of the [`AgentPass`] schedule goes through
//! the [`Stage`] sets in order, and the loop in `Update` ([`AgentLoop`])
//! runs it again until nothing moved, so an effect spawned, answered or
//! released goes as far as it can in that frame.
//!
//! A plugin steps in with an ordinary system in a stage that queries stage
//! data, ordered by its phase ([`PrepareSystems`], [`ReviewSystems`],
//! [`GateSystems`]) and against other plugins' public sets. Every effect is
//! [`Admitted`] first, so every Prepare and Gate system sees it before it
//! starts. A gate decides in the effect's [`Decision`] (the first decision
//! wins), a reviewer edits the [`Outcome`] in place, and any entity
//! [`HoldOf`] an effect keeps it where it is. A failing Prepare, Gate or
//! Review system closes its stage for that pass, a panic included: a failed
//! Prepare system has what that pass admitted answered with an error, a
//! failed Gate system starts nothing, a failed Review system settles
//! nothing, and a [`Notice`] names the system once. The app's error handler
//! still gets the error, so one that panics ends the app. From a frame's second pass
//! on, Bevy's clocks advance by zero, so timers count each frame once.
//!
//! ```
//! use rig_ecs::prelude::*;
//!
//! // Refuse every effect of the kind `deploy` when it is about to start.
//! fn no_deploys(mut effects: Query<(&EffectRequest, &mut Decision), (ReadyToStart, PluginEffects)>) {
//!     for (request, mut decision) in &mut effects {
//!         if request.kind.name() == "deploy" {
//!             decision.decide(Decider::plugin("no-deploys"), Outcome::refused("no deploys today"));
//!         }
//!     }
//! }
//!
//! let mut app = App::new();
//! app.add_plugins(AgentPlugin)
//!     .add_systems(AgentPass, no_deploys.in_set(Stage::Gate));
//! ```

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashSet};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use bevy_app::prelude::*;
use bevy_ecs::change_detection::Tick;
use bevy_ecs::entity::EntityHashSet;
use bevy_ecs::error::{BevyError, ErrorContext, ErrorHandler, FallbackErrorHandler};
use bevy_ecs::lifecycle::HookContext;
use bevy_ecs::message::{MessageCursor, Messages};
use bevy_ecs::prelude::*;
use bevy_ecs::query::{ArchetypeFilter, QueryData, QueryFilter};
use bevy_ecs::schedule::{InternedSystemSet, LogLevel, ScheduleBuildSettings, ScheduleLabel};
use bevy_ecs::world::DeferredWorld;
use bevy_log::tracing::Instrument;
use bevy_log::{info_span, warn};
use bevy_reflect::prelude::*;
use bevy_tasks::{AsyncComputeTaskPool, TaskPool};
use bevy_time::{Real, Time, Virtual};
use rig_core::completion::CompletionResponse;
use rig_core::effect::{
    self, Decider, Disposition, EffectId, EffectKind, EffectRecord, Family, HandlerKey, tool_key,
};
use rig_core::error::{ErrorKind, ErrorReport};
use rig_core::serve::{DispatchContext, Recorder, Reply, cancelled};
use rig_core::tool::{CancelReason, CancelScope, CancelToken, ToolResult, ToolResultContext};
use rig_core::{millis, now_ms};
use web_time::SystemTime;

use super::agent::{AgentId, CallOf, Calls, Conversation, Notice, Turn, TurnOf, TurnOutcome};
use super::effects::{Effects, Handler, HandlerOutput};
use super::fork::{Forking, make_forks};
use super::inbox::{Incoming, accept, carry_on_accepted, message_kind, settle_unsent};
use super::requests::RequestOf;
use super::restore::{Interrupted, answer_interrupted, mark_calls, stop_restored};
use super::session_log::{Drain, SessionLog, save_now};
use super::tasks::{Running, Wake, drain_or_drop, finish};
use super::tools::{
    CallHandler, Footprint, InReply, OriginalCall, Serves, ToolRequest, ToolStarts, complete_calls,
    compute_footprints, refuse_calls,
};
use super::turn::{
    Adapted, ModelRequest, NO_MODEL, ReplyCall, SentTo, StreamDelta, WaitingCall, back_off,
    build_requests, carry_on_called, commit_replies, commit_turn_calls, end_turns, feed,
    judge_failures, keeps_settled, model_pool, reply_calls_if, reply_order, report_detached,
    route_calls, stop_calls, stream_partials, stream_reply, wait_in_order, write_unstreamed,
};

/// One pass over the stages. Plugins add their systems to it in a
/// [`Stage`]: `app.add_systems(AgentPass, gate.in_set(Stage::Gate))`.
#[derive(ScheduleLabel, Clone, Debug, PartialEq, Eq, Hash)]
pub struct AgentPass;

/// Runs between each two stages of a pass, once it ends and at the end of
/// [`AgentLoop`]: a system there reads what was written before it ahead of
/// any later stage, an observer it triggers, or a reader after
/// [`AgentLoop`], such as a [`Notice`] it rewrites.
#[derive(ScheduleLabel, Clone, Debug, PartialEq, Eq, Hash)]
pub struct BetweenStages;

/// The system in `Update` that runs [`AgentPass`] until nothing moves. Work
/// done after it in a frame, such as an effect spawned in `PostUpdate`, waits
/// for the next frame: a system that spawns, answers or releases effects
/// runs `.before(AgentLoop)`. A system that reacts to what the loop did in
/// the frame, such as an agent it started or a call it settled, runs
/// `.after(AgentLoop)`.
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AgentLoop;

/// The stages of a pass, run in this order. The kernel's own work in each
/// is in the [module](self) doc and the plugin guide.
///
/// Every stage but Arrive runs only in a pass where something moved. The
/// kernel's stages (Arrive, Commit, Admit and Start) take plugin systems
/// too, in no order against the kernel's own, so such a system writes only
/// its own data, never an [`Outcome`], a [`Decision`] or a request. Arrive
/// suits following running work. In Commit, Admit and Start a plugin
/// reacts to what the pass did in order with the other stage systems, such
/// as by spawning a successor agent once a turn settled.
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    /// Finished tasks become their effects' [`Outcome`]s, streamed text is
    /// read ([`StreamDelta`]), and failed model calls get their
    /// [`RetryVerdict`](super::turn::RetryVerdict).
    Arrive,
    /// Plugins read, edit in place or hold an [`Outcome`]
    /// ([`ReadyToSettle`]), and a turn's proposed [`TurnOutcome`], in the
    /// [`ReviewSystems`] phases.
    Review,
    /// The kernel settles what is answered and unheld, writes its
    /// [`EffectRecorded`], commits replies and their tool results, and ends the
    /// turns nothing holds.
    Commit,
    /// The kernel admits what was spawned since the last pass, builds the
    /// requests of [`TurnCall`](super::turn::TurnCall)s and
    /// [`SideCall`](super::turn::SideCall)s.
    Admit,
    /// Plugins edit the requests admitted this pass (`Added<Admitted>`), in
    /// the [`PrepareSystems`] phases.
    Prepare,
    /// Plugins hold ([`HoldOf`]) or decide ([`Decision`]) what is about to
    /// start ([`ReadyToStart`]), once the kernel answered the tool calls it
    /// refuses ([`ToolRequest`]), gave each tool call its [`Footprint`] and
    /// marked [`Waiting`] a call behind a conflicting one.
    Gate,
    /// The kernel applies the decisions made since the last pass as
    /// [`Outcome`]s, then starts what is admitted, unheld and unanswered: it
    /// accepts messages ([`Incoming`]), and runs handlers, a model call on
    /// its adapted, fitted request. What it does not run stays open,
    /// [`Started`], until answered.
    Start,
}

impl Stage {
    /// Every stage, in pass order.
    const ALL: [Self; 7] = [
        Self::Arrive,
        Self::Review,
        Self::Commit,
        Self::Admit,
        Self::Prepare,
        Self::Gate,
        Self::Start,
    ];
}

/// The phases of [`Stage::Prepare`], run in this order. A plugin puts a
/// Prepare system in the phase of what it does, and so is ordered against
/// every other plugin's, without naming them.
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PrepareSystems {
    /// What came in is rewritten before anything is read from it: a
    /// message's text, a tool call's arguments.
    Input,
    /// The parts that come from what a request names and from its agent go
    /// in: the files a message names, a default system prompt, the
    /// directory a tool call runs in.
    Compose,
    /// The composed request is edited as it will be sent: its prompt,
    /// messages, tools and options, the model it goes to
    /// ([`ModelRequest::connection`]), a tool call's [`CallHandler`].
    Edit,
    /// The model a call goes to, put on it as [`Adapted`] once Edit
    /// routed it, is changed in place: its handler wrapped, its spec
    /// changed to say what the wrapped model takes.
    Adapt,
    /// After [`Adapt`](Self::Adapt): a change that sees what every other
    /// adapter made of the model, such as a local model's wrap or a
    /// recording that replaces the adapted handler.
    AdaptOutermost,
    /// The request as it will be sent ([`Adapted::sent`]) is measured
    /// against the window of the model it goes to and fitted, such as by
    /// compaction.
    Fit,
}

/// The phases of [`Stage::Review`], run in this order.
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReviewSystems {
    /// An [`Outcome`], a failed model call's
    /// [`RetryVerdict`](super::turn::RetryVerdict) or a turn's proposed
    /// [`TurnOutcome`] is edited in place.
    Edit,
    /// What was reviewed is acted on: a failed call taken over by a
    /// successor, a turn held or carried on, a result followed up.
    Act,
}

/// The positions around [`Stage::Gate`], in this order: `FromRecord`,
/// every gate (`in_set(Stage::Gate)`), `After`, then `Fallback`. A system
/// that fails in `FromRecord` or `After` closes Gate for the pass, as a
/// gate does.
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GateSystems {
    /// Decides effects from a record of an earlier run of them, such as a
    /// session replay, before every gate, so each gate sees the effect
    /// decided. The record holds what every gate decided in that run; a
    /// gate deciding again would judge today's settings and files instead.
    FromRecord,
    /// After every gate had its say: an answer that stands in for running
    /// the effect (a cached result, a dry run, an editor's buffer), which
    /// must not answer what a gate refused, and a coordinator of a group
    /// that starts together or not at all. A decision made in Gate is
    /// applied at Start, so here a decided effect still matches
    /// [`ReadyToStart`]: read its [`Decision`]. A tool call the kernel refuses
    /// is answered before every gate: read its [`Outcome`]. No gate sees an
    /// effect held from its spawn, so a coordinator spawns its members
    /// unheld and queries them without [`ReadyToStart`]. While any member is
    /// held by another or [`Waiting`], it holds the free ones with holds of
    /// its own; once none is, it refuses them all if one was refused or
    /// answered with an error, else releases its holds.
    After,
    /// The kernel's own answers once every plugin had its say, such as an
    /// [`Interrupted`] call's, an unstarted tool call skipped when the user
    /// steers, or an [`Unsent`](super::inbox::Unsent) message's. A default
    /// plugin's fallback goes between
    /// (`.after(GateSystems::After).before(GateSystems::Fallback)`), so it
    /// sees what every plugin decided or held and the kernel has not
    /// answered yet.
    Fallback,
}

/// The kernel's systems that open a stage, before any of its own.
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Enter(Stage);

/// Every effect. Spawning it takes the next effect id, and sets `parent`
/// from the effect it is a `ChildOf`, when not given. Despawned before it
/// settles, it is recorded as cancelled. Insert it once: inserting it again
/// loses its id.
#[derive(Component, Debug)]
#[component(on_add = take_id, on_remove = record_unsettled)]
#[require(Decision)]
pub struct Effect {
    id: EffectId,
    /// The effect that asked for this one, in the record.
    pub parent: Option<EffectId>,
    /// What it is for, such as `"summary"`, in the record.
    pub purpose: Option<Cow<'static, str>>,
    /// How its first answer came, and that answer, which a reviewer may
    /// edit.
    first_answer: Option<(Disposition, Result<effect::Answered, ErrorReport>)>,
    /// The unsealed answer before the outcome seal rewrote it at the recorded
    /// change tick, kept private so `assemble` supplies raw records to `Last`
    /// redaction without exposing them to live observers.
    unsealed_outcome: Option<(Tick, Result<effect::Answered, ErrorReport>)>,
    /// Set between `on_add_outcome` and `answered` for one fresh `Outcome`
    /// insertion so replacement inserts clear stale `unsealed_outcome` state.
    adding_outcome: bool,
    /// Who decided the answer, when the kernel applied a decision.
    decided_by: Option<Decider>,
}

impl Default for Effect {
    fn default() -> Self {
        Self::with_parent_id(None)
    }
}

impl Effect {
    /// An effect asked for by `parent`, such as a successor keeping the
    /// parent of the effect it supersedes.
    pub fn with_parent_id(parent: Option<EffectId>) -> Self {
        Self {
            id: EffectId::from_raw(0),
            parent,
            purpose: None,
            first_answer: None,
            unsealed_outcome: None,
            adding_outcome: false,
            decided_by: None,
        }
    }

    /// This effect, made for `purpose`.
    #[must_use]
    pub fn with_purpose(mut self, purpose: impl Into<Cow<'static, str>>) -> Self {
        self.purpose = Some(purpose.into());
        self
    }

    /// Its id; 0 until it is spawned.
    pub fn id(&self) -> EffectId {
        self.id
    }

    /// Whether its first answer came from its handler, which ran.
    pub(crate) fn ran(&self) -> bool {
        matches!(self.first_answer, Some((Disposition::Ran, _)))
    }
}

/// A plugin's rig-core effect: the kernel dispatches `kind` to `handler` at
/// Start, recorded, and its answer becomes the [`Outcome`]. Without a
/// handler it is open: Start marks it [`Started`], and it waits for any
/// system to answer it. One that may change something carries a
/// [`Footprint`] that says so, and then does not start once the session
/// can no longer be saved; one without a `Footprint` changes nothing, so it
/// still starts, as an exit or a question for the user must.
#[derive(Component, Clone)]
#[require(Effect)]
pub struct EffectRequest {
    /// The effect.
    pub kind: EffectKind,
    /// What answers it, if the kernel runs it.
    pub handler: Option<Handler>,
}

/// The agent a stage entity works for. Without one, the effect is the
/// app's. Despawning the agent despawns its work.
#[derive(Component, Reflect, Debug)]
#[reflect(Component)]
#[relationship(relationship_target = AgentWork)]
pub struct ForAgent(pub Entity);

/// The stage entities working for this agent.
#[derive(Component, Reflect, Debug)]
#[reflect(Component)]
#[relationship_target(relationship = ForAgent, linked_spawn)]
pub struct AgentWork(Vec<Entity>);

/// Inserted by the kernel in [`Stage::Admit`] on every effect spawned since
/// the last pass. Start starts only admitted effects.
#[derive(Component, Reflect, Debug, Default)]
#[component(storage = "SparseSet", on_add = moved::<Admitted>)]
#[reflect(Component, Default)]
pub struct Admitted;

/// When the kernel started the effect.
#[derive(Component, Clone, Copy, Debug)]
#[component(on_add = moved::<Started>)]
pub struct Started {
    /// The wall-clock time.
    pub at: SystemTime,
}

/// The effect's answer, applied by the kernel from its [`Decision`]. A
/// reviewer edits it in place (`Query<&mut Outcome, ReadyToSettle>`), and the
/// record keeps the first answer as its outcome and the edited one as the
/// reviewed one. Applied to a running effect, it cancels the handler. A
/// tool call's answer is its result: `Outcome::from(ToolResult)`.
///
/// The kernel owns both `on_add` and `on_insert` hooks on `Outcome` so any
/// installed [`Seal`] runs before `Add<Outcome>` and `Insert<Outcome>`
/// observers.
#[derive(Component, Clone, Debug)]
#[component(on_add = on_add_outcome, on_insert = answered)]
pub struct Outcome(pub Result<effect::Answered, ErrorReport>);

impl Outcome {
    /// A refusal for `why`, decided before the effect ran. A tool call's
    /// refusal reaches the model as the tool's refusal.
    pub fn refused(why: impl Into<String>) -> Self {
        Self(Err(ErrorReport::new(ErrorKind::Denied, why).refused()))
    }

    /// The response a model call answered with, if it did.
    pub fn completion(&self) -> Option<&CompletionResponse> {
        match &self.0 {
            Ok(effect::Answered::Completion(response)) => Some(response),
            _ => None,
        }
    }

    /// What a tool call answered this way returns to the model: its
    /// result, or the failure as an error result.
    pub fn tool_result(&self) -> ToolResult {
        self.0
            .clone()
            .and_then(effect::ToolCallRequest::unwrap)
            .unwrap_or_else(|report| ToolResult::failed(report.into()))
    }

    /// An answer of a kind of its own, rig-core's custom outcome with
    /// `payload`, such as a plugin's taking over a message.
    pub fn custom(payload: impl Into<serde_json::Value>) -> Self {
        Self(Ok(effect::Answered::Custom {
            payload: payload.into(),
        }))
    }
}

impl From<ToolResult> for Outcome {
    fn from(result: ToolResult) -> Self {
        Self(Ok(effect::Answered::ToolResult { result }))
    }
}

impl From<Result<effect::Answered, ErrorReport>> for Outcome {
    fn from(outcome: Result<effect::Answered, ErrorReport>) -> Self {
        Self(outcome)
    }
}

/// Where an effect's answer is decided before the kernel applies it, on
/// every effect: the first decision wins. Gates decide in Gate, and the
/// owner of an open effect decides whenever its work is done, through
/// `Query<&mut Decision>`, so Bevy sees two unordered deciders. The kernel
/// applies the decision as the effect's [`Outcome`] when the pass reaches
/// Start, unless the effect was answered meanwhile, and its record names
/// who decided (`EffectRecord::decided_by`); it stays decided afterwards.
/// An effect no one decided, such as a call every gate let run, records
/// no decider. Until then the effect is still [`ReadyToStart`] for the gates
/// after the one that decided: a gate that holds or asks checks
/// [`is_decided`](Self::is_decided) first.
#[derive(Component, Debug, Default)]
pub struct Decision(Option<(Outcome, Decider)>);

impl Decision {
    /// Decides `outcome` for `by`, such as `Decider::plugin("protected-paths")`,
    /// unless a decision was made; whether this one won.
    pub fn decide(&mut self, by: Decider, outcome: impl Into<Outcome>) -> bool {
        if self.0.is_some() {
            return false;
        }
        self.0 = Some((outcome.into(), by));
        true
    }

    /// The decision, if one was made.
    pub fn get(&self) -> Option<&Outcome> {
        self.0.as_ref().map(|(outcome, _)| outcome)
    }

    /// Who made the decision, if one was made.
    pub fn by(&self) -> Option<&Decider> {
        self.0.as_ref().map(|(_, by)| by)
    }

    /// Whether a decision was made.
    pub fn is_decided(&self) -> bool {
        self.0.is_some()
    }
}

/// What the effect's answer is if it is stopped before it answers, such as
/// a running command's output so far. Whoever runs the effect keeps it
/// current; the kernel answers with it, in place of "interrupted" or
/// "stopped", whenever it stops the effect: an
/// [`StopTurn`](super::agent::StopTurn), its turn failing or stopping,
/// its cancellation, and the app's exit, which logs it for the restart.
#[derive(Component, Clone, Debug)]
pub struct IfStopped(pub Outcome);

/// The cancellation of an effect's work, on each effect Start runs with a
/// handler, whose handler finds its [`CancelToken`] among its scopes, and
/// on each open tool's call, whose work reads [`token`](Self::token). The
/// kernel fires it before it drops the work: for the stop's
/// [`CancelReason`] when a stop or a cancellation settles the effect or
/// its stopped turn answers it, for [`CancelReason::ParentEnded`] when the
/// effect it is a `ChildOf` settles ([`despawn_open_children`]) or its
/// failed turn answers it, and for the exit's reason on every effect at
/// exit. Work that holds a [`CleanupGuard`](rig_core::tool::CleanupGuard)
/// then runs on as [`Draining`](super::tasks::Draining); other work is
/// dropped at once. The work of an effect that settles answered otherwise,
/// or superseded, is dropped without a cancel, so its guard grants no
/// cleanup.
#[derive(Component, Debug)]
pub struct CallCancel(pub(crate) CancelScope);

impl CallCancel {
    /// A scope that wakes the loop when its work drops its last cleanup
    /// guard.
    pub(crate) fn new(wake: Option<&Wake>) -> Self {
        match wake.cloned() {
            Some(wake) => Self(CancelScope::notifying(move || wake.wake())),
            None => Self(CancelScope::new()),
        }
    }

    /// The token the effect's work observes.
    pub fn token(&self) -> CancelToken {
        self.0.token()
    }
}

/// What a handler published beside its answer, on its effect once
/// answered, and recorded with it: a tool's facts, such as rig-core's
/// `FilesChanged` and `ExitStatus`, or a fact a layer of a model call's
/// handler published about the reply, such as an adapter's stream rewrite
/// ([`PublishedContext::insert`](rig_core::tool::PublishedContext::insert)).
/// Read a value with `published.0.get::<FilesChanged>()`.
#[derive(Component, Clone, Debug)]
pub struct Published(pub ToolResultContext);

/// The most bytes of JSON a call's published values may take together to
/// be kept with a conversation ([`Published::kept`]): room for the diff of
/// a large edit, while a value past it, such as the diff of a rewritten
/// generated file, is left out rather than grow the session by as much.
const MAX_KEPT_FACTS_BYTES: usize = 256 * 1024;

impl Published {
    /// These values as a conversation keeps them with the call's result
    /// ([`ToolResultContext::kept`]), in at most [`MAX_KEPT_FACTS_BYTES`]
    /// of JSON.
    pub(crate) fn kept(&self) -> ToolResultContext {
        self.0.kept(MAX_KEPT_FACTS_BYTES)
    }
}

/// Keeps the effect it names where it is: not started, or not settled. Any
/// entity can be a hold; despawn it, or remove this, to release it. Holds
/// add up: releasing one never releases another's, and every release wakes
/// the loop. A hold's `Name` says why it holds, such as `waiting for lease
/// on src/a.rs`, and the fronts show it.
#[derive(Component, Reflect, Debug)]
#[component(on_remove = moved::<HoldOf>)]
#[reflect(Component)]
#[relationship(relationship_target = Holds)]
pub struct HoldOf(pub Entity);

/// The holds on an effect, removed with the last one. Despawning the
/// effect despawns its holds.
#[derive(Component, Reflect, Debug)]
#[reflect(Component)]
#[relationship_target(relationship = HoldOf, linked_spawn)]
pub struct Holds(Vec<Entity>);

/// This effect is replaced by the one it names, such as a call retried on
/// another model, or each losing member of a race: it never starts, its
/// task is cancelled if it runs, and its outcome is never applied. It
/// settles at the next Commit, recorded as superseded. Any number of
/// effects may name one successor: a retry is
/// `commands.spawn(retry).add_related::<SupersededBy>(&[call])`, and each
/// loser of a race gets `insert(SupersededBy(winner))`. A successor without
/// an [`InReply`] inherits the first predecessor's position for attribution.
/// A tool that may make changes marks each original reply position it
/// answers at Start. Link replacements before dispatch and keep their
/// ordering constraints acyclic. An unlinked tool can need another Gate pass.
#[derive(Component, Reflect, Debug)]
#[component(on_add = superseded)]
#[reflect(Component)]
#[relationship(relationship_target = Supersedes)]
pub struct SupersededBy(pub Entity);

impl SupersededBy {
    pub fn successor(&self) -> Entity {
        self.0
    }
}

/// The effects this one replaces ([`SupersededBy`]).
#[derive(Component, Reflect, Debug)]
#[reflect(Component)]
#[relationship_target(relationship = SupersededBy)]
pub struct Supersedes(Vec<Entity>);

/// The effect was committed. It stays until the next frame's loop starts,
/// for `Added<Settled>` readers, then it is despawned.
#[derive(Component, Reflect, Debug, Default)]
#[component(storage = "SparseSet", on_add = moved::<Settled>)]
#[reflect(Component, Default)]
pub struct Settled;

/// When an effect carrying `M` is superseded, moves `M`, the hold the
/// effect keeps ([`HoldOf`]) and the owner it is a request of
/// ([`RequestOf`]) to the successor, so the plugin that owns the effect by
/// `M` takes the successor's outcome. The successor's hold and link are
/// inserted before the old ones are removed, so the held effect is never
/// unheld in between, and the owner never lets go of the request:
/// `app.add_observer(follow_successor::<Summarizing>)`.
pub fn follow_successor<M: Component>(
    superseded: On<Add<SupersededBy>>,
    owned: Query<(&SupersededBy, Option<&HoldOf>, Option<&RequestOf>), With<M>>,
    mut commands: Commands,
) {
    let old = superseded.entity;
    let Ok((by, hold, request)) = owned.get(old) else {
        return;
    };
    let new = by.successor();
    let held = hold.map(|&HoldOf(held)| held);
    let owner = request.map(|&RequestOf(owner)| owner);
    commands.queue(move |world: &mut World| {
        let Ok(mut to) = world.get_entity_mut(new) else {
            return;
        };
        if let Some(held) = held {
            to.insert(HoldOf(held));
        }
        if let Some(owner) = owner {
            to.insert(RequestOf(owner));
        }
        let Ok(mut from) = world.get_entity_mut(old) else {
            return;
        };
        let marker = from.take::<M>();
        if held.is_some() {
            from.remove::<HoldOf>();
        }
        if owner.is_some() {
            from.remove::<RequestOf>();
        }
        if let (Some(marker), Ok(mut to)) = (marker, world.get_entity_mut(new)) {
            to.insert(marker);
        }
    });
}

/// When an effect settles, despawns its `ChildOf` children carrying `M`
/// that are still open, such as a request a gate holds when a stop ends
/// the call that made it: each is recorded as cancelled, which ends
/// whatever held it. First each one's [`CallCancel`], and that of every
/// open effect below it, fires for [`CancelReason::ParentEnded`].
/// `app.add_observer(despawn_open_children::<TaskCall>)`.
pub fn despawn_open_children<M: Component>(
    settled: On<Add<Settled>>,
    children: Query<&Children>,
    open: Query<(), (With<M>, Without<Settled>)>,
    mut commands: Commands,
) {
    let children = children.get(settled.entity).into_iter().flatten();
    for &child in children.filter(|&&child| open.contains(child)) {
        commands.queue(move |world: &mut World| end_open(world, child));
    }
}

/// Cancels the work of `child` and of every open effect below it for
/// [`CancelReason::ParentEnded`], then despawns `child`, and with it those
/// below, unless `child` settled since its parent did. Each entity is
/// visited once, so `ChildOf` edges that loop end.
fn end_open(world: &mut World, child: Entity) {
    if world.get::<Settled>(child).is_some() {
        return;
    }
    let mut seen = HashSet::new();
    let mut below = vec![child];
    while let Some(entity) = below.pop() {
        if !seen.insert(entity) {
            continue;
        }
        let Ok(effect) = world.get_entity(entity) else {
            continue;
        };
        below.extend(effect.get::<Children>().into_iter().flatten().copied());
        if effect.contains::<Effect>() && !effect.contains::<Settled>() {
            stop_running(world, entity, Some(CancelReason::ParentEnded));
        }
    }
    if let Ok(child) = world.get_entity_mut(child) {
        child.despawn();
    }
}

/// The record of every effect that settled or was cancelled, in settle
/// order, and of the dispatches nested in their handlers. Only effects of a
/// kind the kernel knows, such as an [`EffectRequest`], have a record.
///
/// When a [`Seal`] is installed, the kernel publishes sealed copies through
/// [`EffectRecorded::publish`] so live readers in any schedule see them
/// sealed, while keeping raw copies private until `Last` re-redacts them
/// before persistence. A plugin writing its own records can call
/// [`EffectRecorded::publish`] to get the same protection; writing the message
/// directly bypasses the early seal until `Last`.
#[derive(Message, Clone, Debug)]
pub struct EffectRecorded(pub EffectRecord);

impl EffectRecorded {
    /// Writes `record` as an [`EffectRecorded`] message. When a [`Seal`] is
    /// installed, live readers see the sealed copy immediately while the
    /// kernel keeps the raw copy private until [`RecordSealer::reseal`]
    /// redacts it in `Last`.
    pub fn publish(mut world: DeferredWorld, mut record: EffectRecord) {
        let Some(seal) = world.get_resource::<Seal>().cloned() else {
            world.write_message(Self(record));
            return;
        };
        let raw = record.clone();
        (seal.record)(&mut record);
        let oldest = world
            .get_resource::<Messages<Self>>()
            .map(Messages::oldest_message_count);
        if let Some(id) = world.write_message(Self(record)) {
            seal.keep_raw(id.id, raw, oldest);
        }
    }
}

/// Hides sensitive data from plugins before they can read it. `outcome` runs
/// on each [`Outcome`] as it is added or replaced, before any `Add` or
/// `Insert` observer, with `None` keeping it. `record` runs on each
/// [`EffectRecorded`] the kernel writes or [`publish`](EffectRecorded::publish)es
/// so live readers see it sealed while the kernel keeps a private raw copy for
/// the `Last` redaction pass. One per app; a redaction plugin installs it with
/// [`Seal::new`].
#[derive(Resource, Clone)]
pub struct Seal {
    outcome: Arc<dyn Fn(&Outcome) -> Option<Outcome> + Send + Sync>,
    record: Arc<dyn Fn(&mut EffectRecord) + Send + Sync>,
    raw: Arc<Mutex<BTreeMap<usize, EffectRecord>>>,
}

impl Seal {
    /// Creates a [`Seal`] resource and its paired [`RecordSealer`]. Insert the
    /// `Seal` as a resource so the kernel seals outcomes and published
    /// records, and keep the `RecordSealer` private to re-redact published
    /// records from their raw copies in `Last`.
    pub fn new(
        outcome: Arc<dyn Fn(&Outcome) -> Option<Outcome> + Send + Sync>,
        record: Arc<dyn Fn(&mut EffectRecord) + Send + Sync>,
    ) -> (Self, RecordSealer) {
        let raw = Arc::new(Mutex::new(BTreeMap::new()));
        let seal = Self {
            outcome,
            record: Arc::clone(&record),
            raw: Arc::clone(&raw),
        };
        let sealer = RecordSealer { record, raw };
        (seal, sealer)
    }

    /// Applies the outcome seal to `outcome`; `None` keeps it as given.
    pub fn seal_outcome(&self, outcome: &Outcome) -> Option<Outcome> {
        (self.outcome)(outcome)
    }

    /// Applies the record seal to `record` in place.
    pub fn seal_record(&self, record: &mut EffectRecord) {
        (self.record)(record);
    }

    fn keep_raw(&self, id: usize, record: EffectRecord, oldest: Option<usize>) {
        let mut raw = self.raw.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(oldest) = oldest {
            prune_before(&mut raw, oldest);
        }
        raw.insert(id, record);
    }
}

/// Paired handle returned by [`Seal::new`] that lets the installing plugin
/// re-redact published [`EffectRecorded`] messages from the kernel's private
/// raw copies in `Last` without exposing raw records to callers.
pub struct RecordSealer {
    record: Arc<dyn Fn(&mut EffectRecord) + Send + Sync>,
    raw: Arc<Mutex<BTreeMap<usize, EffectRecord>>>,
}

impl RecordSealer {
    /// Re-redacts every unread [`EffectRecorded`] message from `cursor`.
    /// Records published through [`EffectRecorded::publish`] are redacted
    /// fresh from their private raw copies, which are then dropped; records
    /// written directly to `Messages<EffectRecorded>` are redacted in place.
    pub fn reseal(
        &self,
        records: &mut Messages<EffectRecorded>,
        cursor: &mut MessageCursor<EffectRecorded>,
    ) {
        let oldest = records.oldest_message_count();
        for (EffectRecorded(record), id) in cursor.read_mut_with_id(records) {
            let raw = {
                let mut map = self.raw.lock().unwrap_or_else(PoisonError::into_inner);
                prune_before(&mut map, oldest);
                map.remove(&id.id)
            };
            match raw {
                Some(mut raw) => {
                    (self.record)(&mut raw);
                    *record = raw;
                }
                None => {
                    (self.record)(record);
                }
            }
        }
        let mut map = self.raw.lock().unwrap_or_else(PoisonError::into_inner);
        prune_before(&mut map, oldest);
    }
}

/// Drops raw copies for message ids evicted from `Messages<EffectRecorded>`.
fn prune_before(raw: &mut BTreeMap<usize, EffectRecord>, oldest: usize) {
    while raw.first_key_value().is_some_and(|(&id, _)| id < oldest) {
        raw.pop_first();
    }
}

/// On a call of a model's reply that waits for an earlier call of that
/// reply it must not run beside ([`Footprint`]) to settle. The kernel sets
/// and clears its waits when [`Stage::Gate`] opens. Link changes can add
/// waits at [`Stage::Start`]. Removing a tool's wait after Gate opens
/// gives it another Gate pass before it can start.
#[derive(Component, Reflect, Debug, Default)]
#[component(storage = "SparseSet", on_discard = released_wait, on_remove = wait_removed)]
#[reflect(Component, Default)]
pub struct Waiting;

/// Identifies waits the kernel can release even after a replacement loses
/// its last reply position. A plugin can put `Waiting` on its own effect.
#[derive(Component)]
#[component(storage = "SparseSet")]
pub(crate) struct ReplyWait;

fn released_wait(mut world: DeferredWorld, context: HookContext) {
    if world.get::<ReplyWait>(context.entity).is_some() {
        world
            .commands()
            .entity(context.entity)
            .try_remove::<ReplyWait>();
    }
}

fn wait_removed(mut world: DeferredWorld, context: HookContext) {
    if let Some(mut passes) = world.get_resource_mut::<Passes>() {
        passes.released.insert(context.entity);
        passes.moved::<Waiting>(context.entity);
    }
}

/// Calls eligible for a gate decision, including the kernel's fallbacks
/// for interrupted and waiting calls.
#[derive(QueryFilter)]
pub(crate) struct PendingDecision {
    _admitted: With<Admitted>,
    _started: Without<Started>,
    _outcome: Without<Outcome>,
    _holds: Without<Holds>,
    _settled: Without<Settled>,
}

/// A gate's filter. Matches [`Admitted`] effects without [`Waiting`],
/// [`Started`], [`Outcome`], [`Holds`], [`Settled`], [`SupersededBy`] or
/// [`Interrupted`].
#[derive(QueryFilter)]
pub struct ReadyToStart {
    _pending: PendingDecision,
    _waiting: Without<Waiting>,
    _superseded_by: Without<SupersededBy>,
    _interrupted: Without<Interrupted>,
}

/// A reviewer's filter. Matches [`Outcome`] without [`Holds`] or [`Settled`];
/// it matches on every pass until Commit settles the effect, so a reviewer
/// edits once, keeping a marker on what it edited.
#[derive(QueryFilter)]
pub struct ReadyToSettle {
    _outcome: With<Outcome>,
    _holds: Without<Holds>,
    _settled: Without<Settled>,
}

/// Matches [`ToolRequest`] without [`ModelRequest`], [`Incoming`] or
/// [`EffectRequest`]. These exclusions let Bevy prove that queries for
/// different kinds of effects can write the same component in one system.
#[derive(QueryFilter)]
pub struct ToolCalls {
    _tool_request: With<ToolRequest>,
    _model_request: Without<ModelRequest>,
    _incoming: Without<Incoming>,
    _effect_request: Without<EffectRequest>,
}

/// Model calls whose request is built. Matches [`ModelRequest`] without
/// [`ToolRequest`], [`Incoming`] or [`EffectRequest`].
#[derive(QueryFilter)]
pub struct ModelCalls {
    _model_request: With<ModelRequest>,
    _tool_request: Without<ToolRequest>,
    _incoming: Without<Incoming>,
    _effect_request: Without<EffectRequest>,
}

/// Messages on their way to an agent. Matches [`Incoming`] without
/// [`ToolRequest`], [`ModelRequest`] or [`EffectRequest`].
#[derive(QueryFilter)]
pub struct IncomingMessages {
    _incoming: With<Incoming>,
    _tool_request: Without<ToolRequest>,
    _model_request: Without<ModelRequest>,
    _effect_request: Without<EffectRequest>,
}

/// Plugins' own effects. Matches [`EffectRequest`] without [`ToolRequest`],
/// [`ModelRequest`] or [`Incoming`]. A system for one kind of plugin effect
/// also names its marker, such as `With<Ask>`.
#[derive(QueryFilter)]
pub struct PluginEffects {
    _effect_request: With<EffectRequest>,
    _tool_request: Without<ToolRequest>,
    _model_request: Without<ModelRequest>,
    _incoming: Without<Incoming>,
}

// Deriving QueryFilter computes IS_ARCHETYPAL but does not implement the
// marker Bevy requires for exact iterator lengths. Check its precondition.
const _: () = {
    assert!(ReadyToStart::IS_ARCHETYPAL);
    assert!(ReadyToSettle::IS_ARCHETYPAL);
    assert!(ToolCalls::IS_ARCHETYPAL);
    assert!(ModelCalls::IS_ARCHETYPAL);
    assert!(IncomingMessages::IS_ARCHETYPAL);
    assert!(PluginEffects::IS_ARCHETYPAL);
    assert!(Due::IS_ARCHETYPAL);
};

impl ArchetypeFilter for ReadyToStart {}
impl ArchetypeFilter for ReadyToSettle {}
impl ArchetypeFilter for ToolCalls {}
impl ArchetypeFilter for ModelCalls {}
impl ArchetypeFilter for IncomingMessages {}
impl ArchetypeFilter for PluginEffects {}
impl ArchetypeFilter for Due {}

/// How many passes a frame runs at most.
const MAX_PASSES: usize = 16;

/// The loop's bookkeeping.
#[derive(Resource, Default)]
struct Passes {
    /// Bumped by the hooks whenever a stage entity moves.
    moved: u64,
    /// `moved` when the loop last ended quiet.
    quiet_at: u64,
    /// Whether the final pass of the last frame had a stage failure, so the
    /// next frame retries blocked work without waiting for another move.
    blocked: bool,
    /// What moved last, for the warning when the loop does not settle.
    last: Option<(&'static str, Entity)>,
    /// Waits removed since the gates could first see this pass's candidates.
    released: EntityHashSet,
    /// The failed systems already named in a notice.
    noticed: HashSet<String>,
}

thread_local! {
    /// The stage running on this thread, for the error handler.
    static STAGE: Cell<Option<Stage>> = const { Cell::new(None) };
    /// The systems that failed this pass.
    static FAILED: RefCell<Vec<Failure>> = const { RefCell::new(Vec::new()) };
    /// The app's error handler, which the kernel's forwards to.
    static APP_HANDLER: Cell<Option<ErrorHandler>> = const { Cell::new(None) };
}

/// Adds the stages, the loop and their bookkeeping.
pub(crate) fn build(app: &mut App) {
    app.init_resource::<Passes>()
        .add_message::<EffectRecorded>()
        .add_message::<StreamDelta>()
        .edit_schedule(BetweenStages, super::single_threaded)
        .edit_schedule(AgentPass, |pass| {
            super::single_threaded(pass);
            if cfg!(debug_assertions) {
                // Unordered systems writing the same data in one stage are
                // reported, as their order is meaningless: two deciders, two
                // reviewers. Holds and spawns go through Commands, which
                // Bevy does not see, and need no order.
                pass.set_build_settings(ScheduleBuildSettings {
                    ambiguity_detection: LogLevel::Warn,
                    ..Default::default()
                });
            }
        })
        .configure_sets(
            AgentPass,
            (
                Enter(Stage::Arrive),
                Stage::Arrive,
                Enter(Stage::Review),
                Stage::Review,
                Enter(Stage::Commit),
                Stage::Commit,
                Enter(Stage::Admit),
                Stage::Admit,
                Enter(Stage::Prepare),
                Stage::Prepare,
                Enter(Stage::Gate),
                GateSystems::FromRecord,
                Stage::Gate,
                GateSystems::After,
                GateSystems::Fallback,
                Enter(Stage::Start),
                Stage::Start,
            )
                .chain(),
        )
        .configure_sets(
            AgentPass,
            (
                (
                    PrepareSystems::Input,
                    PrepareSystems::Compose,
                    PrepareSystems::Edit,
                    PrepareSystems::Adapt,
                    PrepareSystems::AdaptOutermost,
                    PrepareSystems::Fit,
                )
                    .chain()
                    .in_set(Stage::Prepare),
                (ReviewSystems::Edit, ReviewSystems::Act)
                    .chain()
                    .in_set(Stage::Review),
            ),
        )
        .add_systems(
            AgentPass,
            super::tools::keep_within_parents.in_set(Enter(Stage::Admit)),
        )
        .add_systems(
            AgentPass,
            // Its own stage's systems see the forks it made.
            make_forks
                .run_if(any_with_component::<Forking>)
                .after(Enter(Stage::Arrive))
                .before(Stage::Arrive),
        )
        .configure_sets(
            AgentPass,
            (
                Stage::Review,
                Stage::Commit,
                Stage::Admit,
                Stage::Prepare,
                GateSystems::FromRecord,
                Stage::Gate,
                GateSystems::After,
                GateSystems::Fallback,
                Stage::Start,
            )
                .distributive_run_if(moved_since_quiet),
        )
        .add_systems(
            AgentPass,
            (
                (finish::<With<Effect>>, stream_partials, judge_failures)
                    .chain()
                    .in_set(Stage::Arrive),
                (
                    stop_calls,
                    back_off.run_if(passed(Stage::Review)),
                    write_unstreamed.run_if(passed(Stage::Review)),
                    settle,
                    report_detached,
                    commit_replies,
                    end_turns.run_if(passed(Stage::Review)),
                    commit_turn_calls,
                )
                    .chain()
                    .in_set(Stage::Commit),
                (complete_calls, admit, carry_on_called, build_requests)
                    .chain()
                    .in_set(Stage::Admit),
                route_calls
                    .in_set(Stage::Prepare)
                    .after(PrepareSystems::Edit)
                    .before(PrepareSystems::Adapt),
                (
                    answer_unprepared,
                    compute_footprints.run_if(moved_since_quiet),
                    wait_in_order.run_if(moved_since_quiet),
                    |mut passes: ResMut<Passes>| passes.released.clear(),
                )
                    .chain()
                    .in_set(Enter(Stage::Gate)),
                refuse_calls
                    .after(GateSystems::FromRecord)
                    .before(Stage::Gate)
                    .run_if(moved_since_quiet),
                stop_restored.after(Stage::Gate).before(GateSystems::After),
                (answer_interrupted, settle_unsent)
                    .chain()
                    .in_set(GateSystems::Fallback),
                apply_decisions.in_set(Enter(Stage::Start)),
                (accept.run_if(passed(Stage::Gate)), carry_on_accepted, start)
                    .chain()
                    .in_set(Stage::Start),
            ),
        )
        .add_systems(
            Update,
            (
                run_passes
                    .run_if(any_match_filter::<Or<(With<Effect>, With<Turn>, With<Forking>)>>),
                // In a frame with no pass too, for what came before the loop.
                |world: &mut World| {
                    world.try_run_schedule(BetweenStages).ok();
                },
            )
                .chain()
                .in_set(AgentLoop),
        );
    for stage in Stage::ALL {
        app.add_systems(AgentPass, entering(stage).in_set(Enter(stage)));
    }
    // The conversations changed are saved between the stages, so a
    // `ConversationChanged` reader in a later stage of the pass sees the change, and
    // at the end of the pass; each save keeps followed components with
    // their lines (`SaveConversations`).
    let mut after: Option<InternedSystemSet> = None;
    for stage in Stage::ALL {
        let save = save_in_pass.before(Enter(stage));
        match after {
            Some(after) => app.add_systems(AgentPass, save.after(after)),
            None => app.add_systems(AgentPass, save),
        };
        after = Some(match stage {
            Stage::Gate => GateSystems::Fallback.intern(),
            stage => stage.intern(),
        });
    }
    app.add_systems(AgentPass, save_in_pass.after(Stage::Start));
}

/// Runs [`BetweenStages`], then saves the agent conversations changed since
/// it last ran, so a change made in a stage is announced to the later
/// stages of the pass; one that saved any counts as a move, so the loop
/// runs another pass, where the earlier stages see it too.
fn save_in_pass(world: &mut World) {
    world.try_run_schedule(BetweenStages).ok();
    if let Some(agent) = save_now(world)
        && let Some(mut passes) = world.get_resource_mut::<Passes>()
    {
        passes.moved::<Conversation>(agent);
    }
}

impl Passes {
    fn moved<C: Component>(&mut self, entity: Entity) {
        self.moved = self.moved.wrapping_add(1);
        self.last = Some((std::any::type_name::<C>(), entity));
    }
}

/// The marker system that opens `stage`.
fn entering(stage: Stage) -> impl Fn() + Clone + Send + Sync + 'static {
    move || STAGE.set(Some(stage))
}

/// Whether anything moved since the loop last ended quiet, or the last frame
/// ended blocked by a stage failure: the stages after Arrive have nothing to
/// do otherwise.
fn moved_since_quiet(passes: Res<Passes>) -> bool {
    passes.moved != passes.quiet_at || passes.blocked
}

/// Despawns what settled last frame, but the calls of a reply still
/// running, then runs passes until one moves nothing, with zero time steps
/// after the first, and the kernel's error handler in place of the app's.
fn run_passes(world: &mut World, settled: &mut QueryState<Entity, With<Settled>>) {
    let done: Vec<Entity> = settled
        .iter(world)
        .filter(|&entity| !keeps_settled(world, entity))
        .collect();
    for entity in done {
        // A settled effect may go with its parent.
        world.try_despawn(entity).ok();
    }
    let mut clocks = None;
    let app_handler = world.get_resource::<FallbackErrorHandler>().copied();
    APP_HANDLER.set(Some(world.fallback_error_handler()));
    world.insert_resource(FallbackErrorHandler(fail_closed));
    let mut blocked = false;
    let quiet = world.try_schedule_scope(AgentPass, |world, pass| {
        (0..MAX_PASSES).any(|n| {
            if n == 1 {
                clocks = Some((
                    zero_step::<()>(world),
                    zero_step::<Real>(world),
                    zero_step::<Virtual>(world),
                ));
            }
            FAILED.with_borrow_mut(Vec::clear);
            let before = moves(world);
            pass.run(world);
            blocked = FAILED.with_borrow(|failed| !failed.is_empty());
            moves(world) == before
        })
    });
    STAGE.set(None);
    FAILED.with_borrow_mut(Vec::clear);
    APP_HANDLER.set(None);
    match app_handler {
        Some(handler) => world.insert_resource(handler),
        None => {
            world.remove_resource::<FallbackErrorHandler>();
        }
    }
    if let Some((time, real, virtual_time)) = clocks {
        put_back(world, time);
        put_back(world, real);
        put_back(world, virtual_time);
    }
    let Some(mut passes) = world.get_resource_mut::<Passes>() else {
        return;
    };
    passes.blocked = blocked;
    match quiet {
        Ok(true) => passes.quiet_at = passes.moved,
        Ok(false) => match passes.last {
            Some((what, entity)) => warn!(
                "the agent loop still moved after {MAX_PASSES} passes; the last change: {what} \
                 on {entity}"
            ),
            None => warn!("the agent loop still moved after {MAX_PASSES} passes"),
        },
        Err(_) => {}
    }
}

/// The counter of moves.
fn moves(world: &World) -> u64 {
    world
        .get_resource::<Passes>()
        .map_or(0, |passes| passes.moved)
}

/// Steps the clock `Time<T>` by zero (the same elapsed time, a zero
/// delta), and returns it as it was, to put back after the passes. A change
/// a stage system makes to a clock after the first pass, such as a pause,
/// is lost then.
fn zero_step<T: Default + Copy + Send + Sync + 'static>(world: &mut World) -> Option<Time<T>> {
    let mut time = world.get_resource_mut::<Time<T>>()?;
    let was = *time;
    time.advance_by(Duration::ZERO);
    Some(was)
}

/// Puts back a clock [`zero_step`] took.
fn put_back<T: Default + Copy + Send + Sync + 'static>(world: &mut World, was: Option<Time<T>>) {
    if let (Some(was), Some(mut time)) = (was, world.get_resource_mut::<Time<T>>()) {
        *time = was;
    }
}

/// The error handler during the passes: notes a system that failed in a
/// stage, then hands the error to the app's handler.
fn fail_closed(error: BevyError, context: ErrorContext) {
    let in_system = matches!(
        context,
        ErrorContext::System { .. } | ErrorContext::RunCondition { .. }
    );
    if in_system && let Some(stage) = STAGE.get() {
        let message = error.to_string();
        let failure = Failure {
            stage,
            system: context.to_string(),
            error: message.lines().next().unwrap_or_default().to_owned(),
        };
        FAILED.with_borrow_mut(|failed| failed.push(failure));
    }
    let handler = APP_HANDLER
        .get()
        .unwrap_or(FallbackErrorHandler::default().0);
    handler(error, context);
}

/// A system that failed in a stage.
#[derive(Clone)]
pub(crate) struct Failure {
    stage: Stage,
    /// Which system, as Bevy names it: "System `name` failed".
    system: String,
    /// The first line of its error.
    error: String,
}

/// The first system that failed in `stage` this pass.
pub(crate) fn failed_in(stage: Stage) -> Option<Failure> {
    FAILED.with_borrow(|failed| failed.iter().find(|failed| failed.stage == stage).cloned())
}

/// Whether no system failed in `stage` this pass: a run condition, read
/// right before its system because the pass runs single-threaded.
fn passed(stage: Stage) -> impl Fn() -> bool + Clone {
    move || failed_in(stage).is_none()
}

/// The notice that a system failed and what that closed, once per system
/// and stage.
fn closed(passes: &mut Passes, failure: Failure, what: &str) -> Option<Notice> {
    let Failure {
        stage,
        system,
        error,
    } = failure;
    let text = format!("{system} in {stage:?} ({error}): {what}.");
    passes
        .noticed
        .insert(format!("{stage:?} {system}"))
        .then(|| Notice::error(None, text))
}

/// Counts a move of a stage entity, by the component `C`.
pub(crate) fn moved<C: Component>(mut world: DeferredWorld, context: HookContext) {
    if let Some(mut passes) = world.get_resource_mut::<Passes>() {
        passes.moved::<C>(context.entity);
    }
}

/// Gives the successor of a call of a reply the call's place
/// ([`InReply`]), and each successor after it that has none, as a chain
/// may be linked from its end; and counts the move.
fn superseded(mut world: DeferredWorld, context: HookContext) {
    let next = |world: &DeferredWorld, effect: Entity| {
        world
            .get::<SupersededBy>(effect)
            .map(SupersededBy::successor)
    };
    if let Some(&place) = world.get::<InReply>(context.entity) {
        let mut chain = Vec::new();
        let mut at = next(&world, context.entity);
        while let Some(successor) = at.filter(|s| !chain.contains(s)) {
            if world.get::<InReply>(successor).is_some() {
                break;
            }
            chain.push(successor);
            at = next(&world, successor);
        }
        for successor in chain {
            world.commands().entity(successor).try_insert_if_new(place);
        }
    }
    moved::<SupersededBy>(world, context);
}

/// Gives a new effect its id, and its parent from the effect it is a
/// `ChildOf`.
fn take_id(mut world: DeferredWorld, context: HookContext) {
    let entity = context.entity;
    let id = world.get_resource::<Effects>().map(Effects::next_id);
    let parent = world
        .get::<ChildOf>(entity)
        .and_then(|of| world.get::<Effect>(of.parent()))
        .map(Effect::id);
    if let Some(mut effect) = world.get_mut::<Effect>(entity) {
        if let Some(id) = id {
            effect.id = id;
        }
        if effect.parent.is_none() {
            effect.parent = parent;
        }
    }
    moved::<Effect>(world, context);
}

/// Records an effect despawned before it settled as cancelled.
fn record_unsettled(world: DeferredWorld, context: HookContext) {
    if world.get::<Settled>(context.entity).is_some() {
        return;
    }
    if let Some(record) = assemble(&world, context.entity, Some(Disposition::Cancelled)) {
        EffectRecorded::publish(world, record);
    }
}

/// Passes an outcome as it is inserted through the app's [`Seal`], leaving
/// its change ticks so the seal never reads as a review. Returns the tick and
/// unsealed answer when the seal rewrote it.
fn seal_outcome(
    mut world: DeferredWorld,
    context: HookContext,
) -> Option<(Tick, Result<effect::Answered, ErrorReport>)> {
    let sealed = world
        .get_resource::<Seal>()
        .zip(world.get::<Outcome>(context.entity))
        .and_then(|(seal, outcome)| (seal.outcome)(outcome));
    let sealed = sealed?;
    let mut outcome = world.get_mut::<Outcome>(context.entity)?;
    let tick = outcome.last_changed();
    let raw = std::mem::replace(&mut outcome.bypass_change_detection().0, sealed.0);
    Some((tick, raw))
}

/// Seals a newly added [`Outcome`] before any `Add<Outcome>` observer runs,
/// keeping its unsealed answer private on [`Effect`] for `Last` record
/// redaction.
fn on_add_outcome(mut world: DeferredWorld, context: HookContext) {
    let entity = context.entity;
    let unsealed = seal_outcome(world.reborrow(), context);
    let started = world.get::<Started>(entity).is_some();
    let running = world.get::<Running>(entity).is_some();
    if let Some(mut effect) = world.get_mut::<Effect>(entity) {
        effect.adding_outcome = true;
        if effect.first_answer.is_none()
            && let Some((_, raw)) = &unsealed
        {
            let how = match (started, running) {
                (false, _) => Disposition::AnsweredBeforeStart,
                (true, true) => Disposition::AnsweredWhileRunning,
                (true, false) => Disposition::Ran,
            };
            effect.first_answer = Some((how, raw.clone()));
        }
        effect.unsealed_outcome = unsealed;
    }
}

/// Seals an outcome again, as an `Add` observer or a replacement insert may
/// have brought one unsealed, then notes how an effect's first answer came,
/// and keeps it for the record.
fn answered(mut world: DeferredWorld, context: HookContext) {
    let entity = context.entity;
    let unsealed = seal_outcome(world.reborrow(), context);
    let started = world.get::<Started>(entity).is_some();
    let running = world.get::<Running>(entity).is_some();
    let current = world
        .get::<Effect>(entity)
        .filter(|effect| effect.first_answer.is_none())
        .and_then(|_| world.get::<Outcome>(entity))
        .map(|outcome| outcome.0.clone());
    if let Some(mut effect) = world.get_mut::<Effect>(entity) {
        let from_add = std::mem::take(&mut effect.adding_outcome);
        if effect.first_answer.is_none()
            && let Some(first) = unsealed.as_ref().map(|(_, raw)| raw.clone()).or(current)
        {
            let how = match (started, running) {
                (false, _) => Disposition::AnsweredBeforeStart,
                (true, true) => Disposition::AnsweredWhileRunning,
                (true, false) => Disposition::Ran,
            };
            effect.first_answer = Some((how, first));
        }
        if !from_add || unsealed.is_some() {
            effect.unsealed_outcome = unsealed;
        }
    }
    moved::<Outcome>(world, context);
}

/// Applies each new decision as its effect's [`Outcome`], in the order the
/// effects were spawned, unless it was answered meanwhile. The decision
/// stays, so it still reads as decided.
fn apply_decisions(
    decided: Query<
        (Entity, &Effect, &Decision),
        (Changed<Decision>, Without<Outcome>, Without<Settled>),
    >,
    mut commands: Commands,
) {
    let mut decided: Vec<(EffectId, Entity)> = decided
        .iter()
        .filter(|(_, _, decision)| decision.is_decided())
        .map(|(entity, effect, _)| (effect.id(), entity))
        .collect();
    decided.sort_unstable();
    for (_, entity) in decided {
        commands.entity(entity).queue_silenced(apply_decision);
    }
}

/// Applies the effect's decision unless it was answered or settled meanwhile.
pub(crate) fn apply_decision(mut effect: EntityWorldMut) {
    if effect.contains::<Settled>() || effect.contains::<Outcome>() {
        return;
    }
    let decided = effect
        .get::<Decision>()
        .and_then(|decision| decision.0.clone());
    let Some((outcome, by)) = decided else {
        return;
    };
    if let Some(mut record) = effect.get_mut::<Effect>() {
        record.decided_by = Some(by);
    }
    effect.insert(outcome);
}

/// Admits every effect spawned since the last pass.
fn admit(
    new: Query<Entity, (With<Effect>, Without<Admitted>, Without<Settled>)>,
    mut commands: Commands,
) {
    for entity in &new {
        commands.entity(entity).try_insert(Admitted);
    }
}

/// After a Prepare system failed, answers what was admitted this pass with
/// an error: its preparation is unknown, and edits do not run twice.
fn answer_unprepared(
    admitted: Query<Entity, Added<Admitted>>,
    mut passes: ResMut<Passes>,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    let Some(failure) = failed_in(Stage::Prepare) else {
        return;
    };
    let why = format!("{} in Prepare: {}", failure.system, failure.error);
    for entity in &admitted {
        let failed = ErrorReport::new(ErrorKind::Internal, why.clone());
        commands
            .entity(entity)
            .try_insert_if_new(Outcome(Err(failed)));
    }
    let what = "what it admitted is answered with an error";
    notices.write_batch(closed(&mut passes, failure, what));
}

/// Starts every admitted, unheld, unanswered, undecided effect, unless a
/// Gate system failed this pass: an effect request with a handler is
/// dispatched on the kernel's recorded path, a model call and a tool call
/// as [`Adapted`] and [`ToolStarts`] say, and any other effect stays
/// open.
fn start(
    mut ready: Query<StartItem, ReadyToStart>,
    agents: Query<&AgentId>,
    (turns, replies): (
        Query<(&TurnOf, &Turn, &Calls, Option<&TurnOutcome>)>,
        Query<ReplyCall, With<Decision>>,
    ),
    (changed, mut removed, waiting): (
        Query<(), Changed<SupersededBy>>,
        RemovedComponents<SupersededBy>,
        Query<
            (Entity, &Decision, Option<&CallOf>),
            (
                WaitingCall,
                With<Admitted>,
                Without<Holds>,
                Without<Interrupted>,
                Without<Incoming>,
            ),
        >,
    ),
    tools: ToolStarts,
    effects: Res<Effects>,
    wake: Res<Wake>,
    log: Res<SessionLog>,
    mut saving: ParamSet<(Drain, Query<&mut Conversation>)>,
    mut passes: ResMut<Passes>,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    if let Some(failure) = failed_in(Stage::Gate) {
        if !ready.is_empty() {
            let what = "nothing started this pass";
            notices.write_batch(closed(&mut passes, failure, what));
        }
        return;
    }
    let stopping = |of: Option<&CallOf>| {
        of.and_then(|of| turns.get(of.0).ok())
            .is_some_and(|(_, _, _, ending)| ending.is_some_and(TurnOutcome::is_stopping))
    };
    let at = SystemTime::now();
    // In the order they were spawned, such as a reply's calls in call order.
    // Messages are accepted before. An effect decided since the decisions
    // were applied, such as by an observer of an answer they applied, is
    // answered by the next pass's.
    let unlinked: EntityHashSet = removed.read().collect();
    let mut ready: Vec<_> = ready
        .iter_mut()
        .filter(|item| !item.message && !item.decision.is_decided() && !stopping(item.of))
        .filter(|item| {
            // A link or wait can hide a call from every gate. Releasing a
            // hold, by contrast, can be a coordinator's approval.
            if item.tool.is_some() && unlinked.contains(&item.entity) {
                passes.moved::<SupersededBy>(item.entity);
                return false;
            }
            item.tool.is_none() || !passes.released.contains(&item.entity)
        })
        .collect();
    // Changing an earlier slot or releasing a plugin's wait can expose a
    // conflict. Filter before writing any start marks, not via deferred commands.
    let recheck = !passes.released.is_empty() || !unlinked.is_empty() || !changed.is_empty();
    let replacements = ready
        .iter()
        .filter(|item| item.supersedes && item.tool.is_some() && changes(true, item.footprint))
        .map(|item| item.entity);
    let mut order = reply_order(&turns, &replies, recheck, replacements, &mut commands);
    if recheck || ready.iter().any(|item| item.tool.is_some()) {
        order
            .blocked
            .extend(reply_calls_if(&turns, &replies, |_, ending| {
                ending.is_some_and(TurnOutcome::is_stopping)
            }));
        ready.retain(|item| !order.blocked.contains(&item.entity));
    }
    // Replacing a link need not fire its add hook. Give a newly free
    // call a Gate pass instead of starting it unseen.
    if recheck
        && let Some((entity, ..)) = waiting.iter().find(|(entity, decision, of)| {
            !decision.is_decided() && !stopping(*of) && !order.blocked.contains(entity)
        })
    {
        passes.moved::<Waiting>(entity);
    }
    ready.sort_unstable_by_key(|item| item.effect.id());
    // Before an effect that may change something starts, the reply and
    // a mark for each original call this effect answers are written
    // to the store (not yet synced to disk). When they cannot be, no such
    // effect starts: a restart could not tell that it may have run. An
    // effect of no reply has no place to mark, but it too waits for that
    // write.
    let mut changing = ready
        .iter()
        .filter(|item| changes(item.tool.is_some(), item.footprint))
        .peekable();
    let mut unsaved = None;
    if changing.peek().is_some() {
        // Keep effect order even when one winner answers several slots.
        let starts = changing
            .filter(|item| item.tool.is_some())
            .flat_map(|item| {
                let slots = order.replacements.get(&item.entity);
                let direct = item
                    .original
                    .filter(|_| slots.is_none())
                    .and_then(|original| {
                        let (&TurnOf(agent), state, ..) = turns.get(item.of?.0).ok()?;
                        (state.reply.is_some() && state.reply == item.effect.parent)
                            .then_some((agent, original))
                    });
                slots.into_iter().flatten().copied().chain(direct)
            })
            .map(|(agent, original)| (agent, original, None));
        mark_calls::<fn() -> (ToolResult, ToolResultContext)>(&mut saving.p1(), starts);
        if let Some(agent) = saving.p0().save() {
            passes.moved::<Conversation>(agent);
        }
        unsaved = log.flush().err().map(|failure| {
            let why = if log.0.is_live() {
                format!("Not run: session logging paused ({failure}). Logging will retry automatically. Nothing changed.")
            } else {
                format!("Not run: the session can no longer be saved (logging stopped after a previous failure: {failure}). Nothing changed.")
            };
            ErrorReport::new(ErrorKind::Internal, why)
        });
    }
    for item in ready {
        let (entity, effect) = (item.entity, item.effect);
        let changes = changes(item.tool.is_some(), item.footprint);
        if let Some(unsaved) = unsaved.as_ref().filter(|_| changes) {
            commands
                .entity(entity)
                .try_insert_if_new(Outcome(Err(unsaved.clone())));
            continue;
        }
        let agent = item.agent.map(|agent| agent.0);
        let caller = agent.and_then(|agent| agents.get(agent).ok());
        let scope = caller.map(|id| id.0.as_str()).unwrap_or_default();
        let origin = || DispatchContext {
            parent: effect.parent,
            scope: caller.map(|id| Arc::from(id.0.as_str())),
            purpose: effect.purpose.clone(),
        };
        let mut started = commands.entity(entity);
        if let Some(mut model) = item.model {
            let Some(adapted) = item.adapted else {
                let report = ErrorReport::new(ErrorKind::HandlerUnavailable, NO_MODEL);
                started.try_insert_if_new(Outcome(Err(report)));
                continue;
            };
            adapted.start(&mut model);
            let connection = adapted.0.clone();
            let kind = EffectKind::Completion {
                request: model.request.clone(),
                stream: true,
            };
            let reference = connection.spec.reference();
            let span =
                info_span!("model_call", agent = scope, effect = %effect.id, model = reference);
            let (sender, feed) = feed();
            let wake_up = wake.clone();
            let consume = move |reply| stream_reply(reply, sender, wake_up);
            let handler = connection.handler.0.clone();
            let cancel = CallCancel::new(Some(&wake));
            let work = effects.run(effect.id, origin(), handler, kind, cancel.token(), consume);
            let running = Running::finishing(model_pool(), &wake, work.instrument(span), answer);
            started.try_remove::<Adapted>().try_insert((
                Started { at },
                running,
                cancel,
                feed,
                SentTo(connection),
            ));
            continue;
        }
        let (handler, kind) = match (item.request, item.tool) {
            (
                Some(EffectRequest {
                    kind,
                    handler: Some(handler),
                }),
                _,
            ) => (handler.clone(), kind.clone()),
            (_, Some(ToolRequest { call })) => {
                // Recheck access at Start, even for a handler replaced in Prepare.
                match (tools.tool(call, agent), item.handler) {
                    (Ok(_), Some(CallHandler(handler)))
                    | (Ok((_, Serves::Handler(handler))), None) => {
                        (handler.clone(), EffectKind::from(call))
                    }
                    (Ok((tool, Serves::Open(open))), None) => {
                        let open = *open;
                        commands.queue(move |world: &mut World| {
                            if let Err(report) = open(world, tool, entity, Started { at })
                                && let Ok(mut call) = world.get_entity_mut(entity)
                            {
                                call.insert_if_new(Outcome(Err(report)));
                            }
                        });
                        continue;
                    }
                    (Err((report, _)), _) => {
                        started.try_insert_if_new(Outcome(Err(report)));
                        continue;
                    }
                }
            }
            _ => {
                started.try_insert(Started { at });
                continue;
            }
        };
        let span = match &kind {
            EffectKind::ToolCall { name, .. } => {
                info_span!("tool_call", agent = scope, tool = name.as_str(), parent = ?effect.parent)
            }
            other => info_span!("effect", kind = other.name()),
        };
        let cancel = CallCancel::new(Some(&wake));
        let work = effects.run(
            effect.id,
            origin(),
            handler.0,
            kind,
            cancel.token(),
            Reply::into_outcome,
        );
        let running = Running::finishing(effect_pool(), &wake, work.instrument(span), answer);
        started.try_insert((Started { at }, running, cancel));
    }
}

/// Whether an effect may change something outside the session, as its
/// [`Footprint`] says: a tool call that says nothing may change anything,
/// any other effect changes nothing unless its footprint says so.
fn changes(tool: bool, footprint: Option<&Footprint>) -> bool {
    footprint.map_or(tool, |footprint| !footprint.0.reads_only())
}

/// Puts what a handler's run left on its effect, unless it was answered
/// meanwhile: what a tool published, then the outcome.
fn answer(mut entity: EntityWorldMut, output: HandlerOutput) {
    if entity.contains::<Outcome>() {
        return;
    }
    if let Some(published) = output.published {
        entity.insert(Published(published));
    }
    entity.insert(Outcome(output.outcome));
}

/// An effect as Start finds it.
#[derive(QueryData)]
#[query_data(mutable)]
struct StartItem {
    entity: Entity,
    effect: &'static Effect,
    decision: &'static Decision,
    request: Option<&'static EffectRequest>,
    tool: Option<&'static ToolRequest>,
    original: Option<&'static OriginalCall>,
    supersedes: Has<Supersedes>,
    model: Option<&'static mut ModelRequest>,
    adapted: Option<&'static Adapted>,
    message: Has<Incoming>,
    handler: Option<&'static CallHandler>,
    footprint: Option<&'static Footprint>,
    agent: Option<&'static ForAgent>,
    of: Option<&'static CallOf>,
}

/// Plugin effects run on the async compute pool, as tool calls do.
fn effect_pool() -> &'static AsyncComputeTaskPool {
    AsyncComputeTaskPool::get_or_init(TaskPool::default)
}

/// The effects Commit settles: answered and unheld, or superseded.
#[derive(QueryFilter)]
struct Due {
    _effect: With<Effect>,
    _settled: Without<Settled>,
    _answered_or_superseded: Or<((With<Outcome>, Without<Holds>), With<SupersededBy>)>,
}

/// Settles the answered effects nothing holds, and the superseded ones, in
/// id order, unless a Review system failed this pass: cancels a handler
/// still running, and writes each one's record. Then writes the records of
/// dispatches nested in handlers.
fn settle(
    world: &mut World,
    due: &mut QueryState<(Entity, &Effect), Due>,
    live: &mut QueryState<&Effect, Without<Settled>>,
) {
    if let Some(failure) = failed_in(Stage::Review) {
        if due.iter(world).next().is_some()
            && let Some(mut passes) = world.get_resource_mut::<Passes>()
            && let Some(notice) = closed(&mut passes, failure, "nothing settled this pass")
        {
            world.write_message(notice);
        }
        return;
    }
    let mut settling: Vec<_> = due
        .iter(world)
        .map(|(entity, effect)| (effect.id, entity))
        .collect();
    settling.sort_unstable();
    for (_, entity) in settling {
        let disposition = world
            .get::<SupersededBy>(entity)
            .map(|_| Disposition::Superseded);
        settle_now(world, entity, disposition, None);
    }
    record_nested(world, live);
}

/// Settles `entity` now, its record's disposition overridden by
/// `disposition`: its work is stopped ([`stop_running`]) for `reason`, it
/// is [`Settled`], and its record is written.
fn settle_now(
    world: &mut World,
    entity: Entity,
    disposition: Option<Disposition>,
    reason: Option<CancelReason>,
) {
    let record = assemble(world, entity, disposition);
    stop_running(world, entity, reason);
    if let Ok(mut effect) = world.get_entity_mut(entity) {
        effect.insert(Settled);
    }
    if let Some(record) = record {
        EffectRecorded::publish(world.into(), record);
    }
}

/// Fires `entity`'s [`CallCancel`] for `reason`, if any, then takes its
/// running task: dropped at once, which cancels it, unless the cancel
/// fired and the work holds a cleanup guard, when it drains instead
/// ([`drain_or_drop`]).
pub(crate) fn stop_running(world: &mut World, entity: Entity, reason: Option<CancelReason>) {
    let Ok(mut effect) = world.get_entity_mut(entity) else {
        return;
    };
    let running = effect.take::<Running>();
    let agent = effect.get::<ForAgent>().map(|agent| agent.0);
    let scope = reason.and_then(|reason| {
        let scope = effect.get::<CallCancel>()?.0.clone();
        scope.cancel(reason);
        Some(scope)
    });
    if let (Some(running), Some(scope)) = (running, scope) {
        drain_or_drop(world, agent, running, scope);
    }
}

/// Despawns `holds`, the holds on an effect or a turn's outcome.
pub(crate) fn release(commands: &mut Commands, holds: Option<&Holds>) {
    for hold in holds.into_iter().flat_map(Holds::iter) {
        commands.entity(hold).try_despawn();
    }
}

/// Settles `entity` at once, cancelled, if it is an unsettled effect, such
/// as a call of a turn being interrupted: whatever holds it is despawned,
/// it is answered with its [`IfStopped`], else `why`, unless it has an
/// answer, its work is cancelled for `reason`, and its record is written.
pub(crate) fn cancel(world: &mut World, entity: Entity, why: &str, reason: CancelReason) {
    let Ok(mut effect) = world.get_entity_mut(entity) else {
        return;
    };
    if !effect.contains::<Effect>() || effect.contains::<Settled>() {
        return;
    }
    effect.despawn_related::<Holds>();
    let Ok(mut effect) = world.get_entity_mut(entity) else {
        return;
    };
    if !effect.contains::<Outcome>() {
        let stopped = match effect.get::<IfStopped>() {
            Some(IfStopped(outcome)) => outcome.clone(),
            None => Outcome(Err(ErrorReport::new(ErrorKind::Cancelled, why))),
        };
        effect.insert(stopped);
    }
    settle_now(world, entity, Some(Disposition::Cancelled), Some(reason));
}

/// Writes the resolved records that belong to no unsettled effect: the
/// dispatches nested in handlers.
fn record_nested(world: &mut World, live: &mut QueryState<&Effect, Without<Settled>>) {
    let Some(buffer) = world.get_resource::<Effects>().map(Effects::buffer) else {
        return;
    };
    if buffer.resolved() == 0 {
        return;
    }
    let live: HashSet<EffectId> = live.iter(world).map(Effect::id).collect();
    for record in buffer.take_resolved_where(|id| !live.contains(&id)) {
        EffectRecorded::publish(world.into(), record);
    }
}

/// The record of `entity`: the handler's record, taken out of the kernel's
/// buffer, when there is one, else one made from the entity.
/// `disposition` overrides how its answer came.
fn assemble(
    world: &World,
    entity: Entity,
    disposition: Option<Disposition>,
) -> Option<EffectRecord> {
    let buffer = world.get_resource::<Effects>()?.buffer();
    let entity = world.get_entity(entity).ok()?;
    let effect = entity.get::<Effect>()?;
    let current = entity.get::<Outcome>().map(|outcome| &outcome.0);
    let ticks = entity.get_change_ticks::<Outcome>();
    // Applied, an outcome's ticks are equal; a review moves only `changed`.
    let reviewed = ticks.is_some_and(|ticks| ticks.changed != ticks.added);
    let unsealed = effect
        .unsealed_outcome
        .as_ref()
        .filter(|(tick, _)| ticks.is_some_and(|ticks| ticks.changed == *tick))
        .map(|(_, raw)| raw);
    let (raw, reviewed) = match (&effect.first_answer, reviewed) {
        (Some((_, raw)), true) => (Some(raw), unsealed.or(current).cloned()),
        _ => (unsealed.or(current), None),
    };
    let answered = effect.first_answer.as_ref().map(|(how, _)| *how);
    let disposition = disposition
        .or(answered.filter(|_| raw.is_some()))
        .unwrap_or(Disposition::Cancelled);
    // A completed dispatch already owns its raw outcome in the buffer.
    let outcome = || {
        raw.cloned().unwrap_or_else(|| match disposition {
            Disposition::Superseded => Err(ErrorReport::new(
                ErrorKind::Cancelled,
                "superseded before it was answered",
            )),
            _ => Err(cancelled()),
        })
    };
    let id = effect.id;
    let handled = buffer.take(id).or_else(|| {
        // Still in flight: its answer came from elsewhere, or none did.
        if !buffer.contains(id) {
            return None;
        }
        buffer.resolve(id, outcome());
        buffer.take(id)
    });
    let mut record = match handled {
        Some(mut record) => {
            if disposition != Disposition::Ran {
                record.outcome = outcome();
            }
            record
        }
        None => {
            let (key, kind) = kind_of(&entity)?;
            let agent = entity
                .get::<ForAgent>()
                .and_then(|agent| world.get::<AgentId>(agent.0));
            EffectRecord {
                published: entity
                    .get::<Published>()
                    .map(|published| published.0.clone()),
                parent: effect.parent,
                scope: agent.map(|id| Arc::from(id.0.as_str())),
                purpose: effect.purpose.clone(),
                started_ms: entity.get::<Started>().map(|started| millis(started.at)),
                finished_ms: Some(now_ms()),
                ..EffectRecord::new(id, key, kind, outcome())
            }
        }
    };
    record.reviewed = reviewed;
    record.disposition = disposition;
    record.decided_by.clone_from(&effect.decided_by);
    record.turn = entity
        .get::<CallOf>()
        .and_then(|call| world.get::<Turn>(call.0))
        .map(|turn| turn.index);
    record.call = entity.get::<InReply>().map(InReply::at);
    Some(record)
}

/// The handler key and kind of an effect the kernel knows.
fn kind_of(entity: &EntityRef) -> Option<(HandlerKey, EffectKind)> {
    if let Some(ToolRequest { call }) = entity.get::<ToolRequest>() {
        let name = call.function.name.as_str();
        let key = entity
            .get::<CallHandler>()
            .map_or_else(|| tool_key(name), |handler| handler.0.0.key().clone());
        return Some((key, EffectKind::from(call)));
    }
    if let Some(model) = entity.get::<ModelRequest>() {
        let key = model.connection.as_ref().map_or_else(
            || HandlerKey::new("completion"),
            |connection| connection.handler.0.key().clone(),
        );
        let kind = EffectKind::Completion {
            request: model.request.clone(),
            stream: true,
        };
        return Some((key, kind));
    }
    if let Some(message) = entity.get::<Incoming>() {
        return Some(message_kind(message));
    }
    let request = entity.get::<EffectRequest>()?;
    let key = match &request.handler {
        Some(handler) => handler.0.key().clone(),
        None => match &request.kind {
            EffectKind::ToolCall { name, .. } => tool_key(name),
            other => HandlerKey::new(other.name()),
        },
    };
    Some((key, request.kind.clone()))
}

#[cfg(test)]
mod tests;
