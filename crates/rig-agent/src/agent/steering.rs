//! Run-scoped steering for an active agent run.
//!
//! A [`SteeringHandle`] belongs to one [`AgentRunner`](super::AgentRunner):
//! user content submitted through it waits in that run's queue and is
//! committed to the run's history as a user message at the model call that
//! answers them, after any running tool batch has settled. Handles are
//! run-scoped, and a public clone of a runner mints a fresh queue, so
//! concurrent runs cannot consume one another's input. The coding agent
//! steers at its own layer: `rig_ecs::inbox::DeliveryMode::Steer` interrupts
//! the batch, answering the reply's unstarted calls with
//! `ToolResult::skipped`, where this module's driver answers every call of the
//! issued step and delivers the message at the next model call. That kernel
//! adds the delivery modes and any author's message; this module adds the
//! model-call budget and the receipted ticket.
//!
//! [`steer`](SteeringHandle::steer) returns the message's
//! [`SteerTicket`]: `retract` takes a still-queued message back by its
//! ticket, and [`take_receipts`](SteeringHandle::take_receipts) reports
//! the terminal fate of every steered message: delivered at the model call
//! that answers it, or dropped when the run settles at its budget, fails,
//! is cancelled, or is abandoned. Receipts are the sender's
//! acknowledgment channel: `steer` returning `Ok` means the run took the
//! message, not that it was ever answered.
//!
//! A completion-call hook can also rewrite one request through a
//! [`RequestPatch`](crate::run::RequestPatch), for that turn only; steering
//! is different in kind: it is committed to the run's history as a user
//! message, so it is budgeted like one, serialized with the run, and a
//! resumed run still answers it.
//!
//! ```no_run
//! use rig_agent::prelude::*;
//! use rig_core::{Model, providers::openai::{self, OpenAI}};
//! # async fn go() -> Result<(), Box<dyn std::error::Error>> {
//! let model = OpenAI::from_env()?.completion(openai::GPT_5_2);
//! let agent = AgentBuilder::new(model).build();
//! // A steer is answered by a model call, so the run needs budget for one:
//! // the default single-call budget accepts the message but never delivers
//! // it, and its receipt says so.
//! let runner = agent.prompt("Refactor the parser.").max_turns(2);
//! let steering = runner.steering_handle();
//! // Sent from another task while the run streams or runs tools, or here
//! // before it starts: a run that would settle with the message waiting
//! // continues within its budget to answer it.
//! let ticket = steering.steer("Skip the tests for now.")?;
//! // Taken back before the model call that would answer it:
//! // assert!(matches!(steering.retract(ticket), RetractOutcome::Retracted));
//! let response = runner.await?;
//! for receipt in steering.take_receipts() {
//!     println!("{}: {:?}", receipt.ticket, receipt.outcome);
//! }
//! # Ok(())
//! # }
//! ```

use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use rig_core::completion::Message;
use rig_core::message::UserContent;

use crate::completion::PromptError;
use crate::run::is_steerable_content;

/// The identity of one steered message, minted by
/// [`steer`](SteeringHandle::steer).
///
/// A ticket is meaningful only within the queue that minted it, one
/// [`AgentRunner`](super::AgentRunner) run: it names that queue's message
/// for [`retract`](SteeringHandle::retract) and in the
/// [`SteerReceipt`]s [`take_receipts`](SteeringHandle::take_receipts)
/// returns. Tickets are unique process-wide, so a ticket this queue
/// never minted, another run's or one no run minted, never collides
/// with one it did: it reads as [`Resolved`](RetractOutcome::Resolved).
/// A ticket is for this queue only, never for another process or a
/// reloaded one; `steer:` plus its number names it in a log.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SteerTicket(u64);

impl std::fmt::Display for SteerTicket {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "steer:{}", self.0)
    }
}

/// The source of every [`SteerTicket`]: a process-wide counter, so a
/// ticket one queue never minted can never collide with one it did, and
/// concurrent runs steer through their own queues without their tickets
/// meeting. Uniqueness needs only atomicity, so the ordering is relaxed.
static NEXT_TICKET: AtomicU64 = AtomicU64::new(0);

/// Mint the next process-unique ticket.
fn mint_ticket() -> SteerTicket {
    SteerTicket(NEXT_TICKET.fetch_add(1, Ordering::Relaxed) + 1)
}

/// Error returned when steering input can no longer be accepted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum SteeringError {
    /// The run has settled, failed, was cancelled, or was dropped.
    #[error("the agent run is no longer accepting steering messages")]
    RunClosed,
    /// The content is not a part of a user message a run may commit: a tool
    /// result answers no call of the run, so committing it as a user
    /// message would leave a history no provider accepts and no resume
    /// validates. Steer text, an image, audio, a video or a document
    /// instead. Nothing is queued, so the run is unaffected.
    #[error("a tool result cannot be steered: it would answer no tool call of the run")]
    InvalidContent,
}

/// The terminal fate of one steered message.
///
/// One receipt per [`SteerTicket`], never two, and none before the fate is
/// decided. The receipts say what the *run* did with a message; how the run
/// itself ended is the driver's answer, not the receipt's.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum SteerOutcome {
    /// Committed to the run's history as a user message for the model call
    /// that answers it, so it reaches `messages`, a memory store's save,
    /// and a serialized run. Receipted once that call has passed its
    /// dispatch gate: a hook stopping the completion before it is
    /// dispatched, at the completion call, the model selection or the gate
    /// itself, cancels the run, which receipts
    /// [`DroppedRunCancelled`](Self::DroppedRunCancelled) instead. A run that
    /// fails after the call keeps the message in its history: the errors
    /// that carry one name it there (cancelled, budget, schema mismatch),
    /// while a provider failure carries no history, so the message stays
    /// only in the run's own. A message steered after a complete
    /// answer reopens the run: the model answers again, the new answer
    /// becomes the response's output while the earlier one stays in
    /// `messages`, and a failure on that continuation fails the run even
    /// though an answer existed. Per attempt: a typed run that
    /// retries the attempt whose call carried the message rebuilds from
    /// its origin, so the retry answers without it. Steer again if the
    /// retry must see it. A completion-call hook's
    /// [`RequestPatch`](crate::run::RequestPatch) may replace the history
    /// one request carries, so the message can be absent from a single
    /// turn's wire payload; this receipt names the run's history, which
    /// keeps it.
    Delivered {
        /// The turn of the model call the message was committed at.
        turn: usize,
    },
    /// The run settled at its model-call budget with the message waiting:
    /// accepted, never answered. A runner-driven run's answer stands, and
    /// its copy of the message is discarded with the run; only a host
    /// driving [`AgentRun`](crate::run::AgentRun) itself keeps it, through
    /// [`pending_steering`](crate::run::AgentRun::pending_steering) and the
    /// serialized run. Under a budget that cannot buy the call, the
    /// default single-call budget or a spent one, this is the fate of
    /// every steered message, so the engine warns once at run start when
    /// a sender holds a handle of such a run.
    DroppedAtBudget,
    /// The run ended in an error that is not a cancellation, with the
    /// message not answered: a provider failure, a schema mismatch, a
    /// failed memory save. A sole queue resolves everything it holds this
    /// way, so the sender knows to steer again; the attempts that retry a
    /// typed run re-queue their shared queue's undelivered messages
    /// instead of resolving them. A cancelled run receipts
    /// [`DroppedRunCancelled`](Self::DroppedRunCancelled) instead.
    DroppedRunFailed,
    /// The run was cancelled with the message not answered: a hook's `stop` at
    /// the run start, the completion call, the model selection, a tool call or
    /// the dispatch gate, or a driver protocol violation. A cancelled run
    /// reached an ending of its own and the driver holds the reason, in
    /// [`PromptError::Cancelled`](crate::completion::PromptError); the message
    /// was not answered, and the run can be driven again, so steering again is
    /// safe. A driver dropped mid-flight is not a cancellation, and receipts
    /// [`DroppedAbandoned`](Self::DroppedAbandoned) instead.
    DroppedRunCancelled,
    /// No runner half was left to end the run: the future, stream or
    /// channel driving it was dropped mid-flight, or the runner was
    /// dropped before it settled. The message was never answered, and
    /// nothing that could answer it is alive. A run that reached an ending
    /// of its own receipts [`DroppedRunFailed`](Self::DroppedRunFailed) or
    /// [`DroppedRunCancelled`](Self::DroppedRunCancelled) instead.
    DroppedAbandoned,
    /// Taken back by [`retract`](SteeringHandle::retract) while still
    /// queued: never delivered, never in the run.
    Retracted,
}

impl SteerOutcome {
    /// What a run's error leaves its unanswered messages: a cancelled run
    /// ended in a way of its own, every other error as a failed run.
    pub(crate) fn for_run_error(error: &PromptError) -> Self {
        if matches!(error, PromptError::Cancelled { .. }) {
            Self::DroppedRunCancelled
        } else {
            Self::DroppedRunFailed
        }
    }
}

/// The terminal fate of one steered message, identified by its ticket.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SteerReceipt {
    /// Which steered message this is the fate of.
    pub ticket: SteerTicket,
    /// What became of it.
    pub outcome: SteerOutcome,
}

/// The answer of [`retract`](SteeringHandle::retract).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RetractOutcome {
    /// Removed from the queue; a [`Retracted`](SteerOutcome::Retracted)
    /// receipt follows.
    Retracted,
    /// Too late: the run has taken the message to deliver at the model call
    /// it is issuing, and nothing takes it back. Its delivery receipt
    /// follows when the call is issued.
    InFlight,
    /// Not queued any more: already delivered, retracted, or dropped, and
    /// the receipt stream said which. A ticket no queue knows reads the
    /// same way.
    Resolved,
}

/// One steered message in the queue's ledger, from
/// [`steer`](SteeringHandle::steer) to its terminal
/// [`SteerReceipt`].
struct QueuedSteer {
    ticket: SteerTicket,
    message: Arc<Message>,
}

#[derive(Default)]
struct SteeringState {
    /// Still queued, in submission order.
    pending: VecDeque<QueuedSteer>,
    /// Drained into the run, waiting for the model call that answers them.
    in_flight: Vec<QueuedSteer>,
    /// Terminal fates, in the order they were decided.
    receipts: VecDeque<SteerReceipt>,
    closed: bool,
    /// Whether a sender ever took a handle of this queue: the engine
    /// warns only runs someone can steer.
    handle_minted: bool,
    /// Whether a driver gave the single-call-budget notice yet: once per
    /// queue, so a typed run's retry attempts do not repeat it.
    warned_undeliverable: bool,
    /// Runner halves alive: every clone that shares this queue. Handles are
    /// not counted, so the queue stays open only while a runner that can
    /// still deliver exists.
    drivers: usize,
}

impl SteeringState {
    /// Record one entry's terminal fate.
    fn resolve(&mut self, ticket: SteerTicket, outcome: SteerOutcome) {
        self.receipts.push_back(SteerReceipt { ticket, outcome });
    }
}

/// One line of queue state for the `Debug` impls of both halves: sizes and
/// flags only, so queued message contents are never printed.
fn write_summary(
    name: &str,
    state: &SteeringState,
    f: &mut std::fmt::Formatter<'_>,
) -> std::fmt::Result {
    f.debug_struct(name)
        .field("pending", &state.pending.len())
        .field("in_flight", &state.in_flight.len())
        .field("receipts", &state.receipts.len())
        .field("closed", &state.closed)
        .finish()
}

/// A cloneable handle for steering the run its queue belongs to.
///
/// Obtain it with [`steering_handle`](super::AgentRunner::steering_handle)
/// before moving the runner into `run`, `stream` or `run_channel`. Calling
/// [`steer`](Self::steer) queues a user message; it does not interrupt an
/// in-flight model request or tool. Only the model call that answers a
/// message delivers it, so a run that settles, fails or is dropped first
/// never does, and closing the queue is what tells the sender: once the run
/// has settled, [`steer`](Self::steer) returns [`SteeringError::RunClosed`]
/// instead of stranding the message.
///
/// The handle is also the sender's side of the ledger:
/// [`retract`](Self::retract) takes a still-queued message back by its
/// [`SteerTicket`], and [`take_receipts`](Self::take_receipts) hands back
/// the terminal fate of every steered message, in the order the fates were
/// decided. Receipts are shared by every clone of the handle, so they have
/// one consumer: poll them from the task that steers. The queue keeps the
/// ledger alive after the run ends, so a handle outliving its runner still
/// reads every receipt.
#[derive(Clone)]
pub struct SteeringHandle {
    inner: Arc<Mutex<SteeringState>>,
}

impl SteeringHandle {
    /// Queue `content` for the model call that answers it, returning its
    /// [`SteerTicket`].
    ///
    /// Delivery is receipted as [`Delivered`](SteerOutcome::Delivered) only
    /// once the answering call has passed its dispatch gate; a hook that
    /// stops the completion before it is dispatched cancels the run, which
    /// receipts [`DroppedRunCancelled`](SteerOutcome::DroppedRunCancelled)
    /// instead.
    ///
    /// A run whose model-call budget cannot buy the call that answers,
    /// the default single-call budget or a spent one, accepts the
    /// message but never delivers it, and its receipt says so as
    /// [`DroppedAtBudget`](SteerOutcome::DroppedAtBudget); see
    /// [`steering_handle`](super::AgentRunner::steering_handle) for the
    /// budget a steerable run needs.
    ///
    /// `content` is a part of a user message a run may commit (text, an
    /// image, audio, a video or a document), committed as that message in
    /// the run's history. A tool result is a user part no run may commit,
    /// since it answers no tool call: steering one returns
    /// [`InvalidContent`](SteeringError::InvalidContent) without queueing,
    /// leaving the run unaffected. Messages are
    /// delivered in submission order and none is delivered after the run
    /// settles: later input returns [`SteeringError::RunClosed`]. The
    /// ticket names the message for [`retract`](Self::retract) while it is
    /// still queued and in the [`SteerReceipt`]s that report its fate.
    pub fn steer(&self, content: impl Into<UserContent>) -> Result<SteerTicket, SteeringError> {
        let content = content.into();
        if !is_steerable_content(&content) {
            return Err(SteeringError::InvalidContent);
        }
        let mut state = crate::lock(&self.inner);
        if state.closed {
            return Err(SteeringError::RunClosed);
        }
        let ticket = mint_ticket();
        state.pending.push_back(QueuedSteer {
            ticket,
            message: Arc::new(Message::from(content)),
        });
        Ok(ticket)
    }

    /// Take a still-queued message back, by the [`SteerTicket`] that
    /// [`steer`](Self::steer) returned for it.
    ///
    /// A [`Retracted`](RetractOutcome::Retracted) answer removes the
    /// message: the model call that would have answered it never sees it,
    /// and a [`Retracted`](SteerOutcome::Retracted) receipt follows. A
    /// message the run has already taken to deliver answers
    /// [`InFlight`](RetractOutcome::InFlight), which nothing takes back,
    /// and one whose fate is already decided answers
    /// [`Resolved`](RetractOutcome::Resolved), as does a ticket this queue
    /// never minted.
    pub fn retract(&self, ticket: SteerTicket) -> RetractOutcome {
        let mut state = crate::lock(&self.inner);
        if let Some(position) = state
            .pending
            .iter()
            .position(|entry| entry.ticket == ticket)
        {
            state.pending.remove(position);
            state.resolve(ticket, SteerOutcome::Retracted);
            return RetractOutcome::Retracted;
        }
        if state.in_flight.iter().any(|entry| entry.ticket == ticket) {
            return RetractOutcome::InFlight;
        }
        RetractOutcome::Resolved
    }

    /// Take the terminal fates decided so far, in the order they were
    /// decided.
    ///
    /// Every steered message has exactly one receipt, never two and none
    /// before its fate is decided: see [`SteerOutcome`] for what the run
    /// can do with a message. Receipts are shared by every clone of the
    /// handle, so they have one consumer, the task that steers. The queue
    /// outlives its runner, so receipts remain readable after the run ends.
    pub fn take_receipts(&self) -> Vec<SteerReceipt> {
        crate::lock(&self.inner).receipts.drain(..).collect()
    }

    /// Whether the run has stopped accepting steering input.
    pub fn is_closed(&self) -> bool {
        crate::lock(&self.inner).closed
    }
}

impl std::fmt::Debug for SteeringHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let state = crate::lock(&self.inner);
        write_summary("SteeringHandle", &state, f)
    }
}

/// The half of a steering queue the runner owns.
///
/// The engine moves queued messages into the run's inbox at each step
/// boundary; the run commits them where it issues the model call that
/// answers them. A runner clone that drives the same run (a typed run's
/// retry attempts) shares the queue; a public clone of the runner mints a
/// fresh one, since it builds its own run. The last dropped runner half
/// closes the queue, so an abandoned run refuses further input.
///
/// The queue is also the ledger of every steered message's fate: an entry
/// is `pending` until the engine drains it, in flight until the run that
/// took it resolves it, and the receipt it resolves to waits in the state
/// for the handle to take: delivered at its answering call, or dropped when
/// the budget, a failure, a cancellation or abandonment ends the run first.
pub(crate) struct SteeringQueue {
    inner: Arc<Mutex<SteeringState>>,
}

impl std::fmt::Debug for SteeringQueue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let state = crate::lock(&self.inner);
        write_summary("SteeringQueue", &state, f)
    }
}

impl SteeringQueue {
    /// An open queue with the constructing runner as its one driver.
    pub(crate) fn new() -> Self {
        let state = SteeringState {
            drivers: 1,
            ..SteeringState::default()
        };
        Self {
            inner: Arc::new(Mutex::new(state)),
        }
    }

    /// A queue sharing this one, with its driver added: for a runner clone
    /// that drives the same run, such as a typed run's retry attempts. A
    /// failed attempt does not close a shared queue, so what it holds waits
    /// for the attempt that retries.
    pub(crate) fn shared(&self) -> Self {
        crate::lock(&self.inner).drivers += 1;
        Self {
            inner: self.inner.clone(),
        }
    }

    /// The handle senders steer through.
    pub(crate) fn handle(&self) -> SteeringHandle {
        crate::lock(&self.inner).handle_minted = true;
        SteeringHandle {
            inner: self.inner.clone(),
        }
    }

    /// Take the once-per-queue notice that the run taking this queue's
    /// messages cannot deliver them: `true` only when a sender took a
    /// handle and no driver gave the notice yet, taking it so every later
    /// driver of the same queue, a typed run's retry attempt among them,
    /// stays quiet.
    pub(crate) fn take_undeliverable_notice(&self) -> bool {
        let mut state = crate::lock(&self.inner);
        if state.handle_minted && !state.warned_undeliverable {
            state.warned_undeliverable = true;
            return true;
        }
        false
    }

    /// Take every queued message, leaving the queue open. The ledger's
    /// entries move in flight: the run that took them decides their fates.
    pub(crate) fn drain(&self) -> Vec<Message> {
        let mut state = crate::lock(&self.inner);
        take_pending(&mut state)
    }

    /// Take every queued message, or close an empty queue.
    ///
    /// `Some(messages)` means input raced the settlement and the run must
    /// take it before it may settle; continuing is then the run's decision.
    /// `None` means nothing was queued and the queue is now closed, so a
    /// sender that races the run's settlement is refused instead of
    /// stranding the message.
    pub(crate) fn drain_or_close(&self) -> Option<Vec<Message>> {
        let mut state = crate::lock(&self.inner);
        if state.pending.is_empty() {
            state.closed = true;
            return None;
        }
        Some(take_pending(&mut state))
    }

    /// Resolve every in-flight message as delivered at `turn`'s model call.
    ///
    /// The engine acks once the request that carries them has passed its
    /// dispatch gate, the point it is issued: `deliver_steering` commits
    /// the whole inbox at once, so the entries in flight are exactly what
    /// that call's history took, and a call stopped at the gate leaves them
    /// to the run's failure exit instead.
    pub(crate) fn ack_delivered(&self, turn: usize) {
        self.resolve_in_flight(SteerOutcome::Delivered { turn });
    }

    /// Resolve every in-flight message as refused by the run's model-call
    /// budget: the run settled, or its budget check failed, with the
    /// messages waiting.
    pub(crate) fn ack_budget_refused(&self) {
        self.resolve_in_flight(SteerOutcome::DroppedAtBudget);
    }

    /// Resolve every in-flight message as `outcome`.
    fn resolve_in_flight(&self, outcome: SteerOutcome) {
        let mut state = crate::lock(&self.inner);
        for entry in std::mem::take(&mut state.in_flight) {
            state.resolve(entry.ticket, outcome.clone());
        }
    }

    /// The failure exit, in one lock with the close so no sender races
    /// between them: a queue no other half shares resolves everything it
    /// holds as `outcome`, and a shared one takes `undelivered`, what the
    /// failed run still holds, back at the front for the attempt that
    /// retries. `outcome` is how the run ended:
    /// [`DroppedRunCancelled`](SteerOutcome::DroppedRunCancelled) for a
    /// cancelled run, [`DroppedRunFailed`](SteerOutcome::DroppedRunFailed)
    /// for any other error. A retry that rebuilds from the run's own state
    /// instead of its origin must not re-queue what that state already
    /// holds. A closed queue takes nothing back, and what it resolved stays
    /// resolved, which the one reachable closed point needs: a run that
    /// settled and then failed its memory save hands its inbox back,
    /// already receipted as budget-refused, and no retry may deliver it
    /// anew.
    ///
    /// `undelivered` may hold messages this queue never drained, such as
    /// steering a host queued on the run itself or one a serialized run was
    /// resumed with: these re-queue under fresh tickets, since no sender holds
    /// one for them. Entries in flight that the undelivered inbox does not
    /// name were committed but never answered: no retry delivers them, so they
    /// resolve here. The re-queue pairs by value, in order; value-identical
    /// duplicates pair positionally, shuffling their tickets, which no receipt
    /// can tell: every terminal transition resolves all outstanding entries at
    /// once, and the messages are equal.
    pub(crate) fn fail(&self, undelivered: &[Message], outcome: SteerOutcome) {
        let mut state = crate::lock(&self.inner);
        if state.closed {
            return;
        }
        if state.drivers <= 1 {
            Self::close_resolved(&mut state, outcome);
            return;
        }
        // Re-queue the undelivered inbox at the front, ahead of what stayed
        // queued, pairing by value in order so a queue-steered message
        // keeps the ticket its sender holds.
        let mut in_flight = std::mem::take(&mut state.in_flight).into_iter().peekable();
        let mut requeued = Vec::with_capacity(undelivered.len());
        for message in undelivered {
            if let Some(entry) = in_flight.next_if(|entry| *entry.message == *message) {
                requeued.push(entry);
            } else {
                let ticket = mint_ticket();
                requeued.push(QueuedSteer {
                    ticket,
                    message: Arc::new(message.clone()),
                });
            }
        }
        for entry in in_flight {
            state.resolve(entry.ticket, outcome.clone());
        }
        for entry in requeued.into_iter().rev() {
            state.pending.push_front(entry);
        }
    }

    /// The final failure of a run whose retry attempts share this queue:
    /// no attempt is left to deliver what it holds, so it closes and
    /// resolves everything as `outcome`, how the last attempt ended. These
    /// are the receipts a per-attempt [`fail`](Self::fail) never writes,
    /// since it keeps the undelivered for the attempt that follows.
    pub(crate) fn fail_final(&self, outcome: SteerOutcome) {
        let mut state = crate::lock(&self.inner);
        if state.closed {
            return;
        }
        Self::close_resolved(&mut state, outcome);
    }

    /// Close the queue, resolving everything it still holds as `outcome`.
    fn close_resolved(state: &mut SteeringState, outcome: SteerOutcome) {
        state.closed = true;
        let mut tickets: Vec<SteerTicket> =
            state.pending.drain(..).map(|entry| entry.ticket).collect();
        tickets.extend(state.in_flight.drain(..).map(|entry| entry.ticket));
        for ticket in tickets {
            state.resolve(ticket, outcome.clone());
        }
    }
}

/// Move every pending entry in flight, handing the run its messages in
/// submission order.
fn take_pending(state: &mut SteeringState) -> Vec<Message> {
    let mut messages = Vec::with_capacity(state.pending.len());
    for entry in state.pending.drain(..) {
        messages.push(Message::clone(&entry.message));
        state.in_flight.push(entry);
    }
    messages
}

impl Drop for SteeringQueue {
    fn drop(&mut self) {
        let mut state = crate::lock(&self.inner);
        state.drivers = state.drivers.saturating_sub(1);
        if state.drivers == 0 {
            Self::close_resolved(&mut state, SteerOutcome::DroppedAbandoned);
        }
    }
}

#[cfg(test)]
mod tests;
