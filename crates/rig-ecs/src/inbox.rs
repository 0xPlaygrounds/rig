//! Messages to agents. A message, whoever sends it (the user typing, an
//! agent reporting, a plugin), is an effect entity: an [`Incoming`]
//! [`ForAgent`] the agent, spawned by [`Deliver`] or by hand, which plugins
//! edit in Prepare and take over in Gate by answering it. Each carries its
//! [`Author`], kept with the conversation and its log; text that is not
//! the user's own goes to the model headed by a line naming its sender.
//! Each message is its own entry: nothing merges into the message before.
//!
//! At Start the kernel accepts what is left, in the order it was sent: an
//! idle agent takes a message into its conversation and starts a turn with
//! it, unless it is a [`DeliveryMode::Inform`]; a busy agent keeps it until
//! the turn's next call, which only a [`DeliveryMode::Steer`] brings before
//! the running tool calls are done, or its end ([`DeliveryMode::Queue`]).
//! A user's `/` line ([`Incoming::command`]) is text to the kernel: an app
//! that has slash commands, such as rig-harness, takes it over in Gate and
//! runs it. A message delivered into a turn gets [`DeliveredIn`] that turn. An
//! agent's inbox is the messages it accepted that are not answered yet.
//!
//! What a turn ends without sending is [`Unsent`]: a plugin keeps it or
//! takes it over, else the kernel hands what the user typed back to the
//! views as [`Recalled`] and keeps what agents and plugins sent for the
//! next turn. The inbox is saved with the conversation and restored after
//! a restart. [`Unsent`], [`Recalled`] and [`DeliveredIn`] have the full
//! rules.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use bevy_ecs::lifecycle::HookContext;
use bevy_ecs::prelude::*;
use bevy_ecs::system::SystemParam;
use bevy_ecs::world::DeferredWorld;
use bevy_reflect::prelude::*;
use rig_core::completion::Message;
use rig_core::conversation::{
    Aside, AsideId, Author, AuthorKind, Entry, Halt, MessageId, is_attachment_text,
};
use rig_core::effect::{EffectKind, HandlerKey};
use rig_core::error::{ErrorKind, ErrorReport};
use rig_core::message::UserContent;
use rig_memory::fork::{INBOX, INBOX_HELD};
use serde::{Deserialize, Serialize};
use web_time::SystemTime;

use super::agent::{ActiveTurn, Agent, Conversation, EffectParent, Notice, TurnOf, TurnOutcome};
use super::model::Connection;
use super::restore::Restored;
#[cfg(doc)]
use super::stage::Stage;
use super::stage::{
    Admitted, AgentWork, Decision, Effect, ForAgent, Holds, Outcome, ReadyToStart, Settled,
    Started, SupersededBy, moved,
};
use super::tasks::Wake;
use super::turn::{BackgroundResult, Detached, Exiting, take_outcome, turn_call};

/// When a message goes to the agent's model, and whether it asks for an
/// answer. An idle agent starts a turn with any but an
/// [`Inform`](Self::Inform) message.
#[derive(Reflect, Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeliveryMode {
    /// With the running turn's next model call, at once: tool calls that
    /// still run go on in the background.
    #[default]
    Steer,
    /// With the running turn's next model call, which waits for the tool
    /// calls that still run: for what an agent should hear of soon, such as
    /// a result, but need not leave its work for.
    AfterCalls,
    /// Once the running turn would end, as its next step: everything
    /// queued meanwhile goes in that one step.
    Queue,
    /// Needs no answer, such as a report that only points at another: it
    /// goes with the agent's next model call, whenever one is made, and
    /// never makes one. An idle agent keeps it in its conversation for
    /// the next turn.
    #[serde(rename = "note")]
    Inform,
}

impl DeliveryMode {
    /// Whether it goes with the running turn's next model call and asks for
    /// one: a [`Steer`](Self::Steer) or [`AfterCalls`](Self::AfterCalls).
    pub fn joins_turn(self) -> bool {
        matches!(self, Self::Steer | Self::AfterCalls)
    }
}

/// Content read by a message's sender, such as an image file the user
/// named. An image goes only to a model that reads images; another model
/// gets its label in place of the image, and the user is told.
#[derive(Reflect, Clone, Debug, Serialize, Deserialize)]
#[reflect(opaque, Clone, Debug)]
pub struct Attachment {
    /// How the user knows it, such as its path.
    pub label: String,
    pub content: UserContent,
}

/// One piece of a message ([`Incoming::parts`]).
#[derive(Reflect, Clone, Debug, Serialize, Deserialize)]
#[reflect(Clone, Debug)]
#[serde(rename_all = "snake_case")]
pub enum MessagePart {
    /// Text.
    Text(String),
    /// Content the sender read, such as an image.
    Attachment(Attachment),
}

/// A message to the agent it is [`ForAgent`]: its `parts`, text and
/// attachments in the order its author put them, by `author`, that go to
/// the agent's model as `mode` says. An effect that moves through the
/// stages (see the [module](self)): edit it in Prepare, take it over in
/// Gate by deciding it ([`Decision`]) with an
/// [`Outcome`]; once accepted, it is [`Started`] until the kernel answers
/// it. A message with no text and no attachment is ignored. A message a
/// restart brings back is admitted again as it was after Prepare, so a
/// Prepare system that adds to messages skips a [`Restored`] one.
///
/// ```
/// use rig_ecs::prelude::*;
/// use rig_ecs::prelude::message::{ImageMediaType, UserContent};
///
/// let mut message = Incoming::new("What is in this picture?", DeliveryMode::Steer);
/// let image = UserContent::image_base64("iVBORw0KGgo=", Some(ImageMediaType::PNG), None);
/// let picture = Attachment { label: "cat.png".into(), content: image };
/// message.parts.push(MessagePart::Attachment(picture)); // after the text
/// message.text_mut().push_str(" Be brief.");
/// assert_eq!(message.text(), "What is in this picture? Be brief.");
/// ```
///
/// Spawning `(Incoming, ForAgent(agent))`, with any components of the
/// sender's own, sends it: it is recorded under the effect the agent's
/// work is recorded under ([`EffectParent`]), unless it names a parent,
/// and the loop is woken. [`Deliver`] does the same for a sender that
/// needs nothing else. Its serde form is what its agent's conversation
/// saves of it while it is in the inbox.
#[derive(Component, Reflect, Clone, Debug, Serialize, Deserialize)]
#[component(on_add = sent)]
#[reflect(Component, Clone, Debug)]
#[require(Effect, Name = Name::new("message"))]
pub struct Incoming {
    /// What it says, in its author's order.
    pub parts: Vec<MessagePart>,
    /// Who wrote it.
    #[reflect(ignore)]
    pub author: Author,
    /// When it goes to a busy agent's model.
    pub mode: DeliveryMode,
    /// Whether the user's text goes to the model as it is even when it
    /// starts with `/`, such as a refused command sent again.
    pub literal: bool,
}

impl Incoming {
    /// `text`, as `mode` says, as the user's own text unless
    /// [`with_author`](Self::with_author) names who wrote it.
    pub fn new(text: impl Into<String>, mode: DeliveryMode) -> Self {
        Self {
            parts: vec![MessagePart::Text(text.into())],
            author: Author::user(),
            mode,
            literal: false,
        }
    }

    /// Its first text part, empty when it has none.
    pub fn text(&self) -> &str {
        texts(&self.parts).next().unwrap_or_default()
    }

    /// All text parts in order, separated by newlines, without attachments.
    pub fn joined_text(&self) -> String {
        texts(&self.parts).collect::<Vec<_>>().join("\n")
    }

    /// Its first text part, added after the other parts when it has none.
    pub fn text_mut(&mut self) -> &mut String {
        let first = self
            .parts
            .iter()
            .position(|part| matches!(part, MessagePart::Text(_)));
        let (at, part) = match first {
            Some(at) => (at, self.parts.remove(at)),
            None => (self.parts.len(), MessagePart::Text(String::new())),
        };
        match self.parts.insert_mut(at, part) {
            MessagePart::Text(text) => text,
            // Never: the part put back is a text.
            MessagePart::Attachment(attachment) => &mut attachment.label,
        }
    }

    /// Whether it has no text and no attachment, which the kernel ignores.
    fn is_empty(&self) -> bool {
        self.parts.iter().all(|part| match part {
            MessagePart::Text(text) => text.trim().is_empty(),
            MessagePart::Attachment(_) => false,
        })
    }

    /// This message, by `author`.
    #[must_use]
    pub fn with_author(self, author: Author) -> Self {
        Self { author, ..self }
    }

    /// This message sent [`literal`](Self::literal)ly.
    #[must_use]
    pub fn literal(self) -> Self {
        Self {
            literal: true,
            ..self
        }
    }

    /// The slash command line, without its `/`, that an app with slash
    /// commands runs instead of sending this message: the user's text that
    /// starts with `/` and a name, unless it is [`literal`](Self::literal).
    /// A `/` and then a space, or a first word with another `/` in it (a
    /// path such as `/etc/hosts`, or `//`), is text for the model.
    pub fn command(&self) -> Option<&str> {
        if self.literal || self.author.kind != AuthorKind::User {
            return None;
        }
        let line = self.text().trim_start().strip_prefix('/')?;
        let name = line.split(char::is_whitespace).next().unwrap_or_default();
        let spaced = line.starts_with(char::is_whitespace);
        (!spaced && !name.contains('/')).then_some(line)
    }
}

/// Send `message` to the agent `entity`: the kernel spawns it as an
/// [`Incoming`] effect [`ForAgent`] that agent, and the stages take it
/// from there (see the [module](self)). A plugin changes or takes over a
/// message through its `Incoming`, not this.
#[derive(EntityEvent, Reflect, Clone, Debug)]
#[reflect(Event, Clone, Debug)]
pub struct Deliver {
    /// The agent.
    pub entity: Entity,
    pub message: Incoming,
}

impl Deliver {
    /// `text` for `agent`, as `mode` says, as the user's own text unless
    /// [`with_author`](Self::with_author) names who wrote it: a plugin's
    /// note without an author reads as the user's, to plugins too.
    pub fn new(agent: Entity, text: impl Into<String>, mode: DeliveryMode) -> Self {
        Self {
            entity: agent,
            message: Incoming::new(text, mode),
        }
    }

    /// This message, by `author`.
    #[must_use]
    pub fn with_author(self, author: Author) -> Self {
        Self {
            message: self.message.with_author(author),
            ..self
        }
    }

    /// This message sent [`literal`](Incoming::literal)ly.
    #[must_use]
    pub fn literal(self) -> Self {
        Self {
            message: self.message.literal(),
            ..self
        }
    }
}

/// Text the user typed that was not sent or answered: the messages a failed
/// turn took out of the conversation, in order, then those the agent's
/// turn ended without sending, in the order they were sent, joined, or a
/// refused slash command, with `why`. A view puts it back in its input. A
/// failed turn's message comes back as the conversation holds it, after
/// Prepare, its text only; nothing else keeps it, so it does not outlive
/// a restart unless sent again. Only the local user's own messages come
/// back: a titled user's message, such as a chat bridge's, is taken out
/// without coming back, and an agent's or a plugin's keeps its place.
#[derive(Message, Clone, Debug)]
pub struct Recalled {
    pub agent: Entity,
    pub text: String,
    /// Why a command was refused.
    pub why: Option<String>,
}

/// On a message ([`Incoming`]) the kernel delivered into a turn: the turn whose
/// model call it went with, the turn it started or the running turn it steered
/// or carried on. Inserted when the message goes into the conversation, with
/// its answer. It is no hold: a turn's end does not wait for it. An
/// `Inform` message to an idle agent, and what a turn that ended some other way
/// puts in the conversation, go with no turn and have none. The message
/// is despawned once it settles, so a plugin that marks the turn does so
/// as this is added (`On<Add<DeliveredIn>>`) and finds the turn's calls
/// by their `CallOf(turn)`.
#[derive(Component, Reflect, Clone, Copy, Debug)]
#[reflect(Component, Clone, Debug)]
pub struct DeliveredIn(pub Entity);

/// On a delivered message ([`Incoming`]): the id of the entry it became in its agent's
/// conversation. Inserted with [`DeliveredIn`], or alone for a message that went with no turn.
/// Not reflected: rig-core's types are not `Reflect`.
#[derive(Component, Clone, Copy, Debug)]
pub struct DeliveredAs(pub MessageId);

/// On an agent whose failed turn took the user's unanswered messages out
/// of its conversation: their texts, in order, which go back to the views
/// before the messages the turn ended without sending ([`settle_unsent`]).
#[derive(Component, Debug)]
pub(crate) struct Unanswered(pub(crate) Vec<String>);

/// On a message its agent accepted and had not sent when the turn it
/// waited for ended, however it ended, or that a restart brought back to
/// an idle agent. In Gate a plugin keeps it in the inbox by removing this,
/// so it goes with the agent's next model call as its mode says, or takes
/// it over by deciding it. Otherwise, once every plugin had its say
/// ([`GateSystems::Fallback`](super::stage::GateSystems::Fallback)), the
/// kernel hands the user's back to the views as one [`Recalled`] and puts
/// the others in the conversation for the next turn. Not on exit: the
/// inbox stays saved for the restart. One no gate had let through before the
/// restart is judged first when a plugin keeps it, as new work.
#[derive(Component, Clone, Debug)]
#[component(on_insert = moved::<Unsent>, on_remove = moved::<Unsent>)]
pub struct Unsent {
    /// How the turn ended; `None` after a restart.
    pub ended: Option<TurnOutcome>,
}

/// On a message on its way to an agent: the aside of the agent's
/// conversation that keeps it for a restart. The aside goes with it.
#[derive(Component, Clone, Copy, Debug)]
#[component(on_discard = drop_copy)]
pub(crate) struct InboxMark {
    agent: Entity,
    id: AsideId,
    /// Whether the agent accepted it, set as it does. The kind of the aside
    /// is written from this; a draft a restart hands back is [`Started`] and
    /// was not.
    pub(crate) accepted: bool,
}

fn drop_copy(mut world: DeferredWorld, context: HookContext) {
    if let Some(&InboxMark { agent, id, .. }) = world.get(context.entity)
        && let Some(mut conversation) = world.get_mut::<Conversation>(agent)
    {
        conversation.remove_aside(id);
    }
}

/// The messages kept for `agent` in its `conversation`, each with its mark.
pub(crate) fn kept(agent: Entity, conversation: &Conversation) -> Vec<(InboxMark, Incoming)> {
    let read = |(id, aside): (AsideId, &Aside)| {
        let accepted = aside.kind == INBOX;
        let message = aside.read(if accepted { INBOX } else { INBOX_HELD })?;
        let mark = InboxMark {
            agent,
            id,
            accepted,
        };
        Some((mark, message))
    };
    conversation.asides().filter_map(read).collect()
}

/// Keeps each message no one answered yet in its agent's conversation, as
/// it is at the end of the frame, for a restart ([`SaveInbox`]). Writes
/// only what differs from the copy it has, in its place; a message for
/// another agent now moves to that one's.
///
/// [`SaveInbox`]: crate::SaveInbox
pub(crate) fn save_inbox(
    open: Query<
        (
            Entity,
            &Effect,
            &Incoming,
            &ForAgent,
            Has<Started>,
            Option<&InboxMark>,
        ),
        (
            (Without<Outcome>, Without<SupersededBy>),
            Or<(
                Changed<Incoming>,
                Changed<ForAgent>,
                Added<Started>,
                Without<InboxMark>,
            )>,
        ),
    >,
    mut agents: Query<&mut Conversation>,
    mut commands: Commands,
) {
    let mut open: Vec<_> = open.iter().collect();
    open.sort_unstable_by_key(|(_, effect, ..)| effect.id());
    for (entity, _, message, &ForAgent(agent), started, mark) in open {
        let Ok(mut conversation) = agents.get_mut(agent) else {
            continue;
        };
        let accepted = mark.map_or(started, |mark| mark.accepted);
        let kind = if accepted { INBOX } else { INBOX_HELD };
        let value = serde_json::to_value(message).unwrap_or_default();
        let copy = Aside::new(kind, Author::rig(), value);
        let mark = mark.filter(|mark| mark.agent == agent);
        if let Some(mark) = mark
            && let Some(old) = conversation.aside(mark.id)
        {
            // It keeps its place.
            let copy = copy.after(old.after);
            if *old != copy {
                conversation.replace_aside(mark.id, copy);
            }
            continue;
        }
        let last = conversation.entries().next_back().map(|entry| entry.id);
        let id = conversation.add_aside(copy.after(last));
        commands.entity(entity).try_insert(InboxMark {
            agent,
            id,
            accepted,
        });
    }
}

/// Drops the copy of a message once it is answered, or another goes in its
/// place.
pub(crate) fn unmark(done: On<Insert<(Outcome, SupersededBy)>>, mut commands: Commands) {
    commands.entity(done.entity).try_remove::<InboxMark>();
}

/// Admits again a message that a restart handed back before its agent accepted
/// it and that a plugin keeps: every gate sees it in the next pass.
pub(crate) fn judge_kept(
    kept: On<Remove<Unsent>>,
    messages: Query<&InboxMark, Without<Outcome>>,
    mut commands: Commands,
) {
    if messages.get(kept.entity).is_ok_and(|mark| !mark.accepted) {
        commands
            .entity(kept.entity)
            .try_remove::<(Started, Admitted)>();
    }
}

/// Spawns a [`Deliver`]'s message for its agent.
pub(crate) fn on_deliver(
    deliver: On<Deliver>,
    agents: Query<(), With<Agent>>,
    mut commands: Commands,
) {
    if agents.contains(deliver.entity) {
        commands.spawn((deliver.message.clone(), ForAgent(deliver.entity)));
    }
}

/// Puts a new message under the effect its agent's work is recorded
/// under, unless it names a parent, and wakes the loop: the frame that
/// sent it may have run its stages already.
fn sent(mut world: DeferredWorld, context: HookContext) {
    let entity = context.entity;
    let parent = world
        .get::<ForAgent>(entity)
        .and_then(|agent| world.get::<EffectParent>(agent.0))
        .map(|parent| parent.0);
    if let Some(parent) = parent
        && let Some(mut effect) = world.get_mut::<Effect>(entity)
        && effect.parent.is_none()
    {
        effect.parent = Some(parent);
    }
    if let Some(wake) = world.get_resource::<Wake>() {
        wake.wake();
    }
}

/// An ordinary incoming message may be redirected. A receipt has already
/// promised its result to one particular agent. Keep the reverse work link
/// bound to that agent, even if a gate replaces or removes the relationship.
pub(crate) fn keep_recipient(
    changed: On<Discard<ForAgent>>,
    bound: Query<(), Or<(With<BackgroundResult>, With<Detached>)>>,
    mut commands: Commands,
) {
    let entity = changed.entity;
    if !bound.contains(entity) {
        return;
    }
    commands.queue(move |world: &mut World| {
        let Some(owner) = world
            .get::<BackgroundResult>(entity)
            .map(BackgroundResult::agent)
            .or_else(|| world.get::<Detached>(entity).map(Detached::agent))
        else {
            return;
        };
        if world.get::<ForAgent>(entity).map(|of| of.0) == Some(owner) {
            return;
        }
        if world.get::<Agent>(owner).is_some() {
            world.entity_mut(entity).insert(ForAgent(owner));
        } else {
            world.despawn(entity);
        }
    });
}

/// Accepts each message about to start, in the order they were sent, unless a
/// Gate system failed this pass, in [`Stage::Start`]: gives an idle agent the
/// message at once and starts a turn with it, with every message accepted with
/// it, unless it is an `Inform` message, which is kept for the next turn; and
/// keeps it, [`Started`], for a busy agent. A restart carries nothing on by
/// itself, so a [`Restored`] message that goes straight through is kept as an
/// `Inform` one is; one that was held in this run was let go by someone.
pub(crate) fn accept(
    mut ready: Query<
        (
            Entity,
            &Effect,
            &Incoming,
            Option<&ForAgent>,
            (Has<Restored>, Ref<Admitted>, Option<&mut InboxMark>),
        ),
        ReadyToStart,
    >,
    mut agents: Query<(&mut Conversation, Option<&Connection>, Has<ActiveTurn>), With<Agent>>,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    let mut ready: Vec<_> = ready.iter_mut().collect();
    ready.sort_unstable_by_key(|(_, effect, ..)| effect.id());
    let at = SystemTime::now();
    // The agents whose turn starts with this pass's messages, and the turn.
    let mut starting = HashMap::new();
    for (entity, effect, message, agent, (restored, admitted, mark)) in ready {
        let Some((agent, (mut conversation, connection, busy))) =
            agent.and_then(|&ForAgent(id)| Some((id, agents.get_mut(id).ok()?)))
        else {
            let why = ErrorReport::new(ErrorKind::Internal, "a message needs an agent");
            commands.entity(entity).try_insert_if_new(Outcome(Err(why)));
            continue;
        };
        if message.is_empty() {
            commands
                .entity(entity)
                .try_insert_if_new(Outcome::custom("empty"));
            continue;
        }
        if busy {
            commands.entity(entity).try_insert(Started { at });
            if let Some(mut mark) = mark {
                mark.accepted = true;
            }
            continue;
        }
        // An `Inform` message alone cannot start a turn.
        let quiet = message.mode == DeliveryMode::Inform || restored && admitted.is_added();
        let joins = starting.get(&agent).copied();
        let turn = joins.or_else(|| (!quiet).then(|| commands.spawn(TurnOf(agent)).id()));
        commands.entity(entity).try_insert(Started { at });
        deliver(
            agent,
            connection,
            [(entity, message)],
            &mut conversation,
            &mut notices,
            (turn, &mut commands),
        );
        let Some(turn) = turn else {
            conversation.halt(Halt::Kept);
            continue;
        };
        if joins.is_none() {
            starting.insert(agent, turn);
            // The turn's first call is the message's work.
            commands.spawn((
                turn_call(turn, agent),
                Effect::with_parent_id(Some(effect.id())),
            ));
        }
    }
}

/// Carries on each turn proposed [`TurnOutcome::Answered`] whose agent
/// accepted any but an Inform message this pass, in [`Stage::Start`]: the
/// outcome is taken off, what carries the turn on goes into the
/// conversation, and the model is called again.
pub(crate) fn carry_on_accepted(
    accepted: Query<(&Incoming, &ForAgent), (Added<Started>, Without<Outcome>)>,
    mut agents: Query<(&mut Conversation, Option<&Connection>, &ActiveTurn)>,
    turns: Query<(&TurnOutcome, Option<&Holds>)>,
    inboxes: Inboxes,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    let mut carried = HashSet::new();
    for (message, &ForAgent(agent)) in &accepted {
        if message.mode == DeliveryMode::Inform || !carried.insert(agent) {
            continue;
        }
        let Ok((mut log, connection, active)) = agents.get_mut(agent) else {
            continue;
        };
        let turn = active.turn();
        let Ok((TurnOutcome::Answered(_), holds)) = turns.get(turn) else {
            continue;
        };
        let Some(next) = inboxes.carry_on(agent) else {
            continue;
        };
        let into = (Some(turn), &mut commands);
        deliver(agent, connection, next, &mut log, &mut notices, into);
        take_outcome(&mut commands, turn, holds);
        commands.spawn(turn_call(turn, agent));
    }
}

/// The messages agents accepted and were not given yet, as the kernel
/// reads them. A message decided is out the moment it is, though its
/// decision becomes its [`Outcome`] only at Start.
#[derive(SystemParam)]
pub(crate) struct Inboxes<'w, 's> {
    work: Query<'w, 's, &'static AgentWork>,
    accepted: Query<
        'w,
        's,
        (
            Entity,
            &'static Effect,
            &'static Incoming,
            &'static Decision,
            Option<&'static InboxMark>,
        ),
        (
            With<Started>,
            Without<Outcome>,
            Without<Settled>,
            Without<SupersededBy>,
        ),
    >,
    /// Not a message that settled, or that another superseded: its
    /// successor is on its way in its place.
    on_the_way: Query<
        'w,
        's,
        (&'static Incoming, &'static Decision),
        (
            Without<Started>,
            Without<Outcome>,
            Without<Settled>,
            Without<SupersededBy>,
        ),
    >,
}

impl Inboxes<'_, '_> {
    fn pending(&self, agent: Entity) -> impl Iterator<Item = (Entity, &Effect, &Incoming)> {
        let work = self.work.relationship_sources::<AgentWork>(agent);
        self.accepted.iter_many(work).flatten().filter_map(
            |(entity, effect, message, decision, mark)| {
                // Else it goes back to the input, once nothing holds it.
                let accepted = mark.is_none_or(|mark| mark.accepted);
                (accepted && !decision.is_decided()).then_some((entity, effect, message))
            },
        )
    }

    /// What `agent` accepted and was not given yet, oldest first.
    pub(crate) fn of(&self, agent: Entity) -> Vec<(Entity, &Effect, &Incoming)> {
        let mut waiting: Vec<_> = self.pending(agent).collect();
        waiting.sort_unstable_by_key(|(_, effect, ..)| effect.id());
        waiting
    }

    /// Whether any but an Inform message to `agent` is on its way: spawned,
    /// not accepted, not decided.
    pub(crate) fn coming(&self, agent: Entity) -> bool {
        let work = self.work.relationship_sources::<AgentWork>(agent);
        self.on_the_way
            .iter_many(work)
            .flatten()
            .any(|(message, decision)| {
                message.mode != DeliveryMode::Inform && !decision.is_decided()
            })
    }

    /// Whether a message leaves the calls of `agent`'s reply behind.
    pub(crate) fn interrupts(&self, agent: Entity) -> bool {
        self.pending(agent)
            .any(|(_, _, message)| message.mode == DeliveryMode::Steer)
    }

    /// What joins the turn carries it on before anything queued. Inform
    /// messages accompany either but never carry a turn on alone.
    pub(crate) fn carry_on(
        &self,
        agent: Entity,
    ) -> Option<impl Iterator<Item = (Entity, &Incoming)>> {
        let waiting = self.of(agent);
        let has = |is: fn(DeliveryMode) -> bool| waiting.iter().any(|(.., it)| is(it.mode));
        let joins = has(DeliveryMode::joins_turn);
        if !joins && !has(|mode| mode == DeliveryMode::Queue) {
            return None;
        }
        Some(waiting.into_iter().filter_map(move |(entity, _, message)| {
            (!joins || message.mode != DeliveryMode::Queue).then_some((entity, message))
        }))
    }
}

/// Marks what the agent of a turn that just ended accepted and did not
/// send [`Unsent`], unless the app is [`Exiting`].
pub(crate) fn unsent_on_turn_end(
    end: On<Remove<TurnOf>>,
    turns: Query<(&TurnOf, Option<&TurnOutcome>)>,
    inboxes: Inboxes,
    exiting: Option<Res<Exiting>>,
    mut commands: Commands,
) {
    let Ok((&TurnOf(agent), ended)) = turns.get(end.entity) else {
        return;
    };
    if exiting.is_some() {
        return;
    }
    for (message, ..) in inboxes.of(agent) {
        let ended = ended.cloned();
        commands.entity(message).try_insert(Unsent { ended });
    }
}

/// Settles each [`Unsent`] message nothing kept, holds or decided, in
/// [`GateSystems::Fallback`](super::stage::GateSystems::Fallback): an
/// idle agent hands the user's back to the views, joined in one
/// [`Recalled`] in the order they were sent after any [`Unanswered`] ones,
/// and puts the others in its conversation, left halted for the next turn;
/// a busy agent keeps them for its running turn, but for what the user sent
/// and it had not accepted before a restart, which goes back too.
pub(crate) fn settle_unsent(
    unsent: Query<
        (
            Entity,
            &Effect,
            &Incoming,
            &ForAgent,
            &Decision,
            Option<&InboxMark>,
        ),
        (
            With<Unsent>,
            Without<Outcome>,
            Without<Holds>,
            Without<SupersededBy>,
        ),
    >,
    mut agents: Query<(&mut Conversation, Option<&Connection>, Has<ActiveTurn>)>,
    unanswered: Query<(Entity, &Unanswered)>,
    mut commands: Commands,
    mut recalled: MessageWriter<Recalled>,
    mut notices: MessageWriter<Notice>,
) {
    let mut unsent: Vec<_> = unsent.iter().collect();
    unsent.sort_unstable_by_key(|(_, effect, ..)| effect.id());
    let mut typed: HashMap<Entity, Vec<String>> = HashMap::new();
    for (agent, Unanswered(texts)) in &unanswered {
        commands.entity(agent).try_remove::<Unanswered>();
        let texts = texts.iter().map(|text| text.trim().to_owned());
        typed.entry(agent).or_default().extend(texts);
    }
    for (entity, _, message, &ForAgent(agent), decision, mark) in unsent {
        let Ok((mut conversation, connection, busy)) = agents.get_mut(agent) else {
            continue;
        };
        if decision.is_decided() {
            continue;
        }
        let draft = mark.is_some_and(|mark| !mark.accepted);
        if busy && !draft {
            commands.entity(entity).try_remove::<Unsent>();
        } else if draft || message.author == Author::user() {
            commands
                .entity(entity)
                .try_insert_if_new(Outcome::custom("recalled"));
            // Not the notes to the model about the files it names.
            let own = texts(&message.parts).filter(|text| !is_attachment_text(text));
            let text = own.collect::<Vec<_>>().join("\n").trim().to_owned();
            typed.entry(agent).or_default().push(text);
        } else {
            deliver(
                agent,
                connection,
                [(entity, message)],
                &mut conversation,
                &mut notices,
                (None, &mut commands),
            );
            conversation.halt(Halt::Kept);
        }
    }
    for (agent, typed) in typed {
        recalled.write(Recalled {
            agent,
            text: typed.join("\n\n"),
            why: None,
        });
    }
}

/// The payload of a message's effect record (custom kind `message`): its
/// joined text, author and mode, without its attachments.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MessageRecord {
    pub text: String,
    /// Who wrote it.
    pub author: Author,
    /// When it went to a busy agent's model.
    pub mode: DeliveryMode,
}

impl MessageRecord {
    /// The kind of a message's record.
    pub const KIND: &str = "message";

    /// The message a record of `kind` is about, if it is a message's.
    pub fn read(kind: &EffectKind) -> Option<Self> {
        match kind {
            EffectKind::Custom { kind, payload } if &**kind == Self::KIND => {
                rig_core::json_utils::from_value(payload).ok()
            }
            _ => None,
        }
    }
}

/// The record's handler key and kind of a message.
pub(crate) fn message_kind(message: &Incoming) -> (HandlerKey, EffectKind) {
    let record = MessageRecord {
        text: message.joined_text(),
        author: message.author.clone(),
        mode: message.mode,
    };
    let kind = EffectKind::Custom {
        kind: Arc::from(MessageRecord::KIND),
        payload: serde_json::to_value(record).unwrap_or_default(),
    };
    (HandlerKey::new(MessageRecord::KIND), kind)
}

/// Puts each of `messages`, accepted by `agent`, in its `conversation`
/// and answers it as delivered, [`DeliveredIn`] the turn `into` names, if
/// any. Each goes in as a user message of its own by its author: its parts
/// in order, each attachment the model of `connection` takes and each text
/// trimmed except literal host output. The first text is headed by its author when not the
/// user's own. The author is kept, and logged, unless it is the plain
/// user, so a user's message with a title keeps it.
pub(crate) fn deliver<'a>(
    agent: Entity,
    connection: Option<&Connection>,
    messages: impl IntoIterator<Item = (Entity, &'a Incoming)>,
    conversation: &mut Conversation,
    notices: &mut MessageWriter<Notice>,
    (into, commands): (Option<Entity>, &mut Commands),
) {
    let spec = connection.map(|connection| &*connection.spec);
    for (entity, message) in messages {
        let mut header = message.author.header();
        let mut content = Vec::with_capacity(message.parts.len());
        for part in &message.parts {
            match part {
                MessagePart::Text(text) => {
                    let text = match message.author.kind {
                        AuthorKind::Rig if message.literal => text.as_str(),
                        _ => text.trim(),
                    };
                    let text = match header.take() {
                        Some(header) if text.is_empty() => header,
                        Some(header) => format!("{header}\n{text}"),
                        None => text.to_owned(),
                    };
                    if !text.is_empty() {
                        content.push(UserContent::text(text));
                    }
                }
                MessagePart::Attachment(Attachment {
                    label,
                    content: UserContent::Image(_),
                }) if !spec.is_some_and(|model| model.input.image) => {
                    let why = match spec {
                        Some(model) => format!("{} does not read images", model.display_name),
                        None => "No model is connected".to_owned(),
                    };
                    notices.write(Notice::info(
                        agent,
                        format!("{why}, so {label} is sent as its name only."),
                    ));
                    content.push(UserContent::text(label));
                }
                MessagePart::Attachment(attachment) => content.push(attachment.content.clone()),
            }
        }
        if let Some(header) = header {
            content.insert(0, UserContent::text(header));
        }
        let entry = Entry::new(Message::User { content });
        let entry = match message.author == Author::user() {
            true => entry,
            false => entry.by(message.author.clone()),
        };
        let id = conversation.push(entry);
        let mut delivered = commands.entity(entity);
        delivered.try_insert_if_new(Outcome::custom("delivered"));
        match into {
            Some(turn) => delivered.try_insert((DeliveredAs(id), DeliveredIn(turn))),
            None => delivered.try_insert(DeliveredAs(id)),
        };
    }
}

/// The text parts of `parts`, in order.
fn texts(parts: &[MessagePart]) -> impl Iterator<Item = &str> {
    parts.iter().filter_map(|part| match part {
        MessagePart::Text(text) => Some(text.as_str()),
        MessagePart::Attachment(_) => None,
    })
}

#[cfg(test)]
mod tests;
