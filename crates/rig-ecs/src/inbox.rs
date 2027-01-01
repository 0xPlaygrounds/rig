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
//! Of what a turn ends without sending, the kernel hands what the user
//! typed back to the views as [`Recalled`] and keeps what agents and
//! plugins sent for the next turn, unless a plugin takes it over in Gate.
//! A message cannot be held: a plugin that needs time for one takes it over
//! and sends its own later. The inbox is saved with the conversation and
//! restored after a restart. [`Recalled`] and [`DeliveredIn`] have the full rules.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use bevy_ecs::lifecycle::HookContext;
use bevy_ecs::prelude::*;
use bevy_ecs::system::SystemParam;
use bevy_ecs::world::DeferredWorld;
use bevy_reflect::prelude::*;
use rig_core::completion::Message;
use rig_core::conversation::{Aside, AsideId, Author, AuthorKind, Entry, Halt, MessageId, Note};
use rig_core::effect::{EffectKind, HandlerKey};
use rig_core::error::{ErrorKind, ErrorReport};
use rig_core::message::UserContent;
use serde::{Deserialize, Serialize};
use web_time::SystemTime;

use super::agent::{
    ActiveTurn, Agent, AgentId, Conversation, EffectParent, Notice, TurnOf, TurnOutcome,
};
use super::model::Connection;
use super::restore::Restored;
#[cfg(doc)]
use super::stage::Stage;
use super::stage::{
    AgentWork, Decision, Effect, ForAgent, Holds, Outcome, ReadyToStart, Resolution, Settled,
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
/// Gate by deciding it ([`Decision`]); once accepted, it is [`Started`] until the kernel answers
/// it. A message with no text and no attachment is ignored. A message a
/// restart brings back is admitted again ([`Restored`]), so a Prepare
/// system that adds to messages skips those.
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
/// Or, after them, what the user sent and an exit caught before the agent
/// accepted it: the asides that keep those texts go once they are told.
#[derive(Component, Debug)]
#[component(on_insert = moved::<Unanswered>)]
pub(crate) struct Unanswered {
    pub(crate) texts: Vec<String>,
    pub(crate) kept: Vec<AsideId>,
}

/// The kind of the aside that keeps a message its agent accepted, its value
/// the message, saved with the conversation until it is answered.
const INBOX: &str = "rig.inbox";
/// The same of a message its agent had not accepted yet, as at an exit, or when
/// it is [`Promised`].
const INBOX_HELD: &str = "rig.inbox.held";

/// On a message whose sender was told that it arrived: it is kept for a restart
/// from its first frame on, and not only once its agent accepted it. Spawn it
/// with the message. What a restart brings back is [`Restored`] instead.
#[derive(Component, Reflect, Clone, Copy, Debug, Default)]
#[reflect(Component, Default)]
pub struct Promised;

/// Whether a message of an author may be taken into a turn now: a plugin's answer
/// for the senders that it lets in and can take out again. `None` for any other.
///
/// It is asked as a turn takes the message, and nowhere before, so what it says has
/// to be true at that moment. A message it says no to stays in the inbox. So does
/// every one it answers for until a turn takes it, also after a restart, and each
/// has a request id of its own ([`Author::request`]).
#[derive(Resource, Clone)]
pub struct InboxGate(pub Arc<dyn Fn(&Author) -> Option<bool> + Send + Sync>);

/// Finishes each move of a message that the end of the log cut in two: one that is in
/// `conversation` or was given back in a note is in no inbox, and one that was given
/// back is not in the conversation. Its request says which it is.
pub(crate) fn finish_moves(conversation: &mut Conversation, InboxGate(gate): &InboxGate) {
    let name = |author: Option<&Author>| {
        let author = author.filter(|author| gate(author).is_some())?;
        author.request.clone()
    };
    let notes = conversation.asides();
    let notes = notes.filter(|(_, aside)| aside.kind == Note::KIND);
    let given: HashSet<_> = notes
        .filter_map(|(_, note)| name(Some(&note.author)))
        .collect();
    for at in (0..conversation.messages().len()).rev() {
        if name(conversation.author(at)).is_some_and(|it| given.contains(&it)) {
            conversation.splice(at..at + 1, [], Author::rig());
        }
    }
    let entries = conversation.entries();
    let there: HashSet<_> = entries.filter_map(|entry| name(entry.author)).collect();
    let copies = conversation.asides().filter_map(|(id, aside)| {
        let copy = [INBOX, INBOX_HELD].contains(&aside.kind.as_str());
        let message: Incoming = aside.read(&aside.kind).filter(|_| copy)?;
        let it = name(Some(&message.author))?;
        (there.contains(&it) || given.contains(&it)).then_some(id)
    });
    for id in copies.collect::<Vec<_>>() {
        conversation.remove_aside(id);
    }
}

/// On a message kept for a restart: the aside that keeps it, and the agent
/// whose conversation has it. The message may be [`ForAgent`] another by now,
/// and an aside's id means nothing in another conversation. However the
/// message loses this, answered or despawned, the aside goes with it.
#[derive(Component, Clone, Copy, Debug)]
#[component(on_discard = drop_copy)]
pub(crate) struct InboxMark {
    agent: Entity,
    pub(crate) id: AsideId,
}

fn drop_copy(mut world: DeferredWorld, context: HookContext) {
    if let Some(&InboxMark { agent, id }) = world.get(context.entity)
        && let Some(mut conversation) = world.get_mut::<Conversation>(agent)
    {
        conversation.remove_aside(id);
    }
}

/// Keeps each message for a restart as it is at the end of the frame, in the
/// conversation of the agent it is for by then ([`SaveInbox`](crate::SaveInbox)):
/// one its agent accepted, one that is [`Promised`] or that a restart brought
/// back, and at an exit every other. Not one that is decided, replaced, settled,
/// or for no agent.
pub(crate) fn save_inbox(
    open: Query<
        (
            Entity,
            &Effect,
            &Incoming,
            Option<&ForAgent>,
            &Decision,
            (
                Has<Started>,
                Has<Restored>,
                Has<Promised>,
                Has<SupersededBy>,
            ),
            Option<&InboxMark>,
        ),
        (
            (Without<Outcome>, Without<Settled>),
            Or<(
                Changed<Incoming>,
                Changed<ForAgent>,
                Changed<Decision>,
                Added<Started>,
                With<SupersededBy>,
                Without<ForAgent>,
                Without<InboxMark>,
            )>,
        ),
    >,
    exiting: Option<Res<Exiting>>,
    mut agents: Query<(&AgentId, &mut Conversation), With<Agent>>,
    mut commands: Commands,
) {
    let open = open.iter().sort_by_key::<&Effect, _>(|effect| effect.id());
    for (entity, _, message, of, decision, state, mark) in open {
        let (accepted, restored, promised, replaced) = state;
        let keeps = accepted || restored || promised || exiting.is_some();
        let agent = of.filter(|_| keeps && !replaced && !decision.is_decided());
        let Some((agent, (owner, mut conversation))) =
            agent.and_then(|&ForAgent(agent)| Some((agent, agents.get_mut(agent).ok()?)))
        else {
            commands.entity(entity).try_remove::<InboxMark>();
            continue;
        };
        let kind = if accepted { INBOX } else { INBOX_HELD };
        let author = Author {
            from: Some(owner.0.clone()),
            ..Author::rig()
        };
        let value = serde_json::to_value(message).unwrap_or_default();
        let copy = Aside::new(kind, author, value);
        if let Some(&InboxMark { id, .. }) = mark.filter(|mark| mark.agent == agent)
            && let Some(old) = conversation.aside(id)
        {
            // It keeps its place.
            let copy = copy.after(old.after);
            if *old != copy {
                conversation.replace_aside(id, copy);
            }
            continue;
        }
        let last = conversation.entries().next_back().map(|entry| entry.id);
        let id = conversation.add_aside(copy.after(last));
        // Inserted over itself, a mark would drop the copy just made.
        if mark.is_none_or(|mark| mark.agent != agent || mark.id != id) {
            commands.entity(entity).try_insert(InboxMark { agent, id });
        }
    }
}

/// The messages `conversation` keeps for `agent`, its agent `owner`, each
/// with its mark and whether the agent had accepted it. A copy that names
/// another agent, which a fork took along, goes.
pub(crate) fn kept(
    agent: Entity,
    AgentId(owner): &AgentId,
    conversation: &mut Conversation,
) -> Vec<(InboxMark, bool, Incoming)> {
    let (mut kept, mut foreign) = (Vec::new(), Vec::new());
    for (id, aside) in conversation.asides() {
        let accepted = aside.kind == INBOX;
        let Some(message) = aside.read(if accepted { INBOX } else { INBOX_HELD }) else {
            continue;
        };
        if aside.author.from.as_ref().is_none_or(|of| of == owner) {
            kept.push((InboxMark { agent, id }, accepted, message));
        } else {
            foreign.push(id);
        }
    }
    for id in foreign {
        conversation.remove_aside(id);
    }
    kept
}

/// Drops the copy of a message once it is answered or settled.
pub(crate) fn unmark(done: On<Insert<(Outcome, Settled)>>, mut commands: Commands) {
    commands.entity(done.entity).try_remove::<InboxMark>();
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
/// it, unless it is an `Inform` message or one a restart brought back
/// ([`Restored`]), which is kept for the next turn; and
/// keeps it, [`Started`], for a busy agent, or as the [`InboxGate`] says.
pub(crate) fn accept(
    ready: Query<
        (
            Entity,
            &Effect,
            &Incoming,
            Option<&ForAgent>,
            &Decision,
            Has<Restored>,
        ),
        ReadyToStart,
    >,
    mut agents: Query<(&mut Conversation, Option<&Connection>, Has<ActiveTurn>), With<Agent>>,
    inboxes: Inboxes,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    let mut ready: Vec<_> = ready.iter().collect();
    ready.sort_unstable_by_key(|(_, effect, ..)| effect.id());
    let at = SystemTime::now();
    // The agents whose turn starts with this pass's messages, and the turn.
    let mut starting = HashMap::new();
    for (entity, effect, message, agent, decision, restored) in ready {
        // Decided since the decisions were applied: the next pass answers it.
        if decision.is_decided() {
            continue;
        }
        let Some((agent, (mut conversation, connection, busy))) =
            agent.and_then(|&ForAgent(id)| Some((id, agents.get_mut(id).ok()?)))
        else {
            let why = ErrorReport::new(ErrorKind::Internal, "a message needs an agent");
            commands
                .entity(entity)
                .try_insert_if_new(Outcome::new(Err(why)));
            continue;
        };
        if message.is_empty() {
            commands
                .entity(entity)
                .try_insert_if_new(Outcome::new(Resolution::custom("empty")));
            continue;
        }
        let gate = inboxes.gate(message);
        if busy || gate == Some(false) || gate.is_some() && restored {
            commands.entity(entity).try_insert(Started { at });
            continue;
        }
        // An `Inform` message alone cannot start a turn.
        let joins = starting.get(&agent).copied();
        let starts = message.mode != DeliveryMode::Inform && !restored;
        let turn = joins.or_else(|| starts.then(|| commands.spawn(TurnOf(agent)).id()));
        commands.entity(entity).try_insert(Started { at });
        if let Some(turn) = turn.filter(|_| joins.is_none()) {
            // What waited for a turn goes before the message that starts one.
            let waited = inboxes.of(agent).into_iter();
            let waited = waited
                .filter(|(.., message)| message.mode != DeliveryMode::Queue)
                .map(|(entity, _, message)| (entity, message));
            let into = (Some(turn), &mut commands);
            deliver(
                agent,
                connection,
                waited,
                &mut conversation,
                &mut notices,
                into,
            );
        }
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
    gate: Option<Res<'w, InboxGate>>,
    work: Query<'w, 's, &'static AgentWork>,
    accepted: Query<
        'w,
        's,
        (
            Entity,
            &'static Effect,
            &'static Incoming,
            &'static Decision,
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
    /// What `agent` accepted and was not given yet.
    fn accepted(&self, agent: Entity) -> impl Iterator<Item = (Entity, &Effect, &Incoming)> {
        let work = self.work.relationship_sources::<AgentWork>(agent);
        self.accepted
            .iter_many(work)
            .flatten()
            .filter_map(|(entity, effect, message, decision)| {
                (!decision.is_decided()).then_some((entity, effect, message))
            })
    }

    /// What the [`InboxGate`] says of `message` now.
    fn gate(&self, message: &Incoming) -> Option<bool> {
        (self.gate.as_ref()?.0)(&message.author)
    }

    /// What a turn of `agent` may take of what it accepted.
    fn pending(&self, agent: Entity) -> impl Iterator<Item = (Entity, &Effect, &Incoming)> {
        self.accepted(agent)
            .filter(|(_, _, message)| self.gate(message) != Some(false))
    }

    /// What a turn of `agent` may take of what it accepted, oldest first.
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

/// Settles what each idle agent accepted and no turn sent, because the turn
/// it waited for ended or a restart brought it back, unless something
/// decided it, in [`GateSystems::Fallback`](super::stage::GateSystems::Fallback):
/// hands the user's back to the views, joined in one [`Recalled`] in the
/// order they were sent with any [`Unanswered`] ones, and puts the others
/// in the conversation, left halted for the next turn. What the [`InboxGate`]
/// answers for stays, to go along with the next turn and start none.
pub(crate) fn settle_unsent(
    inboxes: Inboxes,
    mut agents: Query<
        (
            Entity,
            &mut Conversation,
            Option<&Connection>,
            Has<ActiveTurn>,
            Option<&Unanswered>,
        ),
        With<Agent>,
    >,
    mut commands: Commands,
    mut recalled: MessageWriter<Recalled>,
    mut notices: MessageWriter<Notice>,
) {
    for (agent, mut conversation, connection, busy, unanswered) in &mut agents {
        let mut typed = Vec::new();
        let accepted = inboxes.accepted(agent).filter(|_| !busy);
        let mut unsent: Vec<_> = accepted.collect();
        unsent.sort_unstable_by_key(|(_, effect, ..)| effect.id());
        for (entity, _, message) in unsent {
            if inboxes.gate(message).is_some() {
                if message.mode != DeliveryMode::Inform {
                    let mut waits = message.clone();
                    waits.mode = DeliveryMode::Inform;
                    commands.entity(entity).try_insert(waits);
                }
                continue;
            }
            if message.author == Author::user() {
                commands
                    .entity(entity)
                    .try_insert_if_new(Outcome::new(Resolution::custom("recalled")));
                typed.push(message.joined_text().trim().to_owned());
                continue;
            }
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
        if let Some(Unanswered { texts, kept }) = unanswered {
            commands.entity(agent).try_remove::<Unanswered>();
            let at = if kept.is_empty() { 0 } else { typed.len() };
            typed.splice(at..at, texts.iter().map(|text| text.trim().to_owned()));
            for &id in kept {
                conversation.remove_aside(id);
            }
        }
        if !typed.is_empty() {
            recalled.write(Recalled {
                agent,
                text: typed.join("\n\n"),
                why: None,
            });
        }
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
        delivered.try_insert_if_new(Outcome::new(Resolution::custom("delivered")));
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
