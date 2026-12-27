//! The record of a session: a line of JSON for each message, model call and
//! tool call of its agent, in the order they settled.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use bevy_ecs::error::Result;
use rig_harness::harness_protocol::SessionId;
use rig_harness::prelude::*;
use rig_harness::rig_core::completion::Message;
use rig_harness::rig_core::effect::{Answered, Disposition, EffectId, EffectRecord};
use serde::{Deserialize, Serialize};

/// The record, in the session's plugin files.
const FILE: &str = "session-replay/record.jsonl";

#[derive(Serialize, Deserialize)]
pub(super) struct Line {
    pub(super) record: EffectRecord,
    pub(super) seen: Seen,
}

/// What the kernel's record of a call does not say.
#[derive(Serialize, Deserialize, Default)]
pub(super) struct Seen {
    /// The message as it was typed, before a plugin edited it.
    message: Option<Incoming>,
    /// What stopped the call's turn, if that settled it.
    pub(super) stopped: Option<StopCause>,
    /// What a stopped reply had streamed.
    streamed: Vec<AssistantContent>,
}

impl Seen {
    /// What a stopped reply had streamed, for the call that replays it.
    pub(super) fn partial(&self) -> Partial {
        let mut partial = Partial::default();
        for part in &self.streamed {
            match part {
                AssistantContent::Text(text) => partial.text += &text.text,
                AssistantContent::Reasoning(thought) => partial.reasoning += &thought.text,
                AssistantContent::ToolCall(call) => partial.calls.push(call.clone().into()),
                _ => {}
            }
        }
        partial
    }
}

/// On a message: as it was typed.
#[derive(Component)]
pub(super) struct Typed(Incoming);

/// What settled in this frame, until its record is written.
#[derive(Resource, Default)]
pub(super) struct Kept(HashMap<EffectId, Seen>);

pub(super) fn keep_typed(
    sent: On<Add<Incoming>>,
    messages: Query<&Incoming>,
    mut commands: Commands,
) {
    if let Ok(message) = messages.get(sent.entity) {
        commands.entity(sent.entity).insert(Typed(message.clone()));
    }
}

/// Keeps what is gone once the record of a message or a turn's call comes.
pub(super) fn keep_settled(
    settled: On<Add<Settled>>,
    effects: Query<
        (&Effect, Option<&Typed>, Option<&CallOf>, Option<&Partial>),
        Or<(With<Typed>, With<TurnCall>, With<InReply>)>,
    >,
    turns: Query<&TurnOutcome>,
    mut kept: ResMut<Kept>,
) {
    let Ok((effect, typed, turn, partial)) = effects.get(settled.entity) else {
        return;
    };
    let ended = turn.and_then(|&CallOf(turn)| turns.get(turn).ok());
    let mut seen = Seen {
        message: typed.map(|typed| typed.0.clone()),
        ..Seen::default()
    };
    if let Some(TurnOutcome::Stopped(stop)) = ended {
        seen.stopped = Some(stop.cause().clone());
        seen.streamed = partial.map(Partial::stopped).unwrap_or_default();
    }
    kept.0.insert(effect.id(), seen);
}

/// Writes what settled in this frame.
pub(super) fn write(
    mut records: MessageReader<EffectRecorded>,
    mut kept: ResMut<Kept>,
    data: Res<PluginData>,
) -> Result {
    let mut lines = Vec::new();
    for EffectRecorded(record) in records.read() {
        if let Some(seen) = kept.0.remove(&record.id) {
            let record = record.clone();
            lines.extend(serde_json::to_vec(&Line { record, seen })?);
            lines.push(b'\n');
        }
    }
    if !lines.is_empty() {
        data.session.append_file(FILE, &lines)?;
    }
    Ok(())
}

/// A message of the user's.
struct Sent {
    /// How many requests were answered before it was given to the agent.
    after: usize,
    /// Whether it went into a turn that ran.
    meanwhile: bool,
    message: Incoming,
}

/// The record that is replayed: what is left of it, and how far it is.
#[derive(Resource)]
pub(super) struct Replay {
    messages: VecDeque<Sent>,
    pub(super) requests: VecDeque<Line>,
    pub(super) calls: HashMap<CallRef, Line>,
    /// What the session came to.
    pub(super) conversation: Vec<Arc<Message>>,
    pub(super) asked: usize,
    pub(super) called: usize,
    /// Whether the replay ended.
    pub(super) over: bool,
}

impl Replay {
    /// Reads the record of the session `id`, changing nothing of it.
    pub(super) fn load(world: &World, id: &str) -> Result<Self> {
        let id: SessionId = id.parse()?;
        let dir = RigHome::of(world).session(&id);
        let own = world.get_resource::<SessionPaths>();
        if own.is_some_and(|own| own.path() == dir.path()) {
            return Err("a session is replayed in another one".into());
        }
        let stores = world.resource::<StoreOpener>();
        let session = Session::read(&*stores.open(&dir)?)?;
        let [agent] = session.agents.as_slice() else {
            return Err("only a session with one agent is replayed".into());
        };
        let lines = PluginData::of(stores, &dir)?.read_file(FILE)?;
        let mut replay = Self {
            messages: VecDeque::new(),
            requests: VecDeque::new(),
            calls: HashMap::new(),
            conversation: agent.conversation.messages().to_vec(),
            asked: 0,
            called: 0,
            over: false,
        };
        for line in serde_json::Deserializer::from_slice(&lines).into_iter() {
            replay.add(line?);
        }
        let turn = |at: usize| Some(replay.requests.get(at)?.record.turn);
        for sent in &mut replay.messages {
            let before = sent.after.checked_sub(1).and_then(turn);
            sent.meanwhile = before.is_some() && before == turn(sent.after);
        }
        Ok(replay)
    }

    fn add(&mut self, mut line: Line) {
        if let Some(message) = line.seen.message.take() {
            let delivered = matches!(&line.record.outcome,
                Ok(Answered::Custom { payload }) if payload == "delivered");
            // The plugins send theirs again themselves.
            if delivered && message.author.kind == AuthorKind::User {
                self.messages.push_back(Sent {
                    after: self.requests.len(),
                    meanwhile: false,
                    message,
                });
            }
        } else if let Some(place) = line.record.call {
            // What replaced a call has its place, and its answer.
            if line.record.disposition != Disposition::Superseded {
                self.calls.insert(place, line);
            }
        } else {
            self.requests.push_back(line);
        }
    }

    /// The messages that came while the last request ran.
    pub(super) fn sent_meanwhile(&mut self) -> Vec<Incoming> {
        let asked = self.asked;
        self.take(|sent| sent.meanwhile && sent.after == asked)
    }

    /// The messages that started the next turn.
    pub(super) fn sent_next(&mut self) -> Vec<Incoming> {
        let next = self.messages.front().map(|sent| sent.after);
        self.take(|sent| Some(sent.after) == next)
    }

    fn take(&mut self, next: impl Fn(&Sent) -> bool) -> Vec<Incoming> {
        let many = self.messages.iter().take_while(|sent| next(sent)).count();
        let taken = self.messages.drain(..many);
        taken.map(|sent| sent.message).collect()
    }
}
