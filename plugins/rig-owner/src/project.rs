//! What clients see of the session: a bounded [`State`] read from the
//! world, with what the terminal view also leaves out left out.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use bevy_ecs::change_detection::Tick;
use rig_harness::prelude::*;
use rig_harness::rig_core::completion::{AssistantContent, Message as Said};
use rig_harness::rig_core::conversation::pairing::answered_by;
use rig_harness::rig_core::conversation::{
    self, AuthorKind, CallRef, EntryRef, TurnEnd, attached_file, unattached,
};
use rig_harness::rig_core::message::{
    AssistantMessage, ToolResult, ToolResultContent, UserContent,
};
use rig_harness::rig_ecs::commands::{Args, SlashCommand};

use crate::requests::{Pickers, Tracking};
use crate::wire::{self, Block, CallStatus, Item, Level, OWNER_LINE_LIMIT, OwnerLine, Role, State};

/// The shortest time between two states sent while things change.
const PACE: Duration = Duration::from_millis(50);
/// The most agents shown, and bytes of them all and of one.
const AGENTS: usize = 32;
const AGENTS_BYTES: usize = 5 * 512 * 1024;
const AGENT_BYTES: usize = 384 * 1024;
/// The most bytes of text of an item, a tool's output and its arguments.
const ITEM: usize = 48 * 1024;
const OUTPUT: usize = 16 * 1024;
const ARGUMENTS: usize = 8 * 1024;
/// The most bytes of the reply in flight, its reasoning and a call of it.
const LIVE_TEXT: usize = 32 * 1024;
const LIVE_REASONING: usize = 16 * 1024;
const LIVE_ARGUMENTS: usize = 2 * 1024;
const LIVE_CALLS: usize = 16;
/// The most messages shown waiting, and bytes of one.
const QUEUED: usize = 8;
const QUEUED_TEXT: usize = 1024;
/// The most notices kept, and bytes of one.
const NOTICES: usize = 64;
const NOTICE_TEXT: usize = 4 * 1024;
/// The most commands listed, and bytes of one's help.
const COMMANDS: usize = 512;
const HELP: usize = 300;
/// The most bytes of all pickers shown whole.
const PICKERS_BYTES: usize = 768 * 1024;

/// The start of `text` within `limit` bytes, and whether it was cut.
pub(crate) fn cut(text: &str, limit: usize) -> (String, bool) {
    let mut end = limit.min(text.len());
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    let kept = text.get(..end).unwrap_or_default();
    (kept.to_owned(), end < text.len())
}

/// The end of `text` within `limit` bytes, and whether it was cut.
fn tail(text: &str, limit: usize) -> (String, bool) {
    let mut start = text.len().saturating_sub(limit);
    while !text.is_char_boundary(start) {
        start += 1;
    }
    let kept = text.get(start..).unwrap_or_default();
    (kept.to_owned(), start > 0)
}

/// A turn's id on the wire.
pub(crate) fn turn_id(turn: &Turn) -> String {
    format!("t{}", turn.index)
}

pub(crate) fn agent_id(world: &World, agent: Option<Entity>) -> Option<String> {
    Some(world.get::<AgentId>(agent?)?.0.clone())
}

/// `notice` on the wire, about the agent with the id `agent`.
pub(crate) fn notice(agent: Option<String>, notice: &Notice) -> wire::Notice {
    wire::Notice {
        seq: 0,
        agent,
        level: match notice.level {
            NoticeLevel::Info => Level::Info,
            NoticeLevel::Warn => Level::Warn,
            NoticeLevel::Error => Level::Error,
        },
        text: cut(&notice.text, NOTICE_TEXT).0,
        returned: false,
    }
}

/// The latest notices.
#[derive(Resource, Default)]
pub(crate) struct Notices {
    kept: VecDeque<wire::Notice>,
    last: u64,
}

impl Notices {
    fn push(&mut self, notice: wire::Notice) {
        self.last += 1;
        let seq = self.last;
        self.kept.push_back(wire::Notice { seq, ..notice });
        if self.kept.len() > NOTICES {
            self.kept.pop_front();
        }
    }
}

/// Keeps what rig said, and the messages that came back unsent.
pub(crate) fn note(
    mut said: MessageReader<Notice>,
    mut returned: MessageReader<Recalled>,
    agents: Query<&AgentId>,
    mut notices: ResMut<Notices>,
) {
    let id = |agent: Option<Entity>| Some(agents.get(agent?).ok()?.0.clone());
    for said in said.read() {
        notices.push(notice(id(said.agent), said));
    }
    for back in returned.read() {
        notices.push(wire::Notice {
            seq: 0,
            agent: id(Some(back.agent)),
            level: Level::Warn,
            text: cut(&back.text, NOTICE_TEXT).0,
            returned: true,
        });
    }
}

/// What was sent last, and when.
#[derive(Resource, Default)]
pub(crate) struct Published {
    state: String,
    seq: u64,
    changed: Option<Instant>,
    /// Whether a frame was asked for once the pace allows.
    asked: bool,
    /// Each agent's items, by when its conversation changed.
    items: HashMap<Entity, (Tick, Arc<Window>)>,
}

/// Sends the state when it changed, at most once per [`PACE`]. Only a
/// change starts the pace, so frames with nothing new ask for no more.
pub(crate) fn publish(world: &mut World) {
    let mut published = world.resource_mut::<Published>();
    let wait = published
        .changed
        .and_then(|at| PACE.checked_sub(at.elapsed()));
    if let Some(wait) = wait {
        if !std::mem::replace(&mut published.asked, true) {
            let wake = world.resource::<Wake>().clone();
            world.resource::<TokioRuntime>().0.spawn(async move {
                tokio::time::sleep(wait).await;
                wake.wake();
            });
        }
        return;
    }
    published.asked = false;
    published.changed = None;
    let state = fit(state(world));
    let Ok(text) = serde_json::to_string(&state) else {
        return;
    };
    let hub = Arc::clone(&world.resource::<Tracking>().hub);
    let mut published = world.resource_mut::<Published>();
    if published.state == text {
        return;
    }
    published.seq += 1;
    published.changed = Some(Instant::now());
    published.state = text;
    let line = wire::Versioned::new(OwnerLine::State {
        incarnation: hub.incarnation().to_owned(),
        seq: published.seq,
        state,
    });
    if let Ok(mut line) = serde_json::to_string(&line) {
        line.push('\n');
        hub.publish(line.into());
    }
}

/// How many bytes `value` has on the wire.
fn size(value: &impl serde::Serialize) -> usize {
    serde_json::to_string(value).map_or(usize::MAX, |text| text.len())
}

/// `state` within a line: the last agents' transcripts go first. The
/// bounds above keep to it unless the text needs much escaping.
fn fit(mut state: State) -> State {
    let room = OWNER_LINE_LIMIT - 1024;
    for at in (0..state.agents.len()).rev() {
        if size(&state) <= room {
            return state;
        }
        if let Some(agent) = state.agents.get_mut(at) {
            agent.earlier += agent.items.len();
            agent.items.clear();
            agent.live = None;
            agent.queued.clear();
        }
    }
    if size(&state) > room {
        state.notices.clear();
        state.pickers.iter_mut().for_each(hide);
    }
    state
}

/// Leaves of `picker` only what closing it takes.
fn hide(picker: &mut wire::Picker) {
    picker.items.clear();
    picker.body.clear();
    picker.title = cut(&picker.title, HELP).0;
    picker.truncated = true;
}

fn state(world: &mut World) -> State {
    Pickers::sync(world, None);
    let (agents, agents_omitted) = agents(world);
    let mut commands: Vec<_> = world
        .query::<(&Name, &SlashCommand)>()
        .iter(world)
        .map(|(name, command)| wire::Command {
            name: name.as_str().trim_start_matches('/').to_owned(),
            help: cut(&command.help, HELP).0,
            args: match command.args {
                Args::None => wire::CommandArgs::None,
                Args::Text => wire::CommandArgs::Text,
            },
        })
        .collect();
    commands.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    commands.truncate(COMMANDS);
    State {
        agents,
        agents_omitted,
        commands,
        operations: crate::operations::listed(world),
        pickers: pickers(world),
        notices: world.resource::<Notices>().kept.iter().cloned().collect(),
    }
}

fn pickers(world: &World) -> Vec<wire::Picker> {
    let mut room = PICKERS_BYTES;
    let open = world.resource::<Pickers>().0.iter();
    let shown = open.map(|open| {
        let items = open.seen.items.iter().map(|item| wire::PickerItem {
            label: item.label.clone(),
            detail: item.detail.clone(),
            more: item.more.clone(),
            checked: item.checked,
            parent: item.parent,
        });
        let mut picker = wire::Picker {
            id: open.id(),
            revision: open.revision,
            agent: agent_id(world, open.agent),
            title: open.seen.title.clone(),
            body: open.seen.body.clone(),
            items: items.collect(),
            selected: open.seen.selected,
            free_text: open.seen.free_text,
            multiple: open.seen.multiple,
            secret: open.seen.secret,
            truncated: false,
        };
        match room.checked_sub(size(&picker)) {
            Some(left) => room = left,
            None => hide(&mut picker),
        }
        picker
    });
    shown.collect()
}

/// The agents shown, the main one first, then those that work, and how
/// many were left out.
fn agents(world: &mut World) -> (Vec<wire::Agent>, usize) {
    let main = world
        .run_system_cached(|agents: MainAgentQuery| main_agent(&agents))
        .ok()
        .flatten();
    let mut found: Vec<_> = world
        .query_filtered::<(Entity, &AgentId, Has<ActiveTurn>), With<Agent>>()
        .iter(world)
        .map(|(agent, id, working)| (Some(agent) != main, !working, id.0.clone(), agent))
        .collect();
    found.sort_unstable();
    let omitted = found.len().saturating_sub(AGENTS);
    found.truncate(AGENTS);
    let room = AGENT_BYTES.min(AGENTS_BYTES / found.len().max(1));
    let mut live = live(world);
    let mut queued = queued(world);
    let mut windows = HashMap::new();
    let mut shown = Vec::with_capacity(found.len());
    for (_, _, id, agent) in found {
        let Some(window) = window(world, agent) else {
            continue;
        };
        let turn = world.get::<ActiveTurn>(agent).map(ActiveTurn::turn);
        let live = live.remove(&agent).filter(|_| turn.is_some());
        let queued = queued.remove(&agent).unwrap_or_default();
        let room = room.saturating_sub(size(&live) + size(&queued));
        let (items, earlier) = window.1.within(room);
        windows.insert(agent, window);
        let title = world.get::<AgentTitle>(agent).map(|title| title.0.as_str());
        let name = title
            .filter(|title| !title.is_empty())
            .or(world.get::<Name>(agent).map(Name::as_str))
            .unwrap_or(&id);
        shown.push(wire::Agent {
            name: cut(name, HELP).0,
            parent: agent_id(world, world.get::<SpawnedBy>(agent).map(SpawnedBy::parent)),
            main: Some(agent) == main,
            working: turn.is_some(),
            turn: turn.and_then(|turn| Some(turn_id(world.get::<Turn>(turn)?))),
            model: world.get::<ModelChoice>(agent).map(|model| model.0.clone()),
            queued,
            items,
            earlier,
            live,
            id,
        });
    }
    world.resource_mut::<Published>().items = windows;
    (shown, omitted)
}

/// What each agent's running turn does.
fn live(world: &mut World) -> HashMap<Entity, wire::Live> {
    let mut found: HashMap<Entity, wire::Live> = HashMap::new();
    let empty = || wire::Live {
        blocks: Vec::new(),
        calls: Vec::new(),
        truncated: false,
    };
    let mut replies = world.query_filtered::<
        (&Partial, &ForAgent),
        (With<TurnCall>, Without<Settled>, Without<SupersededBy>),
    >();
    for (partial, &ForAgent(agent)) in replies.iter(world) {
        let live = found.entry(agent).or_insert_with(empty);
        if !partial.reasoning.is_empty() {
            let (text, was_cut) = tail(&partial.reasoning, LIVE_REASONING);
            live.blocks.push(Block::Reasoning { text });
            live.truncated |= was_cut;
        }
        if !partial.text.is_empty() {
            let (text, was_cut) = tail(&partial.text, LIVE_TEXT);
            live.blocks.push(Block::Text { text });
            live.truncated |= was_cut;
        }
        live.truncated |= partial.calls.len() > LIVE_CALLS;
        for (at, call) in partial.calls.iter().take(LIVE_CALLS).enumerate() {
            let function = call.shown().function;
            let (arguments, was_cut) = cut(&function.arguments_json(), LIVE_ARGUMENTS);
            live.truncated |= was_cut;
            live.blocks.push(Block::ToolCall {
                id: format!("live/{at}"),
                name: function.name.to_string(),
                arguments,
                status: match call.streaming {
                    Some(_) => CallStatus::Streaming,
                    None => CallStatus::Waiting,
                },
                output: None,
            });
        }
    }
    let mut calls = world.query_filtered::<(
        &ToolRequest,
        &InReply,
        &ForAgent,
        Has<Started>,
        Option<&ToolProgress>,
    ), (Without<Settled>, Without<SupersededBy>)>();
    for (request, place, &ForAgent(agent), started, progress) in calls.iter(world) {
        let live = found.entry(agent).or_insert_with(empty);
        live.calls.push(wire::LiveCall {
            id: place.at().wire(),
            name: request.call.function.name.to_string(),
            status: match started {
                true => CallStatus::Running,
                false => CallStatus::Waiting,
            },
            progress: progress.map(|progress| cut(&progress.0, HELP).0),
        });
    }
    for live in found.values_mut() {
        live.calls.sort_unstable_by(|a, b| a.id.cmp(&b.id));
        live.calls.truncate(LIVE_CALLS);
    }
    found
}

/// The messages each agent accepted and was not given yet.
fn queued(world: &mut World) -> HashMap<Entity, Vec<wire::Queued>> {
    let mut waiting: Vec<_> = world
        .query_filtered::<
            (&Effect, &Incoming, &ForAgent),
            (With<Started>, Without<Outcome>, Without<Settled>),
        >()
        .iter(world)
        .map(|(effect, message, agent)| {
            let (text, truncated) = cut(message.text(), QUEUED_TEXT);
            let author = &message.author;
            let queued = wire::Queued {
                author: (*author != Author::user()).then(|| author.label()),
                text,
                truncated,
            };
            (effect.id(), agent.0, queued)
        })
        .collect();
    waiting.sort_unstable_by_key(|(id, ..)| *id);
    let mut found: HashMap<_, Vec<_>> = HashMap::new();
    for (_, agent, message) in waiting {
        let queued = found.entry(agent).or_default();
        if queued.len() < QUEUED {
            queued.push(message);
        }
    }
    found
}

/// The latest items of a conversation, newest first, each with its size.
#[derive(Default)]
pub(crate) struct Window {
    items: Vec<(Item, usize)>,
    earlier: usize,
}

impl Window {
    /// The latest items within `room` bytes, oldest first, and how many
    /// older ones there are. The newest is always among them, if only as
    /// cut.
    fn within(&self, room: usize) -> (Vec<Item>, usize) {
        let mut used = 0;
        let fits = self.items.iter().take_while(|(_, size)| {
            used += size;
            used <= room
        });
        let mut items: Vec<_> = fits.map(|(item, _)| item.clone()).collect();
        if let (true, Some((newest, _))) = (items.is_empty(), self.items.first()) {
            items.push(Item {
                blocks: Vec::new(),
                truncated: true,
                ..newest.clone()
            });
        }
        let earlier = self.earlier + self.items.len() - items.len();
        items.reverse();
        (items, earlier)
    }
}

/// The agent's items, read again only once its conversation changed.
fn window(world: &World, agent: Entity) -> Option<(Tick, Arc<Window>)> {
    let conversation = world.entity(agent).get_ref::<Conversation>()?;
    let changed = conversation.last_changed();
    let known = world.resource::<Published>().items.get(&agent);
    Some(match known {
        Some((at, window)) if *at == changed => (changed, Arc::clone(window)),
        _ => (changed, Arc::new(items(&conversation))),
    })
}

/// The latest items of `conversation` within [`AGENT_BYTES`].
pub(crate) fn items(conversation: &conversation::Conversation) -> Window {
    let stops: Vec<_> = conversation
        .turns()
        .filter_map(|(_, record)| match record.end {
            Some(TurnEnd::Stopped { at, .. }) => at,
            _ => None,
        })
        .collect();
    let entries: Vec<EntryRef<'_>> = conversation.entries().collect();
    let mut window = Window::default();
    let mut used = 0;
    let mut next: Option<&Said> = None;
    for entry in entries.iter().rev() {
        if used > AGENT_BYTES {
            window.earlier += usize::from(is_shown(entry));
        } else if let Some(mut item) = item(entry, next) {
            item.stopped = stops.contains(&entry.id);
            let size = size(&item);
            used += size;
            window.items.push((item, size));
        }
        next = Some(entry.message);
    }
    window
}

/// Whether the entry has an item.
fn is_shown(entry: &EntryRef<'_>) -> bool {
    !entry.is_stop_marker()
        && match entry.message {
            Said::System { .. } => false,
            Said::User { content } => content.iter().any(|part| match part {
                UserContent::ToolResult(_) => false,
                UserContent::Text(text) => unattached(&text.text).is_none(),
                _ => true,
            }),
            Said::Assistant(_) => true,
        }
}

/// The entry's item, with the results of its calls from the entry `next`;
/// `None` for one only the model reads, or that only holds such results.
fn item(entry: &EntryRef<'_>, next: Option<&Said>) -> Option<Item> {
    if !is_shown(entry) {
        return None;
    }
    let mut blocks = Blocks::default();
    let (role, author) = match entry.message {
        Said::System { .. } => return None,
        Said::Assistant(reply) => {
            blocks.reply(entry, reply, next);
            (Role::Assistant, None)
        }
        Said::User { content } => {
            let header = entry.author.and_then(Author::header);
            for part in content {
                blocks.user(part, header.as_deref());
            }
            // Text beside tool results is no one's typing.
            let results = content
                .iter()
                .any(|part| matches!(part, UserContent::ToolResult(_)));
            match entry.author {
                Some(author) if author.kind != AuthorKind::User || author.title.is_some() => {
                    (Role::Other, Some(author.label()))
                }
                None if results => (Role::Other, Some(Author::rig().label())),
                _ => (Role::User, None),
            }
        }
    };
    Some(Item {
        id: entry.id.to_string(),
        role,
        author,
        made: entry.made,
        blocks: blocks.blocks,
        stopped: false,
        truncated: blocks.truncated,
    })
}

/// An item's blocks within [`ITEM`] bytes of text.
#[derive(Default)]
struct Blocks {
    blocks: Vec<Block>,
    used: usize,
    truncated: bool,
}

impl Blocks {
    /// `text` within `limit` and what room is left.
    fn text(&mut self, text: &str, limit: usize) -> String {
        let (text, was_cut) = cut(text, limit.min(ITEM.saturating_sub(self.used)));
        self.used += text.len();
        self.truncated |= was_cut;
        text
    }

    fn user(&mut self, part: &UserContent, header: Option<&str>) {
        let block = match part {
            UserContent::ToolResult(_) => return,
            UserContent::Text(text) if unattached(&text.text).is_some() => return,
            UserContent::Text(text) => match attached_file(&text.text) {
                Some((label, body)) => Block::File {
                    label: self.text(label, HELP),
                    text: self.text(body, ITEM),
                },
                None => {
                    let text = text.text.as_str();
                    let body = header.and_then(|header| text.strip_prefix(header));
                    let body = body.map_or(text, |body| body.trim_start_matches('\n'));
                    Block::Text {
                        text: self.text(body, ITEM),
                    }
                }
            },
            UserContent::Image(_) => media("image"),
            UserContent::Audio(_) => media("audio"),
            UserContent::Video(_) => media("video"),
            UserContent::Document(_) => media("document"),
        };
        self.blocks.push(block);
    }

    fn reply(&mut self, entry: &EntryRef<'_>, reply: &AssistantMessage, next: Option<&Said>) {
        let results = next.into_iter().flat_map(Said::results);
        let results = answered_by(
            reply.tool_calls().map(|call| &call.id),
            results.map(|result| (&result.call, result)),
        );
        let mut calls = CallRef::calls(entry.id, reply).zip(results);
        for part in &reply.content {
            let block = match part {
                AssistantContent::Text(text) => Block::Text {
                    text: self.text(&text.text, ITEM),
                },
                AssistantContent::Reasoning(reasoning) if reasoning.text.is_empty() => continue,
                AssistantContent::Reasoning(reasoning) => Block::Reasoning {
                    text: self.text(&reasoning.text, ITEM),
                },
                AssistantContent::ToolCall(_) => {
                    let Some(((at, call), result)) = calls.next() else {
                        continue;
                    };
                    Block::ToolCall {
                        id: at.wire(),
                        name: call.function.name.to_string(),
                        arguments: self.text(&call.function.arguments_json(), ARGUMENTS),
                        status: match result {
                            None => CallStatus::Waiting,
                            Some(result) if result.is_error => CallStatus::Failed,
                            Some(_) => CallStatus::Done,
                        },
                        output: result.map(|result| self.text(&output(result), OUTPUT)),
                    }
                }
                AssistantContent::Image(_) => media("image"),
                // A provider item with no meaning here shows nothing.
                _ => continue,
            };
            self.blocks.push(block);
        }
    }
}

fn media(kind: &str) -> Block {
    Block::Media {
        kind: kind.to_owned(),
    }
}

/// What a tool answered, as text.
fn output(result: &ToolResult) -> String {
    let parts = result.content.iter().map(|part| match part {
        ToolResultContent::Text(text) => text.text.clone(),
        ToolResultContent::Json { value } => value.to_string(),
        ToolResultContent::Image(_) => "[image]".to_owned(),
    });
    parts.collect::<Vec<_>>().join("\n")
}
