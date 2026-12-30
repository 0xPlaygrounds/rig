//! The transcript's wrapped rows, kept per message. A frame re-renders and
//! re-wraps only the messages that changed (a message's look also depends
//! on the next message's results and its notices), clears and re-renders on
//! a width change, and copies out only the rows on screen. Each message
//! keeps where its items are (the message, its calls), so the view can
//! scroll to one, select it and say which is at the top.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::ops::Range;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use bevy_ecs::prelude::*;
use ratatui::style::{Color, Style, Stylize};
use ratatui::text::Line;
use rig_core::completion::{AssistantContent, Message};
use rig_core::conversation;
use rig_core::error::ErrorReport;
use rig_core::message::{AssistantMessage, ToolFunction, ToolName, ToolResult, UserContent};

use super::render::{Lights, light};
use super::renderers::{
    CallState, ChildCall, ContentRender, EntryRender, LookLine, RenderContent, RenderInput,
    RenderKey, RenderRequest, Renderers, ToolRender, plugin_name, reasoning_lines, result_style,
    result_text, text_rows, user_lines,
};
use super::theme::Theme;
use super::view::{
    CallItem, DrawnTranscript, Highlight, ItemRow, MarkIn, RowWrap, ShownNotice, TextMark,
    TranscriptItem,
};
use super::wrap::wrap;
use rig_core::conversation::pairing::answered_by;
use rig_core::conversation::{CallRef, ResultFacts, TurnEnd, attached_file, unattached};
use rig_core::effect::{self, EffectId, EffectKind, EffectRecord};
use rig_ecs::agent::{AgentId, NoticeLevel};
use rig_ecs::fork::ForkedFrom;
use rig_ecs::prelude::{Aside, AsideId, Author, AuthorKind, MessageId};
use rig_ecs::stage::{EffectRecorded, Outcome, Resolution};
use rig_ecs::tools::ToolRequest;
use rig_ecs::turn::{ModelRequest, SentTo};

/// What the view knows of the effects that settled, in this run and, once
/// [`PastEffects`] brought them, before it: how long each tool call ran,
/// by its agent and [`CallRef`]; and which calls each effect started,
/// through any effect between, for [`ToolRender::children`]. All of it
/// comes from the kernel's effect records. What a call published comes
/// from its result's entry ([`ShownEntry::facts`]), which the session
/// keeps.
#[derive(Resource, Default)]
pub(crate) struct CallFacts {
    /// This run's effects, noted as they settle.
    run: Settled,
    /// The effects before this run, as [`PastEffects`] brought them.
    past: Arc<Settled>,
    /// Each agent's name by its id, as last named: a record names its
    /// agent by id, and a helper may be gone by the time it is drawn.
    names: HashMap<String, String>,
    /// How many times what it knows changed, so a look tells a change by
    /// this alone.
    changes: u64,
    /// The calls under each tool call of an agent that started any, by the
    /// agent's id, as the settled effects say: worked out when first asked
    /// for after a change, not every frame.
    children: Mutex<HashMap<String, Arc<BTreeMap<CallRef, Vec<ChildCall>>>>>,
}

impl CallFacts {
    /// How long the call `at` of the agent with the id `agent` ran, as far
    /// as known.
    fn took(&self, agent: Option<&str>, at: CallRef) -> Option<Duration> {
        let agent = agent?;
        let mut known = [&self.run, &*self.past].into_iter();
        known.find_map(|settled| *settled.ran.get(agent)?.get(&at)?)
    }

    /// Notes that the agent with the id `agent` is called `name`; whether
    /// that is new.
    pub(crate) fn name(&mut self, agent: &str, name: &str) -> bool {
        if self.names.get(agent).is_some_and(|known| known == name) {
            return false;
        }
        self.names.insert(agent.to_owned(), name.to_owned());
        self.changed();
        true
    }

    /// Notes a change: what was worked out from before it is gone.
    fn changed(&mut self) {
        self.changes = self.changes.wrapping_add(1);
        self.children
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
    }

    /// The calls under each tool call of the agent with the id `agent`
    /// that started any, as the settled effects and the `live` ones (not
    /// settled) say: each call after the one that started it, in the order
    /// they were made, through any effect between that is no call. What
    /// the settled effects say is worked out once per change; over it, the
    /// tool calls a live effect is under, which change as it runs. Also
    /// what the settled effects say of each agent it was forked from,
    /// `forked_from`.
    pub(crate) fn children(
        &self,
        live: &CallTree,
        agent: &str,
        forked_from: Option<&ForkedFrom>,
    ) -> ChildCalls {
        let trees = [&self.past.calls, &self.run.calls, live];
        // Every live effect, and every effect it is under.
        let mut above = HashSet::new();
        for &effect in live.parents.keys() {
            let mut at = Some(effect);
            while let Some(effect) = at.filter(|&effect| above.insert(effect)) {
                at = trees
                    .iter()
                    .find_map(|tree| tree.parents.get(&effect).copied());
            }
        }
        let inherited = forked_from.into_iter().flat_map(ForkedFrom::agents);
        ChildCalls {
            live: self.descendants(agent, &trees, above),
            settled: self.settled_children(agent),
            inherited: inherited
                .map(|from| (from.to_owned(), self.settled_children(from)))
                .collect(),
        }
    }

    fn settled_children(&self, agent: &str) -> Arc<BTreeMap<CallRef, Vec<ChildCall>>> {
        let mut known = self.children.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(found) = known.get(agent) {
            return Arc::clone(found);
        }
        let trees = [&self.past.calls, &self.run.calls];
        let parents = trees.iter().flat_map(|tree| tree.children.keys().copied());
        let found = Arc::new(self.descendants(agent, &trees, parents));
        known.insert(agent.to_owned(), Arc::clone(&found));
        found
    }

    /// Project either all settled parents or just the ancestors of live effects.
    /// The first tree naming a tool and the first parent for a call win.
    fn descendants(
        &self,
        agent: &str,
        trees: &[&CallTree],
        parents: impl IntoIterator<Item = EffectId>,
    ) -> BTreeMap<CallRef, Vec<ChildCall>> {
        let mut calls = BTreeMap::new();
        for parent in parents {
            if let Some((of, call)) = trees.iter().find_map(|tree| tree.tool_calls.get(&parent))
                && of.as_ref() == agent
                && trees.iter().any(|tree| tree.children.contains_key(&parent))
            {
                calls
                    .entry(*call)
                    .or_insert_with(|| self.below(trees, parent));
            }
        }
        calls
    }

    /// Preorder by effect id, counting only calls toward depth. Deduplicate
    /// on visit so cycles end and the earliest tree wins ties.
    fn below(&self, trees: &[&CallTree], parent: EffectId) -> Vec<ChildCall> {
        let mut out = Vec::new();
        let mut seen = HashSet::from([parent]);
        let children = |parent| {
            let lists = trees.iter().filter_map(|tree| tree.children.get(&parent));
            let mut children: Vec<&Child> = lists.flatten().collect();
            children.sort_by_key(|child| child.id);
            children.into_iter().rev()
        };
        let mut pending: Vec<_> = children(parent).map(|child| (child, 0)).collect();
        while let Some((child, mut depth)) = pending.pop() {
            if !seen.insert(child.id) {
                continue;
            }
            if let Some(call) = &child.call {
                let name = child
                    .agent
                    .as_deref()
                    .and_then(|agent| self.names.get(agent));
                out.push(ChildCall {
                    depth,
                    agent: name.cloned().or_else(|| call.agent.clone()),
                    ..call.clone()
                });
                depth += 1;
            }
            pending.extend(children(child.id).map(|child| (child, depth)));
        }
        out
    }
}

/// The calls under each tool call of an agent that started any, as
/// [`CallFacts::children`] works them out: the settled effects' and, over
/// them, those of the tool calls a live effect is under.
#[derive(Default)]
pub(crate) struct ChildCalls {
    settled: Arc<BTreeMap<CallRef, Vec<ChildCall>>>,
    live: BTreeMap<CallRef, Vec<ChildCall>>,
    /// What the settled effects say of each agent the drawn one was
    /// forked from, by its id.
    inherited: HashMap<String, Arc<BTreeMap<CallRef, Vec<ChildCall>>>>,
}

impl ChildCalls {
    /// The calls under the tool call `at`, if it started any: the drawn
    /// agent's own, or with `from`, those of the agent with that id it was
    /// forked from.
    fn get(&self, at: CallRef, from: Option<&str>) -> Option<&Vec<ChildCall>> {
        let Some(from) = from else {
            return self.live.get(&at).or_else(|| self.settled.get(&at));
        };
        self.inherited.get(from)?.get(&at)
    }
}

/// Effects that settled, as the view keeps them: each tool call of a
/// reply, by its agent's id and the call, with how long it ran when
/// known; and which calls each effect started.
#[derive(Clone, Default)]
struct Settled {
    known: HashSet<EffectId>,
    ran: HashMap<Arc<str>, HashMap<CallRef, Option<Duration>>>,
    calls: CallTree,
}

impl Settled {
    /// Notes the effect `record` settled: under the effect that started
    /// it, as a call or as an effect calls go through; and, for a tool
    /// call of a reply, how long it ran. A record read twice counts once:
    /// whether it is new.
    fn note(&mut self, record: &EffectRecord) -> bool {
        if !self.known.insert(record.id) {
            return false;
        }
        let outcome = record.reviewed.as_ref().unwrap_or(&record.outcome);
        let child = match &record.kind {
            EffectKind::Completion { .. } => {
                let model = record.key.as_str().strip_prefix("model:");
                Some((None, model.unwrap_or("model").to_owned(), false))
            }
            EffectKind::ToolCall { name: tool, args } => {
                if let (Some(at), Some(agent)) = (record.call, &record.scope) {
                    self.calls.tool_call(record.id, agent, at);
                    let took = record
                        .finished_ms
                        .zip(record.started_ms)
                        .map(|(end, start)| Duration::from_millis(end.saturating_sub(start)));
                    self.ran
                        .entry(Arc::clone(agent))
                        .or_default()
                        .insert(at, took);
                }
                let args = serde_json::from_str(args).unwrap_or_default();
                let call = ToolName::new(tool.as_str())
                    .ok()
                    .map(|name| ToolFunction::new(name, args));
                Some((call, tool.clone(), true))
            }
            _ => None,
        }
        .map(|(call, name, is_tool)| {
            let (failed, answer) = answer(Some(outcome), is_tool);
            ChildCall {
                depth: 0,
                call,
                name,
                agent: None,
                state: CallState::Done,
                failed,
                answer,
            }
        });
        let agent = record.scope.clone();
        self.calls.add(record.parent, record.id, child, agent);
        true
    }
}

/// Effects by the effect that started them (its `parent`), each with its
/// own effect id and, for a tool or model call, the call; the effect each
/// one was started by; and each reply's tool call's agent (by id) and
/// call, by its effect.
#[derive(Clone, Default)]
pub(crate) struct CallTree {
    children: HashMap<EffectId, Vec<Child>>,
    parents: HashMap<EffectId, EffectId>,
    tool_calls: HashMap<EffectId, (Arc<str>, CallRef)>,
}

/// An effect under the one that started it.
#[derive(Clone)]
struct Child {
    id: EffectId,
    /// The call it is; `None` when calls only go through it.
    call: Option<ChildCall>,
    /// The id of the agent it is for, whose name is looked up when it is
    /// drawn; `None` when the call names its agent itself.
    agent: Option<Arc<str>>,
}

impl CallTree {
    /// Notes the effect `id` as one `parent` started: `call` when it is a
    /// call, `None` when calls only go through it; for the agent with the
    /// id `agent`, when the call does not name it.
    pub(crate) fn add(
        &mut self,
        parent: Option<EffectId>,
        id: EffectId,
        call: Option<ChildCall>,
        agent: Option<Arc<str>>,
    ) {
        if let Some(parent) = parent {
            self.parents.insert(id, parent);
            let child = Child { id, call, agent };
            self.children.entry(parent).or_default().push(child);
        }
    }

    /// Notes that effect `id` is the tool call `at` of the agent with the
    /// id `agent`.
    pub(crate) fn tool_call(&mut self, id: EffectId, agent: &str, at: CallRef) {
        self.tool_calls.insert(id, (Arc::from(agent), at));
    }
}

/// Whether an answer is a failure, and its text: a tool's result
/// (`tool`), else a model's reply, or why it failed; neither before it
/// has one.
fn answer(
    outcome: Option<&Result<effect::Answered, ErrorReport>>,
    tool: bool,
) -> (bool, Option<String>) {
    match (outcome, tool) {
        (None, _) => (false, None),
        (Some(outcome), true) => {
            let result = Resolution(outcome.clone()).tool_result();
            let failed = result.is_error() || result.is_refused();
            (failed, Some(result.output().render()))
        }
        (Some(Err(report)), false) => (true, Some(report.to_string())),
        (Some(Ok(effect::Answered::Completion(reply))), false) => (false, Some(reply.text())),
        (Some(Ok(_)), false) => (false, None),
    }
}

/// A tool or model call not settled yet as one of
/// [`ToolRender::children`], standing as `state`, `depth` 0; `None` for
/// any other effect.
pub(crate) fn live_call(
    (request, model, sent): (Option<&ToolRequest>, Option<&ModelRequest>, Option<&SentTo>),
    (agent, outcome): (Option<&Name>, Option<&Outcome>),
    state: CallState,
) -> Option<ChildCall> {
    let connection = sent.map(|SentTo(connection)| connection);
    let connection = connection.or(model.and_then(|model| model.connection.as_ref()));
    let name = match (request, model) {
        (Some(request), _) => request.call.function.name.to_string(),
        (None, Some(_)) => connection.map_or("model".to_owned(), |c| c.spec.reference()),
        (None, None) => return None,
    };
    let (failed, answer) = answer(outcome.map(|outcome| &outcome.0), request.is_some());
    Some(ChildCall {
        depth: 0,
        call: request.map(|request| request.call.function.clone()),
        name,
        agent: agent.map(|name| name.as_str().to_owned()),
        state,
        failed,
        answer,
    })
}

/// Effects that settled before this run, such as a resumed session's, for
/// [`ToolRender::children`] and each call's running time: read as the
/// kernel's [`EffectRecorded`] records are. `rig_basics::telemetry` sends
/// the session's effect log once it was restored. [`PastEffects::new`]
/// does all the work per record, so make it where the records are read,
/// off the main thread for a long log: the view only takes it over. A
/// later one replaces it.
#[derive(Message, Clone)]
pub struct PastEffects(Arc<Settled>);

impl PastEffects {
    /// The effects `records` settled, in the order they settled.
    #[must_use]
    pub fn new(records: impl IntoIterator<Item = EffectRecord>) -> Self {
        let mut settled = Settled::default();
        for record in records {
            settled.note(&record);
        }
        Self(Arc::new(settled))
    }

    /// How many effects it holds.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.known.len()
    }

    /// Whether it holds no effect.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.known.is_empty()
    }
}

/// Notes every effect that settled since the last frame, and takes over
/// those [`PastEffects`] brought.
pub(crate) fn note_effects(
    mut recorded: MessageReader<EffectRecorded>,
    mut past: MessageReader<PastEffects>,
    mut facts: ResMut<CallFacts>,
) {
    if recorded.is_empty() && past.is_empty() {
        return;
    }
    for PastEffects(settled) in past.read() {
        facts.past = Arc::clone(settled);
        facts.changed();
    }
    for EffectRecorded(record) in recorded.read() {
        if facts.run.note(record) {
            facts.changed();
        }
    }
}

/// Notes each agent's name by its id, for the records that name it so.
pub(crate) fn note_agent_name(
    named: On<Insert<Name>>,
    agents: Query<(&AgentId, &Name)>,
    mut facts: ResMut<CallFacts>,
) {
    if let Ok((id, name)) = agents.get(named.entity)
        && facts
            .bypass_change_detection()
            .name(id.0.as_str(), name.as_str())
    {
        facts.set_changed();
    }
}

/// What the messages' look depends on besides the messages.
pub(crate) struct Look<'a> {
    /// The looks plugins added.
    pub(crate) renderers: &'a Renderers,
    /// The id of the agent drawn, when it is one of this app's.
    pub(crate) agent: Option<&'a str>,
    /// The agents it was forked from, if it is a fork.
    pub(crate) forked_from: Option<&'a ForkedFrom>,
    /// The state of each call of the running turn.
    pub(crate) calls: &'a BTreeMap<CallRef, CallState>,
    /// The output so far of each of its running calls that reports it.
    pub(crate) outputs: &'a BTreeMap<CallRef, String>,
    /// The notices and notes drawn inside a message, by its index, each
    /// with the content item it goes before.
    pub(crate) inside: BTreeMap<usize, Vec<(usize, Annotation<'a>)>>,
    /// How long settled calls ran, and the calls they started.
    pub(crate) facts: &'a CallFacts,
    /// The transcript's colors.
    pub(crate) theme: &'a Theme,
    /// The usable width, at least one column.
    pub(crate) width: usize,
    /// The calls under each tool call that started any.
    pub(crate) children: &'a ChildCalls,
    /// The labels drawn inside replies' text.
    pub(crate) marks: &'a [TextMark],
    /// Where stops cut turns off.
    pub(crate) stops: &'a Stops,
}

/// Where stops cut the turns of a conversation off, read from its turn
/// records: the last entry of each stopped turn, which the stop is drawn
/// under, and the calls each stop answered. A turn that ended as stopped
/// in its own course, with no last entry recorded, has none.
#[derive(Default, Hash)]
pub(crate) struct Stops {
    at: BTreeSet<MessageId>,
    calls: BTreeSet<CallRef>,
}

impl Stops {
    /// The stops of `conversation`'s turns, among the `entries` drawn, so
    /// a turn a compaction took out keeps its stop.
    pub(crate) fn of(
        conversation: &conversation::Conversation,
        entries: &ShownEntries<'_>,
    ) -> Self {
        let mut stops = Self::default();
        for (_, record) in conversation.turns() {
            let Some(TurnEnd::Stopped {
                at: Some(at),
                calls,
                ..
            }) = record.end
            else {
                continue;
            };
            if entries.of_id(at).is_none() {
                continue;
            }
            stops.at.insert(at);
            stops.calls.extend(calls);
        }
        stops
    }
}

/// A notice or aside, between messages or before a block inside one.
#[derive(Clone, Copy)]
pub(crate) enum Annotation<'a> {
    Notice(usize, &'a ShownNotice),
    Aside(AsideId, &'a Aside),
}

impl Hash for Annotation<'_> {
    fn hash<H: Hasher>(&self, hasher: &mut H) {
        std::mem::discriminant(self).hash(hasher);
        match self {
            Self::Notice(at, notice) => (at, &notice.level, &notice.text).hash(hasher),
            Self::Aside(id, aside) => {
                (id, serde_json::to_vec(aside).unwrap_or_default()).hash(hasher)
            }
        }
    }
}

impl Annotation<'_> {
    /// Append this item and return its mark, unless an aside has no look.
    pub(crate) fn draw(
        self,
        look: &Look<'_>,
        message: Option<usize>,
        lines: &mut Vec<LookLine>,
    ) -> Option<(TranscriptItem, Range<usize>)> {
        let start = lines.len();
        let item = match self {
            Self::Notice(at, notice) => return Some(notice_lines((at, notice), lines)),
            Self::Aside(id, aside) => {
                let drawn = look.renderers.aside(message, id, aside, *look.theme);
                if drawn.is_empty() {
                    return None;
                }
                lines.push(LookLine::default());
                lines.extend(on_band(drawn, look.theme.tool));
                TranscriptItem::Aside(id)
            }
        };
        Some((item, start..lines.len()))
    }
}

impl<'a> Look<'a> {
    /// Draw a streaming or recorded call, including its named decorations.
    pub(crate) fn call_lines(
        &self,
        key: RenderKey,
        item: Option<CallItem>,
        call: impl FnOnce() -> ToolRender,
        (lines, marks): (&mut Vec<LookLine>, &mut Vec<(TranscriptItem, Range<usize>)>),
    ) {
        let (drawn, decorated) = self.renderers.block(key, || RenderInput::Tool(call()));
        let start = lines.len();
        lines.extend(on_band(drawn, self.theme.tool));
        if let Some(item) = item {
            marks.push((TranscriptItem::Call(item), start..lines.len()));
            for (name, rows) in decorated {
                let decoration = TranscriptItem::Decoration(item, name);
                marks.push((decoration, start + rows.start..start + rows.end));
            }
        }
    }

    /// Draw a recorded or streaming reply with its inline marks.
    pub(crate) fn reply<'m>(
        &self,
        text: &str,
        marks: impl Iterator<Item = &'m TextMark>,
        lines: &mut Vec<LookLine>,
    ) {
        let span = |mark: &TextMark| ratatui::text::Span::styled(mark.label.clone(), mark.style);
        let marks: Vec<_> = marks.map(|mark| (mark.at, span(mark))).collect();
        lines.push(LookLine::default());
        lines.extend(crate::markdown::render_marked(
            text,
            &marks,
            self.theme,
            Some(self.width),
        ));
    }

    /// Resolve a call once, against the agent that made the reply. Only
    /// the adjacent result can turn a missing state into Done.
    fn call(&self, at: CallRef) -> CallLook<'a> {
        let from = self.forked_from.and_then(|fork| fork.made_by(at.reply));
        CallLook {
            item: Some(CallItem::Reply(at)),
            state: if self.stops.calls.contains(&at) {
                Some(&CallState::Stopped)
            } else {
                self.calls.get(&at)
            },
            output: self.outputs.get(&at),
            took: self.facts.took(from.or(self.agent), at),
            children: Children(self.children.get(at, from).map_or(&[], Vec::as_slice)),
        }
    }

    fn recorded_marks(&self) -> impl Iterator<Item = (MessageId, &TextMark)> {
        self.marks.iter().filter_map(|mark| match mark.r#in {
            MarkIn::Message { id, .. } => Some((id, mark)),
            MarkIn::Streaming(_) => None,
        })
    }

    /// Whole-frame gate. Settled trees and timings share one revision;
    /// changing the fork boundary can select another tree at that revision.
    fn digest(&self) -> u64 {
        let mut h = DefaultHasher::new();
        (&self.inside, self.stops).hash(&mut h);
        for mark in self.recorded_marks() {
            mark.hash(&mut h);
        }
        (self.calls, self.outputs, self.agent, self.facts.changes).hash(&mut h);
        for ancestor in self.forked_from.into_iter().flat_map(|fork| &fork.0) {
            (&ancestor.agent, ancestor.since).hash(&mut h);
        }
        for (at, children) in &self.children.live {
            (at, Children(children)).hash(&mut h);
        }
        h.finish()
    }
}

/// A message's changing inputs, shared by its fingerprint and draw.
#[derive(Hash)]
struct EntryLook<'a> {
    inside: &'a [(usize, Annotation<'a>)],
    stopped: bool,
    calls: &'a [CallLook<'a>],
    labels: &'a [&'a TextMark],
}

/// Inputs besides the immutable call and its adjacent answer. An archived
/// call without a message id has only those two.
#[derive(Clone, Copy, Default, Hash)]
struct CallLook<'a> {
    item: Option<CallItem>,
    state: Option<&'a CallState>,
    output: Option<&'a String>,
    took: Option<Duration>,
    children: Children<'a>,
}

#[derive(Clone, Copy, Default)]
struct Children<'a>(&'a [ChildCall]);

impl Hash for Children<'_> {
    fn hash<H: Hasher>(&self, h: &mut H) {
        self.0.len().hash(h);
        for child in self.0 {
            (child.depth, &child.name, &child.agent, &child.state).hash(h);
            (child.failed, &child.answer).hash(h);
            let call = child.call.as_ref();
            call.map(|call| (&call.name, call.raw_arguments())).hash(h);
        }
    }
}

/// Entries a plugin took out of an agent's conversation that its
/// transcript still draws, by the entry that replaced them (a compaction's
/// summary), each set just above that entry. Drawing starts from the
/// entries in the conversation and follows what each replaced, so a set
/// whose entry is gone, as after a rewind or an undo, draws nothing.
/// Display only: requests never read it.
#[derive(Component, Clone, Debug, Default)]
pub struct Replaced(pub BTreeMap<MessageId, Vec<conversation::Entry>>);

/// An entry the transcript draws: one of the conversation's, or an
/// archived one, which an entry of it replaced ([`Replaced`]).
#[derive(Clone, Copy)]
pub(crate) struct ShownEntry<'a> {
    pub(crate) message: &'a Arc<Message>,
    pub(crate) id: Option<MessageId>,
    pub(crate) author: Option<&'a Author>,
    /// What the calls its results answer published: all a call's row
    /// draws of its facts, live and after a resume alike.
    pub(crate) facts: &'a ResultFacts,
    /// Whether it is the note rig puts after a request the user stopped.
    pub(crate) stop: bool,
    /// Whether it is archived: drawn, but no item to select, rewind to or
    /// fork from.
    pub(crate) archived: bool,
    /// How many archived entries it stands for, drawn above it; an
    /// archived entry that stands for others counts as those.
    pub(crate) stands_for: usize,
}

/// The entries the transcript draws, in order: each entry of the
/// conversation after the archived entries it stands for, each of those
/// after the ones it stands for in turn.
#[derive(Default)]
pub(crate) struct ShownEntries<'a> {
    pub(crate) ordered: Vec<ShownEntry<'a>>,
    /// Where each entry of the conversation is among them.
    live: Vec<usize>,
    /// Where each entry with an id is among them.
    ids: HashMap<MessageId, usize>,
}

impl<'a> ShownEntries<'a> {
    /// The entries of `conversation`, with what `replaced` says they stand
    /// for.
    pub(crate) fn new(
        conversation: &'a conversation::Conversation,
        replaced: Option<&'a Replaced>,
    ) -> Self {
        let mut shown = Self::default();
        let mut expanded = HashSet::new();
        for (message, entry) in conversation.messages().iter().zip(conversation.entries()) {
            let stands_for = shown.archive(replaced, entry.id, &mut expanded);
            shown.live.push(shown.ordered.len());
            shown.ids.insert(entry.id, shown.ordered.len());
            shown.ordered.push(ShownEntry {
                message,
                id: Some(entry.id),
                author: entry.author,
                facts: entry.facts,
                stop: entry.is_stop_marker(),
                archived: false,
                stands_for,
            });
        }
        shown
    }

    /// Adds the archived entries `id` stands for, each after those it
    /// stands for in turn; how many. Each id is followed once, so a cycle
    /// ends.
    fn archive(
        &mut self,
        replaced: Option<&'a Replaced>,
        id: MessageId,
        expanded: &mut HashSet<MessageId>,
    ) -> usize {
        let taken = replaced.and_then(|replaced| replaced.0.get(&id));
        let Some(taken) = taken.filter(|_| expanded.insert(id)) else {
            return 0;
        };
        let mut count = 0;
        for entry in taken {
            let below = entry
                .id
                .map_or(0, |id| self.archive(replaced, id, expanded));
            count += below.max(1);
            let stop = entry.is_stop_marker();
            if let Some(id) = entry.id {
                self.ids.insert(id, self.ordered.len());
            }
            self.ordered.push(ShownEntry {
                message: &entry.message,
                id: entry.id,
                author: entry.author.as_ref(),
                facts: &entry.facts,
                stop,
                archived: true,
                stands_for: below,
            });
        }
        count
    }

    /// Where entry `index` of the conversation is among them.
    pub(crate) fn of_live(&self, index: usize) -> Option<usize> {
        self.live.get(index).copied()
    }

    /// Where the entry `id` is among them, live or archived.
    pub(crate) fn of_id(&self, id: MessageId) -> Option<usize> {
        self.ids.get(&id).copied()
    }
}

/// One message's look: its lines and where its items are in them, and
/// those lines wrapped to the width.
struct Cached {
    /// The message as it was laid out.
    message: Arc<Message>,
    /// The other half of a call/result pair, if present.
    adjacent: Option<(Arc<Message>, ResultFacts)>,
    look: u64,
    wrapped: Wrapped,
}

/// Lines wrapped to a width: the rows, whether each continues the row
/// before it (a line wrapped), and where the items are in the rows. Code
/// is plain in the rows, and colored when they are drawn
/// ([`drawn`](Self::drawn)).
#[derive(Default)]
pub(crate) struct Wrapped {
    /// The user's prompt, independent of selectable marks cleared by compaction.
    prompt: Option<Arc<Message>>,
    rows: Vec<Line<'static>>,
    continues: Vec<Option<RowWrap>>,
    marks: Vec<(TranscriptItem, Range<usize>)>,
    /// The lines with code, by the rows they wrapped to, top to bottom.
    code: Vec<(Range<usize>, LookLine)>,
    width: usize,
}

impl Wrapped {
    fn logical_rows(&self, row: usize) -> Range<usize> {
        let continues = |row| self.continues.get(row).is_some_and(Option::is_some);
        let mut start = row;
        while start > 0 && continues(start) {
            start -= 1;
        }
        let mut end = row + 1;
        while continues(end) {
            end += 1;
        }
        start..end
    }

    fn blank(&self, rows: &Range<usize>) -> bool {
        self.rows
            .get(rows.clone())
            .into_iter()
            .flatten()
            .flat_map(|row| &row.spans)
            .all(|span| span.content.trim().is_empty())
    }

    fn list_start(&self, row: usize) -> bool {
        let Some(row) = self.rows.get(row) else {
            return false;
        };
        let text = row.to_string();
        let text = text.trim_start();
        text.starts_with("• ")
            || text.split_once(". ").is_some_and(|(number, _)| {
                !number.is_empty() && number.bytes().all(|byte| byte.is_ascii_digit())
            })
    }

    /// Rows `visible` as drawn: those of a line with code wrapped again from
    /// the line colored, which wraps to the same rows, their text the same.
    fn drawn(
        &self,
        visible: Range<usize>,
        start: usize,
        lights: &Lights<'_>,
    ) -> Vec<Line<'static>> {
        if visible.is_empty() {
            return Vec::new();
        }
        // A match can start or end beyond the screen. Search whole logical lines.
        let range = if lights.any() {
            self.logical_rows(visible.start).start..self.logical_rows(visible.end - 1).end
        } else {
            visible.clone()
        };
        let mut rows = self.rows.get(range.clone()).unwrap_or_default().to_vec();
        let first = self
            .code
            .partition_point(|(rows, _)| rows.end <= range.start);
        let code = self.code.get(first..).unwrap_or_default().iter();
        for (lines, line) in code.take_while(|(lines, _)| lines.start < range.end) {
            let colored = wrap(&line.colored(), self.width);
            for (at, (row, _)) in lines.clone().zip(colored) {
                if let Some(slot) = at
                    .checked_sub(range.start)
                    .and_then(|index| rows.get_mut(index))
                {
                    *slot = row;
                }
            }
        }
        if !lights.any() {
            return rows;
        }
        let joints = self.continues.get(range.clone()).unwrap_or_default();
        let lit = light(&rows, joints, start + range.start, lights);
        lit.into_iter()
            .skip(visible.start - range.start)
            .take(visible.len())
            .collect()
    }
}

/// The wrapped rows of the shown agent's messages, for one agent, width,
/// theme and set of render systems: its owner [clears](Self::clear) it when
/// any of them changes.
#[derive(Default)]
pub(crate) struct Transcript {
    #[cfg(test)]
    visits: usize,
    /// The [`Look::digest`] the rows were made with.
    look: u64,
    messages: Vec<Cached>,
    /// The last layout, including transient parts interleaved with cached messages.
    parts: Vec<Part>,
    /// Render requests for items outside messages.
    pub(crate) rendered: HashMap<RenderKey, RenderRequest>,
}

/// A part of the transcript, in order: a message's cached rows, or rows
/// made for this frame (notices, a note, the reply streaming in), with
/// where the items among them are.
pub(crate) enum Part {
    Message(usize),
    Rows(Wrapped),
}

impl Part {
    /// `lines`, with the items `marks` says are in them, wrapped to
    /// `width`.
    pub(crate) fn rows(
        lines: Vec<LookLine>,
        marks: Vec<(TranscriptItem, Range<usize>)>,
        width: usize,
    ) -> Self {
        Self::Rows(wrap_marked(lines, marks, width))
    }
}

/// The rows of the transcript on screen, and where it is.
pub(crate) struct Visible {
    /// The last prompt above the viewport, unless a prompt overlaps its top.
    pub(crate) prompt: Option<Arc<Message>>,
    /// The rows shown.
    pub(crate) rows: Vec<Line<'static>>,
    /// What is below them.
    pub(crate) below: Below,
    /// The first one's row in the whole transcript.
    pub(crate) first: usize,
    /// The item at the top and the row of it there, while the view is
    /// scrolled up.
    pub(crate) top: Option<(TranscriptItem, usize)>,
}

impl Transcript {
    /// Brings the rows up to date with `entries`, those its agent's
    /// transcript draws, and `look`.
    /// `changed` says whether the entries may have changed since the last
    /// call; when neither they nor the look did, it costs nothing.
    pub(crate) fn update(&mut self, entries: &ShownEntries<'_>, changed: bool, look: &Look<'_>) {
        let entries = &entries.ordered;
        let finish = look.renderers.finish.as_ref();
        if let Some(messages) = finish {
            if messages.is_empty() {
                return;
            }
        } else {
            let digest = look.digest();
            let same = std::mem::replace(&mut self.look, digest) == digest;
            if !changed && same && self.messages.len() == entries.len() {
                return;
            }
            self.messages.truncate(entries.len());
        }
        let mut labels = HashMap::new();
        for (id, mark) in look.recorded_marks() {
            labels.entry(id).or_insert_with(Vec::new).push(mark);
        }
        let mut calls = Vec::new();
        let update = |index: usize| {
            let Some(entry) = entries.get(index) else {
                return;
            };
            #[cfg(test)]
            {
                self.visits += 1;
            }
            let id = entry.id;
            calls.clear();
            let adjacent = match &**entry.message {
                Message::Assistant(reply) => {
                    if let Some(id) = id {
                        calls.extend(CallRef::calls(id, reply).map(|(at, _)| look.call(at)));
                    }
                    entries.get(index + 1).filter(|next| {
                        (id.is_none() || !calls.is_empty())
                            && (!next.facts.is_empty()
                                || matches!(&**next.message, Message::User { .. }))
                    })
                }
                Message::User { .. } => index
                    .checked_sub(1)
                    .and_then(|i| entries.get(i))
                    .filter(|prev| matches!(&**prev.message, Message::Assistant(_))),
                Message::System { .. } => None,
            };
            let inputs = EntryLook {
                inside: look.inside.get(&index).map_or(&[], Vec::as_slice),
                stopped: id.is_some_and(|id| look.stops.at.contains(&id)),
                calls: &calls,
                labels: id.and_then(|id| labels.get(&id)).map_or(&[], Vec::as_slice),
            };
            let draw = || message_rows((entry, index), adjacent, look, &inputs);
            let mut slot = self.messages.get_mut(index);
            if finish.is_some() {
                if let Some(slot) = slot {
                    slot.wrapped = draw();
                }
                return;
            }
            let mut h = DefaultHasher::new();
            (id, entry.author, entry.stop, entry.archived).hash(&mut h);
            inputs.hash(&mut h);
            let hash = h.finish();
            let adjacent = if let Some(cached) = slot.as_deref_mut()
                && match (&cached.adjacent, adjacent) {
                    (Some((message, facts)), Some(other)) => {
                        Arc::ptr_eq(message, other.message) && facts == other.facts
                    }
                    (cached, other) => cached.is_none() && other.is_none(),
                } {
                if cached.look == hash && Arc::ptr_eq(&cached.message, entry.message) {
                    return;
                }
                // A change to this row need not copy the other entry's facts.
                cached.adjacent.take()
            } else {
                adjacent.map(|other| (other.message.clone(), other.facts.clone()))
            };
            let cached = Cached {
                message: entry.message.clone(),
                adjacent,
                look: hash,
                wrapped: draw(),
            };
            match slot {
                Some(slot) => *slot = cached,
                None => self.messages.push(cached),
            }
        };
        match finish {
            Some(messages) => messages.iter().copied().for_each(update),
            None => (0..entries.len()).for_each(update),
        }
    }

    /// Drops every cached row, after the agent, the width, the theme or the
    /// renderers changed.
    pub(crate) fn clear(&mut self) {
        self.messages.clear();
        self.rendered.clear();
    }

    /// Replace the layout consulted by scrolling, export and selection.
    pub(crate) fn commit(&mut self, parts: Vec<Part>) {
        self.parts = parts;
    }

    /// A part's wrapped rows; `None` for a message not cached.
    fn wrapped<'a>(&'a self, part: &'a Part) -> Option<&'a Wrapped> {
        match part {
            Part::Message(index) => self.messages.get(*index).map(|cached| &cached.wrapped),
            Part::Rows(wrapped) => Some(wrapped),
        }
    }

    /// Cached and transient parts in transcript coordinates.
    fn positioned(&self) -> impl Iterator<Item = (Range<usize>, &Wrapped)> {
        let mut start = 0;
        self.parts
            .iter()
            .filter_map(|part| self.wrapped(part))
            .map(move |part| {
                let rows = start..start + part.rows.len();
                start = rows.end;
                (rows, part)
            })
    }

    /// Every item's rows in the whole transcript, top to
    /// bottom; a call's are within its message's.
    pub(crate) fn marks_in(&self) -> impl Iterator<Item = (&TranscriptItem, Range<usize>)> {
        self.positioned().flat_map(|(range, part)| {
            let at = range.start;
            part.marks
                .iter()
                .map(move |(item, rows)| (item, rows.start + at..rows.end + at))
        })
    }

    /// The rows of `item` in the transcript.
    pub(crate) fn rows_of(&self, item: &TranscriptItem) -> Option<Range<usize>> {
        self.marks_in()
            .find(|(marked, _)| *marked == item)
            .map(|(_, rows)| rows)
    }

    /// The rows that fit `height` rows at `width`, where
    /// `scroll` places them, what is below them, and where the items are.
    /// A view scrolled up shows [`Below::text_rows`] rows.
    /// A jump to an item's match counts the matches of `highlights`.
    pub(crate) fn visible(
        &self,
        (width, height): (u16, usize),
        scroll: &mut Scroll,
        highlights: &[Highlight],
    ) -> Visible {
        let counts: Vec<usize> = self
            .parts
            .iter()
            .map(|part| self.wrapped(part).map_or(0, |w| w.rows.len()))
            .collect();
        let lights = self.lights(highlights);
        let jump = scroll.jump.take();
        let top_at = match &jump {
            Some((item, ItemRow::Top(line))) => self.rows_of(item).map(|rows| {
                let last = rows.end.saturating_sub(1).max(rows.start);
                (rows.start + line).min(last)
            }),
            Some((_, ItemRow::Reveal | ItemRow::Lit(_))) | None => None,
        };
        // A view held at a row of an item stays on it when rows above it
        // come or go, at its place in the item once a resize wrapped it
        // again; a row of no item, or of one left with no rows, is held
        // where it is.
        let held_at = scroll.held.as_ref().and_then(|held| {
            let (item, row, of) = held.item.as_ref()?;
            let rows = self.rows_of(item).filter(|rows| !rows.is_empty())?;
            let row = match held.width == width {
                true => *row,
                false => row.saturating_mul(rows.len()) / (*of).max(1),
            };
            Some(
                rows.start
                    .saturating_add(row)
                    .min(rows.end.saturating_sub(1)),
            )
        });
        let (mut top, mut below) = scroll.place(&counts, height, width, (top_at, held_at));
        if let Some((item, to @ (ItemRow::Reveal | ItemRow::Lit(_)))) = jump {
            let row = self.rows_of(&item).map(|rows| match to {
                ItemRow::Lit(n) => self.lit_row(&rows, &lights, n).unwrap_or(rows.start),
                ItemRow::Reveal | ItemRow::Top(_) => rows.start,
            });
            let shown = top..top + below.text_rows(height);
            if let Some(row) = row.filter(|row| !shown.contains(row)) {
                (top, below) = scroll.place(&counts, height, width, (Some(row), None));
            }
        }
        let rows = below.text_rows(height);
        let mut shown = Vec::with_capacity(rows);
        let mut prompt = None;
        for (range, part) in self.positioned() {
            if range.start >= top + rows {
                break;
            }
            if range.start <= top
                && !range.is_empty()
                && let Some(message) = &part.prompt
            {
                prompt = (range.end <= top).then_some(message);
            }
            if range.end > top {
                let from = top.saturating_sub(range.start);
                let to = (top + rows).min(range.end) - range.start;
                shown.extend(part.drawn(from..to, range.start, &lights));
            }
        }
        let at_top = scroll.held.as_mut().and_then(|held| {
            // The innermost item there: the one that starts last.
            let holding = self.marks_in().filter(|(_, rows)| rows.contains(&top));
            let (item, rows) = holding.max_by_key(|(_, rows)| rows.start)?;
            let row = top - rows.start;
            held.item = Some((item.clone(), row, rows.len()));
            Some((item.clone(), row))
        });
        Visible {
            prompt: prompt.cloned(),
            rows: shown,
            below,
            first: top,
            top: at_top,
        }
    }

    /// The transcript of `agent` as laid out, with the matches of
    /// `highlights` in each row, counted only when one is set, and
    /// `on_screen` on screen.
    pub(crate) fn laid_out(
        &self,
        agent: Option<Entity>,
        highlights: &[Highlight],
        on_screen: Range<usize>,
    ) -> DrawnTranscript {
        let items = self
            .marks_in()
            .map(|(item, rows)| (item.clone(), rows))
            .collect();
        let lights = self.lights(highlights);
        let rows = lights.rows(self.joined(), 0, None);
        DrawnTranscript::new(agent, rows, items, on_screen)
    }

    /// `highlights`, with the placement of their spans.
    fn lights<'a>(&self, highlights: &'a [Highlight]) -> Lights<'a> {
        let mut lights = Lights {
            highlights,
            placed: HashMap::new(),
        };
        if highlights
            .iter()
            .all(|highlight| highlight.spans.is_empty())
        {
            return lights;
        }
        let starts: Vec<usize> = self
            .joined()
            .enumerate()
            .filter(|(_, (_, joint))| joint.is_none())
            .map(|(row, _)| row)
            .collect();
        let items: HashMap<&TranscriptItem, Range<usize>> = self.marks_in().collect();
        for (index, highlight) in highlights.iter().enumerate() {
            for span in &highlight.spans {
                let rows = match &span.item {
                    Some(item) => items.get(item).cloned(),
                    None => Some(0..usize::MAX),
                };
                let Some(rows) = rows else { continue };
                let first = starts.partition_point(|&start| start < rows.start);
                let line = starts
                    .get(first.saturating_add(span.line))
                    .filter(|row| rows.contains(row));
                if let Some(&row) = line {
                    let placed = lights.placed.entry((index, row)).or_default();
                    placed.push(span.bytes.clone());
                }
            }
        }
        lights
    }

    /// The row among `rows` with match `n` of `lights`.
    fn lit_row(&self, rows: &Range<usize>, lights: &Lights<'_>, n: usize) -> Option<usize> {
        // An item's rows are whole lines, so its matches are all in them.
        let drawn = lights.rows(self.rows_in(rows.clone()), rows.start, None);
        let mut before = 0;
        drawn
            .iter()
            .position(|row| {
                before += row.lit_total();
                before > n
            })
            .map(|at| rows.start + at)
    }

    /// The wrapped part containing a row, its offset, and the local row.
    fn part_at(&self, row: usize) -> Option<(&Wrapped, usize, usize)> {
        let (range, part) = self.positioned().find(|(range, _)| range.contains(&row))?;
        Some((part, range.start, row - range.start))
    }

    pub(crate) fn logical_rows(&self, row: usize) -> Option<Range<usize>> {
        let (part, start, local) = self.part_at(row)?;
        let line = part.logical_rows(local);
        Some(start + line.start..start + line.end)
    }

    /// The nonblank block at `row`, without crossing the innermost item.
    pub(crate) fn block_rows(&self, row: usize) -> Option<Range<usize>> {
        let (part, start, local) = self.part_at(row)?;
        let line = part.logical_rows(local);
        if part.blank(&line) {
            return None;
        }
        let Some((_, item)) = part
            .marks
            .iter()
            .rev()
            .filter(|(_, rows)| rows.contains(&local))
            .min_by_key(|(_, rows)| rows.len())
        else {
            return Some(start + line.start..start + line.end);
        };
        let mut block = line;
        while block.start > item.start && !part.list_start(block.start) {
            let before = part.logical_rows(block.start - 1);
            if before.start < item.start || part.blank(&before) {
                break;
            }
            block.start = before.start;
        }
        while block.end < item.end && block.end < part.rows.len() && !part.list_start(block.end) {
            let after = part.logical_rows(block.end);
            if after.end > item.end || part.blank(&after) {
                break;
            }
            block.end = after.end;
        }
        Some(start + block.start..start + block.end)
    }

    /// Borrows the requested range of wrapped rows.
    pub(crate) fn rows_in(
        &self,
        range: Range<usize>,
    ) -> impl Iterator<Item = (&Line<'static>, Option<&RowWrap>)> {
        self.joined().skip(range.start).take(range.len())
    }

    /// Every row, with how it continues the row before it.
    fn joined(&self) -> impl Iterator<Item = (&Line<'static>, Option<&RowWrap>)> {
        self.parts
            .iter()
            .filter_map(|part| self.wrapped(part))
            .flat_map(|w| w.rows.iter().zip(&w.continues))
            .map(|(row, continues)| (row, continues.as_ref()))
    }
}

/// `lines` wrapped to `width`, and `marks` of lines moved to the rows
/// they wrap to.
fn wrap_marked(
    lines: Vec<LookLine>,
    mut marks: Vec<(TranscriptItem, Range<usize>)>,
    width: usize,
) -> Wrapped {
    let mut rows = Vec::with_capacity(lines.len());
    let mut continues = Vec::with_capacity(lines.len());
    let mut code = Vec::new();
    // The first row of each line, and past the last.
    let mut starts = Vec::with_capacity(lines.len() + 1);
    for line in lines {
        let start = rows.len();
        starts.push(start);
        for (row, joint) in wrap(&line.line, width) {
            rows.push(row);
            continues.push(joint);
        }
        if line.code.is_some() {
            code.push((start..rows.len(), line));
        }
    }
    starts.push(rows.len());
    let row = |line: usize| starts.get(line).copied().unwrap_or(rows.len());
    for (_, lines) in &mut marks {
        *lines = row(lines.start)..row(lines.end);
    }
    Wrapped {
        prompt: None,
        rows,
        continues,
        marks,
        code,
        width,
    }
}

/// Where the transcript is scrolled: following its bottom, or held at the
/// row the user scrolled to, which then stays put as rows arrive below.
#[derive(Clone, Default, serde::Serialize, serde::Deserialize)]
pub(crate) struct Scroll {
    /// The row held at the top of the screen; `None` follows the bottom.
    held: Option<Held>,
    /// Rows the keys moved the view since the last frame, up positive.
    #[serde(skip)]
    moved: isize,
    /// An item to go to at the next frame, and which row of it.
    #[serde(skip)]
    jump: Option<(TranscriptItem, ItemRow)>,
}

/// The top row of a view scrolled up.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct Held {
    /// Its index in the whole transcript.
    top: usize,
    /// The part it is in, its row there and that part's rows, to find it
    /// again after a resize re-wraps everything above it.
    part: usize,
    row: usize,
    rows: usize,
    /// The transcript's width and rows at the last frame.
    width: u16,
    total: usize,
    /// Whether rows arrived below since the view was held.
    grew: bool,
    /// The innermost item it is in, its row there and that item's rows, to
    /// find it again when rows above it come or go; `None` in rows of no
    /// item.
    item: Option<(TranscriptItem, usize, usize)>,
}

/// What is below a view scrolled up.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Below {
    /// Nothing: the view follows the bottom.
    #[default]
    Nothing,
    /// Rows that were there when the view was scrolled up.
    More,
    /// Rows that arrived since.
    New,
}

impl Below {
    /// The text rows of a view `height` rows high with this below it: a
    /// view scrolled up leaves its last row to the marker of what is below,
    /// unless that would leave it no text row.
    pub(crate) fn text_rows(self, height: usize) -> usize {
        match self {
            Self::More | Self::New if height > 1 => height - 1,
            _ => height,
        }
    }
}

impl Scroll {
    /// Moves the view `rows` up.
    pub(crate) fn up(&mut self, rows: usize) {
        self.moved = self
            .moved
            .saturating_add(isize::try_from(rows).unwrap_or(isize::MAX));
    }

    /// Moves the view `rows` down; reaching the bottom follows it again.
    pub(crate) fn down(&mut self, rows: usize) {
        self.moved = self
            .moved
            .saturating_sub(isize::try_from(rows).unwrap_or(isize::MAX));
    }

    /// Follows the bottom again.
    pub(crate) fn follow(&mut self) {
        *self = Self::default();
    }

    /// Shows `row` of `item` at the next frame.
    pub(crate) fn to(&mut self, item: TranscriptItem, row: ItemRow) {
        self.jump = Some((item, row));
    }

    /// The top row of a view `height` rows high over parts of `counts`
    /// rows at `width`, after the keys' moves or a jump to `at`; holds it
    /// while it is above the bottom. `held_at` is where the row held is
    /// now, when it is a row of an item still there; else it is held at its
    /// index, or after a resize at its place in its part.
    fn place(
        &mut self,
        counts: &[usize],
        height: usize,
        width: u16,
        (at, held_at): (Option<usize>, Option<usize>),
    ) -> (usize, Below) {
        let total: usize = counts.iter().sum();
        let bottom = total.saturating_sub(height);
        let moved = std::mem::take(&mut self.moved);
        let (top, grew) = match (at, &self.held, held_at) {
            (Some(at), ..) => (at, false),
            (None, None, _) => (bottom, false),
            (None, Some(held), _) if held.width == width => {
                let top = held_at.unwrap_or(held.top);
                // Rows that came above it are not new output below it.
                let below = |total: usize, top: usize| total.saturating_sub(top);
                (
                    top,
                    held.grew || below(total, top) > below(held.total, held.top),
                )
            }
            (None, Some(held), Some(top)) => (top, held.grew),
            (None, Some(held), None) => {
                let start: usize = counts.iter().take(held.part).sum();
                let rows = counts.get(held.part).copied().unwrap_or(0);
                let row = (held.row * rows / held.rows.max(1)).min(rows.saturating_sub(1));
                (start + row, held.grew)
            }
        };
        let top = top.saturating_add_signed(moved.saturating_neg());
        if top >= bottom {
            self.held = None;
            return (bottom, Below::Nothing);
        }
        let (mut part, mut start) = (0, 0);
        for (index, count) in counts.iter().enumerate() {
            part = index;
            if start + count > top {
                break;
            }
            start += count;
        }
        self.held = Some(Held {
            top,
            part,
            row: top - start,
            rows: counts.get(part).copied().unwrap_or(0),
            width,
            total,
            grew,
            item: None,
        });
        (top, if grew { Below::New } else { Below::More })
    }
}

/// The result of each call of `reply` among those of `results`, in call
/// order ([`answered_by`]).
fn answers<'a>(
    reply: &AssistantMessage,
    results: Option<&'a Message>,
) -> Vec<Option<&'a ToolResult>> {
    let calls = reply.tool_calls().map(|call| &call.id);
    let results = results.into_iter().flat_map(Message::results);
    answered_by(calls, results.map(|result| (&result.call, result)))
}

/// Wrap the entry with its annotations and item ranges. The adjacent
/// message supplies results for a reply or calls whose results to skip
/// for a user message. Archived entries have no item ranges.
fn message_rows(
    (entry, at): (&ShownEntry<'_>, usize),
    adjacent: Option<&ShownEntry<'_>>,
    look: &Look<'_>,
    inputs: &EntryLook<'_>,
) -> Wrapped {
    let mut lines = Vec::new();
    let mut marks = Vec::new();
    let (message, id, author) = (&**entry.message, entry.id, entry.author);
    let mut prompt = None;
    // The note a stop leaves for the model; the stop is drawn under the
    // turn it cut off.
    let note = entry.stop;
    let inside_before = |item: usize,
                         lines: &mut Vec<LookLine>,
                         marks: &mut Vec<(TranscriptItem, Range<usize>)>| {
        for (_, inside) in inputs.inside.iter().filter(|(before, _)| *before == item) {
            marks.extend(inside.draw(look, Some(at), lines));
        }
    };
    let media = |index,
                 content: &dyn Fn() -> RenderContent,
                 lines: &mut Vec<LookLine>,
                 marks: &mut Vec<(TranscriptItem, Range<usize>)>| {
        let key = RenderKey::Content(at, index);
        let (drawn, _) = look.renderers.block(key, || {
            RenderInput::Content(ContentRender {
                message: id,
                index,
                content: content(),
                assistant: matches!(message, Message::Assistant(_)),
            })
        });
        let start = lines.len();
        lines.extend(drawn);
        if let Some(id) = id {
            marks.push((TranscriptItem::Content(id, index), start..lines.len()));
        }
    };
    match message {
        Message::System { .. } => {}
        Message::User { content } => {
            let mut drawn = match adjacent.map(|prev| &**prev.message) {
                Some(Message::Assistant(reply)) => answers(reply, Some(message)),
                _ => Vec::new(),
            };
            // Skip unanswered calls once, not on every result lookup.
            drawn.retain(Option::is_some);
            // Text beside tool results is no one's typing, such as a compaction note.
            let results = message.results().next().is_some();
            let delivered =
                author.filter(|author| author.kind != AuthorKind::User || author.title.is_some());
            let visible = |item: &UserContent| match item {
                UserContent::Text(text) => unattached(&text.text).is_none(),
                _ => true,
            };
            if !results && delivered.is_none() && content.iter().any(visible) {
                prompt = Some(entry.message.clone());
            }
            for (item_at, item) in content.iter().enumerate() {
                inside_before(item_at, &mut lines, &mut marks);
                let block: &dyn Fn() -> RenderContent = match item {
                    UserContent::Text(text) => {
                        if let Some((label, body)) = attached_file(&text.text) {
                            let count = body.lines().count();
                            let header = Line::from(format!("  [{label}, {count} lines]")).dim();
                            let body = text_rows(body, Style::new().dim());
                            lines.extend(on_band(
                                std::iter::once(header).chain(body),
                                look.theme.user,
                            ));
                            continue;
                        }
                        // An unattached note is the model's copy of a notice the user saw.
                        if note || unattached(&text.text).is_some() {
                            continue;
                        }
                        lines.push(LookLine::default());
                        match delivered {
                            Some(author) => lines.extend(on_band(
                                delivered_lines((at, item_at), id, author, &text.text, look),
                                look.theme.tool,
                            )),
                            None if results => lines.extend(on_band(
                                text_rows(&text.text, Style::new().dim()),
                                look.theme.tool,
                            )),
                            None => lines.extend(on_band(user_lines(&text.text), look.theme.user)),
                        }
                        continue;
                    }
                    UserContent::ToolResult(result) => {
                        // Results paired by occurrence were drawn under their calls.
                        if drawn
                            .iter()
                            .flatten()
                            .any(|prior| std::ptr::eq(*prior, result))
                        {
                            continue;
                        }
                        let style = result_style(result.is_error);
                        let rows = text_rows(&result_text(result), style);
                        lines.extend(on_band(rows, look.theme.tool));
                        continue;
                    }
                    UserContent::Image(image) => &move || RenderContent::Image(image.clone()),
                    UserContent::Audio(audio) => &move || RenderContent::Audio(audio.clone()),
                    UserContent::Video(video) => &move || RenderContent::Video(video.clone()),
                    UserContent::Document(document) => {
                        &move || RenderContent::Document(document.clone())
                    }
                };
                media(item_at, block, &mut lines, &mut marks);
            }
            if inputs.stopped {
                let band = if results {
                    look.theme.tool
                } else {
                    look.theme.user
                };
                lines.extend(on_band(
                    [Line::from("  [stopped before it was answered]").dim()],
                    band,
                ));
            }
        }
        Message::Assistant(assistant) => {
            // Each call's result and facts, by its place in the reply.
            let results = answers(assistant, adjacent.map(|next| &**next.message));
            let facts = adjacent.zip(id).map(|(next, id)| {
                let calls = CallRef::calls(id, assistant).map(|(at, call)| (at, &call.id));
                next.facts.of(calls)
            });
            let facts = facts.into_iter().flatten().chain(std::iter::repeat(None));
            let mut calls = results.into_iter().zip(facts);
            let mut projected = inputs.calls.iter().copied();
            for (item_at, item) in assistant.content.iter().enumerate() {
                inside_before(item_at, &mut lines, &mut marks);
                match item {
                    AssistantContent::Text(text) => {
                        let source = id.map(|id| MarkIn::Message { id, block: item_at });
                        let labels = inputs
                            .labels
                            .iter()
                            .copied()
                            .filter(|mark| Some(mark.r#in) == source);
                        look.reply(&text.text, labels, &mut lines);
                    }
                    AssistantContent::Reasoning(reasoning) => {
                        lines.extend(reasoning_lines(&reasoning.text, look.width, look.theme));
                    }
                    AssistantContent::ToolCall(call) => {
                        let (result, facts) = calls.next().unwrap_or_default();
                        let key = RenderKey::Tool(at, item_at);
                        let projected = projected.next().unwrap_or_default();
                        let item = projected.item;
                        let call = || ToolRender {
                            call: call.clone(),
                            result: result.cloned(),
                            state: match projected.state {
                                Some(state) => state.clone(),
                                None if result.is_some() => CallState::Done,
                                None => CallState::Running(None),
                            },
                            theme: *look.theme,
                            facts: facts.cloned(),
                            took: projected.took,
                            output: projected.output.cloned(),
                            children: projected.children.0.to_vec(),
                            item,
                        };
                        look.call_lines(key, item, call, (&mut lines, &mut marks));
                    }
                    AssistantContent::Image(image) => {
                        media(
                            item_at,
                            &|| RenderContent::Image(image.clone()),
                            &mut lines,
                            &mut marks,
                        );
                    }
                    // A provider item with no meaning here shows nothing.
                    _ => {}
                }
            }
            if inputs.stopped {
                lines.push(Line::from("[stopped]").dim().into());
            }
        }
    }
    if entry.archived {
        marks.clear();
    } else if let Some(id) = id {
        marks.insert(0, (TranscriptItem::Message(id), 0..lines.len()));
    }
    let mut wrapped = wrap_marked(lines, marks, look.width);
    wrapped.prompt = prompt;
    wrapped
}

/// Text an agent or a plugin sent, without the header the model reads:
/// drawn by the render system of the plugin that sent it, if it has one,
/// else as where it came from and its start.
fn delivered_lines(
    (message, block): (usize, usize),
    id: Option<MessageId>,
    author: &Author,
    text: &str,
    look: &Look<'_>,
) -> Vec<LookLine> {
    let key = RenderKey::Entry(message, block);
    let (lines, _) = look.renderers.block(key, || {
        let body = author
            .header()
            .and_then(|header| text.strip_prefix(&header))
            .map_or(text, |body| body.trim_start_matches('\n'));
        RenderInput::Entry(EntryRender {
            id,
            plugin: plugin_name(author).to_owned(),
            title: author.label(),
            text: body.to_owned(),
        })
    });
    lines
}

/// The lines of the notice `at` in the notices shown, coloured by its
/// level, marked as that item.
pub(crate) fn notice_lines(
    (at, notice): (usize, &ShownNotice),
    lines: &mut Vec<LookLine>,
) -> (TranscriptItem, Range<usize>) {
    let style = match notice.level {
        NoticeLevel::Info => Style::new().fg(Color::Magenta),
        NoticeLevel::Warn => Style::new().fg(Color::Yellow),
        NoticeLevel::Error => Style::new().fg(Color::Red),
    };
    let start = lines.len();
    lines.extend(
        plain_lines(&notice.text, style)
            .into_iter()
            .map(LookLine::from),
    );
    (TranscriptItem::Notice(at), start..lines.len())
}

/// `lines` on the band `band`, each where it has no background of its
/// own, such as a diff's line: the background of every row it wraps to.
pub(crate) fn on_band(
    lines: impl IntoIterator<Item = impl Into<LookLine>>,
    band: Color,
) -> impl Iterator<Item = LookLine> {
    lines.into_iter().map(move |line| {
        let mut line = line.into();
        line.line.style.bg = line.line.style.bg.or(Some(band));
        line
    })
}

/// `text`'s lines in one style.
pub(crate) fn plain_lines(text: &str, style: Style) -> Vec<Line<'static>> {
    text.lines()
        .map(|line| Line::styled(line.replace('\t', "    "), style))
        .collect()
}

#[cfg(test)]
mod tests;
