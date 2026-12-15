//! `/team` shows the live organization. `/team inspect` opens detailed pickers.
//!
//! ```
//! use rig_basics::agent_picker::{Evidence, TeamFact, TeamLabel};
//! use rig_harness::prelude::*;
//!
//! fn publish(mut commands: Commands, agents: Query<Entity, Added<Agent>>) {
//!     let group = commands.spawn(TeamLabel("review".into())).id();
//!     for agent in &agents {
//!         commands.spawn(TeamFact {
//!             from: group, relation: "assigned".into(), to: agent,
//!             source: "panel".into(), evidence: Evidence::Declared,
//!         });
//!     }
//! }
//! ```

#[cfg(feature = "tui")]
mod overview;

use super::show;
use crate::subagents::{Awaiting, Awaits, Lifecycle, MESSAGE, Peers, Report, TASK, WAIT};
use bevy_ecs::{query::QueryData, system::SystemParam};
use rig_core::completion::Message;
use rig_ecs::prelude::*;
use rig_harness::pick::{PickItem, Picked, Picker};
use rig_harness::prelude::CurrentAgentSystems;
use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap};

/// Public name of a group, artifact or other endpoint in `/team`.
/// Do not include private text. Without one the view uses the entity id.
#[derive(Component, Clone, Debug)]
pub struct TeamLabel(pub String);

/// How the publisher knows a relation in [`TeamFact`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Evidence {
    /// The plan, not confirmation that it ran.
    Declared,
    /// The publisher witnessed it.
    Observed,
    /// A deduction, not a direct observation.
    Inferred,
    /// Public existence only. Keep private endpoints out of the fact too.
    Withheld,
    /// No longer known to be current.
    Stale,
    /// No observation available.
    Unavailable,
}

/// One public directed relation for `/team`, on its own entity. Use only
/// public endpoints and text. This grants no authority. The publisher
/// updates or removes the fact, and recreates it after restore if known.
#[derive(Component, Clone, Debug)]
pub struct TeamFact {
    /// Subject, optionally named by [`TeamLabel`].
    pub from: Entity,
    /// Verb, such as `reviewed`.
    pub relation: String,
    /// Object, optionally named by [`TeamLabel`].
    pub to: Entity,
    /// Publisher and evidence location, such as a program line.
    pub source: String,
    /// The publisher's claim, not verified by the view.
    pub evidence: Evidence,
}

impl TeamFact {
    pub(crate) const DECLARED_INPUT: &str = "declared input";
}

pub(super) fn add(app: &mut App) {
    app.add_command(
        "team",
        "Watch the live team; /team inspect opens dependencies and history",
        team,
    );
    #[cfg(feature = "tui")]
    overview::add(app);
    app.add_observer(navigate);
    let update = refresh
        .run_if(any_with_component::<View>)
        .after(CurrentAgentSystems);
    #[cfg(feature = "tui")]
    let update = update.before(rig_tui::ChoiceSystems);
    app.add_systems(Update, update);
}

#[derive(QueryData)]
struct Participant {
    entity: Entity,
    id: &'static AgentId,
    parent: Option<&'static SpawnedBy>,
    lifecycle: Option<&'static Lifecycle>,
    ledger: Option<&'static Awaiting>,
    busy: Has<ActiveTurn>,
    peers: Has<Peers>,
    access: &'static ToolAccess,
    usage: &'static LastUsage,
    choice: Option<&'static ModelChoice>,
}

#[derive(QueryData)]
struct Work {
    entity: Entity,
    effect: &'static Effect,
    agent: Option<&'static ForAgent>,
    waits: Option<&'static Awaits>,
    holds: Option<&'static Holds>,
    message: Option<&'static Incoming>,
    tool: Option<&'static ToolRequest>,
    place: Option<&'static InReply>,
    model: Has<ModelRequest>,
    sent: Option<&'static SentTo>,
    report: Has<Report>,
    queued: Has<Waiting>,
    started: Has<Started>,
    answered: Has<Outcome>,
}

impl WorkItem<'_, '_> {
    fn dependency(&self) -> Option<(Entity, Entity, bool)> {
        let wait = self.waits.filter(|_| !self.answered)?;
        let joined = self
            .tool
            .is_some_and(|t| t.call.function.name.as_str() == TASK);
        Some((self.agent?.0, wait.0, joined))
    }
}

#[derive(SystemParam)]
struct Sources<'w, 's> {
    agents: Query<'w, 's, Participant, With<Agent>>,
    work: Query<'w, 's, Work, Without<Settled>>,
    facts: Query<'w, 's, (Entity, &'static TeamFact)>,
    entities: Query<'w, 's, Option<&'static TeamLabel>>,
    conversations: Query<'w, 's, (&'static AgentId, &'static Conversation), With<Agent>>,
}

#[derive(Default)]
struct Graph {
    nodes: BTreeMap<Entity, Node>,
    edges: Vec<Edge>,
}

struct Node {
    label: String,
    evidence: String,
    agent: Option<String>,
    degree: usize,
}

struct Edge {
    from: Entity,
    to: Entity,
    relation: String,
    source: String,
}

impl Graph {
    fn link(
        &mut self,
        from: Entity,
        to: Entity,
        relation: impl Into<String>,
        source: impl Into<String>,
    ) {
        self.edges.push(Edge {
            from,
            to,
            relation: relation.into(),
            source: source.into(),
        });
    }

    fn label(&self, entity: Entity) -> String {
        self.nodes.get(&entity).map_or_else(
            || format!("unavailable {entity}"),
            |node| node.label.clone(),
        )
    }
}

impl Sources<'_, '_> {
    fn graph(&self) -> Graph {
        let mut graph = Graph::default();
        let ids: HashMap<_, _> = self
            .agents
            .iter()
            .map(|a| (a.id.0.as_str(), a.entity))
            .collect();
        for agent in &self.agents {
            let me = agent.entity;
            let mut state = match agent.lifecycle {
                Some(Lifecycle::WaitingOn(other)) => {
                    graph.link(
                        me,
                        *other,
                        "parked on",
                        "Lifecycle::WaitingOn · one possible resumer",
                    );
                    "parked"
                }
                Some(Lifecycle::Working) => "working",
                Some(Lifecycle::Finished(_)) => "finished",
                None if agent.busy => "active turn",
                None => "idle",
            }
            .to_owned();
            if let Some(parent) = agent.parent {
                graph.link(
                    parent.parent(),
                    me,
                    "spawned",
                    "SpawnedBy · stop propagates to children",
                );
            }
            if let Some(open) = agent.ledger.filter(|a| !a.0.is_empty()) {
                state.push_str(&format!(" · {} pending", open.0.len()));
                for request in &open.0 {
                    if let Some(&other) = ids.get(request.to.0.as_str()) {
                        graph.link(
                            me,
                            other,
                            format!("pending {}", request.id.0),
                            "Awaiting · request outstanding, not proof of waiting",
                        );
                    } else {
                        state.push_str(&format!(
                            " · {} unavailable for {}",
                            request.to.0, request.id.0
                        ));
                    }
                }
            }
            let allowed: Vec<_> = [TASK, MESSAGE, WAIT]
                .into_iter()
                .filter(|name| agent.access.allows(name))
                .collect();
            let tokens = agent
                .usage
                .usage()
                .and_then(|u| u.total_tokens)
                .map_or_else(|| "unknown".into(), |n| n.to_string());
            let model = agent.choice.map_or("unknown", |m| m.0.as_str());
            let evidence = format!(
                "AgentId {} · configured {model} · {me} · ToolAccess allows {:?} before gates · Peers {} · last reply tokens {tokens}",
                agent.id.0, allowed, agent.peers
            );
            graph.nodes.insert(
                me,
                Node {
                    label: format!("{} · {state} · {me}", agent.id.short()),
                    evidence,
                    agent: Some(agent.id.0.clone()),
                    degree: 0,
                },
            );
        }
        let active: HashMap<_, _> = self
            .work
            .iter()
            .map(|work| (work.effect.id(), work.entity))
            .collect();
        for work in &self.work {
            let me = work.entity;
            let id = work.effect.id();
            let phase = if work.answered {
                "answered"
            } else if work.started {
                "started"
            } else if work.queued {
                "serialized"
            } else {
                "pending start"
            };
            let mut label = if let Some(message) = work.message {
                if let Some(from) = message.author.from.as_deref().and_then(|id| ids.get(id)) {
                    graph.link(*from, me, "authored", "Incoming.author");
                }
                let kind = if work.report { "report" } else { "message" };
                let request = message.author.request.as_ref().map_or("", |r| r.0.as_str());
                format!("{kind} {:?} {request}", message.mode)
            } else if let Some(tool) = work.tool {
                let place = work.place.map(|p| p.at().wire()).unwrap_or_default();
                format!("{} {place}", tool.call.function.name.as_str())
            } else if let Some(sent) = work.sent {
                format!("sent to {}", sent.0.spec.reference())
            } else if work.model {
                "model".into()
            } else {
                "effect".into()
            };
            label.push_str(&format!(" · {phase} · {id}"));
            if let Some(holds) = work.holds {
                label.insert_str(0, "held · ");
                for hold in holds.iter() {
                    graph.link(me, hold, "held by", "HoldOf · prevents start or settlement");
                }
            }
            if let Some(of) = work.agent {
                graph.link(me, of.0, "for", "ForAgent");
            }
            if let Some((from, to, joined)) = work.dependency() {
                let reason = if joined {
                    "join · final report"
                } else {
                    "wait call"
                };
                graph.link(from, to, reason, format!("Awaits · {id}"));
            }
            if let Some(parent) = work.effect.parent.and_then(|id| active.get(&id)) {
                graph.link(*parent, me, "started", "Effect.parent · active cause");
            }
            let parent = work
                .effect
                .parent
                .map_or_else(|| "none recorded".into(), |id| id.to_string());
            graph.nodes.insert(
                me,
                Node {
                    label,
                    evidence: format!("Effect {id} · parent {parent} · {me}"),
                    agent: None,
                    degree: 0,
                },
            );
        }
        for (entity, fact) in &self.facts {
            graph.link(
                fact.from,
                fact.to,
                format!("plugin {:?} · {}", fact.evidence, fact.relation),
                format!("TeamFact {entity} · {}", fact.source),
            );
        }
        for edge in &graph.edges {
            for endpoint in [edge.from, edge.to] {
                if let Ok(name) = self.entities.get(endpoint) {
                    let node = graph.nodes.entry(endpoint).or_insert_with(|| Node {
                        label: name.map_or_else(
                            || endpoint.to_string(),
                            |n| format!("{} · {endpoint}", n.0),
                        ),
                        evidence: format!("Entity {endpoint}"),
                        agent: None,
                        degree: 0,
                    });
                    node.degree += 1;
                }
            }
        }
        graph
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Page {
    Team,
    Links,
    Node(Entity),
    History(Option<Entity>),
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Row {
    Back,
    Links,
    Edge(Entity, Entity, String, String),
    Open(Entity, String),
    History(Option<Entity>),
    Node(Entity),
    Follow(Entity, String, String),
    Past(Reverse<u64>, Entity, Reverse<u64>),
}

impl Sources<'_, '_> {
    fn rows(&self, page: Page) -> (String, BTreeMap<Row, String>) {
        let mut rows = BTreeMap::new();
        if page != Page::Team {
            rows.insert(Row::Back, "Back".into());
        }
        if let Page::History(target) = page {
            for agent in &self.agents {
                let me = agent.entity;
                if target.is_some_and(|id| id != me) {
                    continue;
                }
                let Ok((id, conversation)) = self.conversations.get(me) else {
                    continue;
                };
                for entry in conversation.entries() {
                    let kind = match entry.message {
                        Message::Assistant(reply) => {
                            let calls: Vec<_> = reply
                                .tool_calls()
                                .map(|c| c.function.name.as_str())
                                .collect();
                            format!("reply {}", calls.join(", "))
                        }
                        Message::System { .. } => "system".into(),
                        Message::User { .. } if entry.is_stop_marker() => "stop marker".into(),
                        Message::User { .. } => "input/result".into(),
                    };
                    let from = entry
                        .author
                        .and_then(|a| a.from.as_deref())
                        .unwrap_or("unknown");
                    let request = entry
                        .author
                        .and_then(|a| a.request.as_ref())
                        .map_or("", |r| r.0.as_str());
                    rows.insert(
                        Row::Past(Reverse(entry.made), me, Reverse(entry.id.get())),
                        format!(
                            "{} {} · {kind} · {} ms · in {} · from {from} · {request}",
                            id.short(),
                            entry.id,
                            entry.made,
                            id.0
                        ),
                    );
                }
            }
            return (
                "History · retained messages only · creation ms, not read time".into(),
                rows,
            );
        }
        let graph = self.graph();
        if page == Page::Links {
            for edge in &graph.edges {
                rows.insert(
                    Row::Edge(
                        edge.from,
                        edge.to,
                        edge.relation.clone(),
                        edge.source.clone(),
                    ),
                    format!(
                        "{} → {} → {} · {}",
                        graph.label(edge.from),
                        edge.relation,
                        graph.label(edge.to),
                        edge.source
                    ),
                );
            }
            return (
                "Live links · filter by endpoint or relation · Enter follows the arrow".into(),
                rows,
            );
        }
        if let Page::Node(me) = page {
            if let Some(node) = graph.nodes.get(&me) {
                if let Some(id) = &node.agent {
                    rows.insert(
                        Row::Open(me, id.clone()),
                        format!("Open live conversation · {id} · {me}"),
                    );
                    rows.insert(Row::History(Some(me)), "History · read only".into());
                }
                for edge in &graph.edges {
                    let (arrow, other) = if edge.from == me {
                        ("→", edge.to)
                    } else if edge.to == me {
                        ("←", edge.from)
                    } else {
                        continue;
                    };
                    let key = Row::Follow(
                        other,
                        format!("{arrow} {}", edge.relation),
                        edge.source.clone(),
                    );
                    rows.insert(
                        key,
                        format!(
                            "{arrow} {} · {} · {}",
                            edge.relation,
                            graph.label(other),
                            edge.source
                        ),
                    );
                }
                return (format!("Live · {} · {}", node.label, node.evidence), rows);
            }
            return (format!("Unavailable · {me}"), rows);
        }
        rows.insert(Row::Links, "Links · all current relations".into());
        rows.insert(
            Row::History(None),
            "History · all retained messages · read only".into(),
        );
        for (&id, node) in &graph.nodes {
            rows.insert(
                Row::Node(id),
                format!("{} · {} links · {}", node.label, node.degree, node.evidence),
            );
        }
        (
            format!(
                "Live · {} nodes · {} links · type to filter · Right for evidence",
                graph.nodes.len(),
                graph.edges.len()
            ),
            rows,
        )
    }
}

/// Slots never change targets. Even a delayed pick on a disappeared row
/// cannot select its replacement. A fresh inspector drops retired slots.
#[derive(Component, Clone)]
struct View {
    page: Page,
    back: Vec<(Page, Row)>,
    slots: Vec<Row>,
}

impl View {
    fn render(&mut self, sources: &Sources, picker: &mut Picker) {
        let (body, mut rows) = sources.rows(self.page);
        picker.body = body.chars().filter(|c| !c.is_control()).collect();
        let mut items = Vec::new();
        for slot in &self.slots {
            items.push(
                rows.remove(slot)
                    .map_or_else(|| PickItem::new("[stale] unavailable", ""), item),
            );
        }
        for (key, label) in rows {
            self.slots.push(key);
            items.push(item(label));
        }
        picker.items = items;
    }

    fn spawn(
        mut self,
        agent: Entity,
        selected: Option<Row>,
        sources: &Sources,
        commands: &mut Commands,
    ) {
        let mut picker = Picker::new("Team").for_agent(agent);
        self.slots.clear();
        self.render(sources, &mut picker);
        if let Some(index) = self
            .slots
            .iter()
            .position(|row| Some(row) == selected.as_ref())
        {
            picker.selected = index;
        }
        commands.spawn((picker, self));
    }
}

fn item(mut label: String) -> PickItem {
    label.retain(|c| !c.is_control());
    PickItem {
        more: Some(label.clone()),
        ..PickItem::new(label, "")
    }
}

fn team(
    In(args): In<CommandArgs>,
    sources: Sources,
    #[cfg(feature = "tui")] screen: Option<Res<rig_tui::TerminalSize>>,
    #[cfg(feature = "tui")] test: Option<Res<rig_tui::TuiTestScreen>>,
    mut notices: MessageWriter<Notice>,
    mut commands: Commands,
) {
    #[cfg(feature = "tui")]
    if args.args.is_empty() && (test.is_some() || screen.is_some_and(|s| !s.0.is_empty())) {
        overview::open(args.agent, &mut commands);
        return;
    }
    if !args.args.is_empty() && args.args != "inspect" {
        notices.write(Notice::error(
            args.agent,
            format!(
                "Unknown team view {:?}. Use /team or /team inspect.",
                args.args
            ),
        ));
        return;
    }
    View {
        page: Page::Team,
        back: Vec::new(),
        slots: Vec::new(),
    }
    .spawn(
        args.agent,
        Some(Row::Node(args.agent)),
        &sources,
        &mut commands,
    );
}

fn navigate(
    picked: On<Picked>,
    views: Query<(&View, &Picker)>,
    sources: Sources,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    let Ok((view, picker)) = views.get(picked.entity) else {
        return;
    };
    let Some(agent) = picker.agent else {
        return;
    };
    let Some(row) = picked
        .chosen
        .as_ref()
        .and_then(|c| view.slots.get(*c.items.first()?))
    else {
        return;
    };
    // A queued pick can outlive the relationship even if both agents live.
    if !sources.rows(view.page).1.contains_key(row) {
        notices.write(Notice::error(
            agent,
            "This team selection is stale. Open /team inspect again.",
        ));
        return;
    }
    let mut next = view.clone();
    let mut selected = None;
    match row {
        Row::Open(entity, _) => {
            show(*entity, &mut commands);
            return;
        }
        Row::Back => {
            let Some((page, row)) = next.back.pop() else {
                return;
            };
            next.page = page;
            selected = Some(row);
        }
        Row::Past(..) => selected = Some(row.clone()),
        _ => {
            next.back.push((view.page, row.clone()));
            next.page = match row {
                Row::History(target) => Page::History(*target),
                Row::Links => Page::Links,
                Row::Edge(_, to, ..) => Page::Node(*to),
                Row::Node(target) | Row::Follow(target, ..) => Page::Node(*target),
                _ => return,
            };
        }
    }
    next.spawn(agent, selected, &sources, &mut commands);
}

fn refresh(mut views: Query<(&mut View, &mut Picker)>, sources: Sources) {
    for (mut view, mut picker) in &mut views {
        let mut next = Picker::new("Team");
        next.agent = picker.agent;
        next.selected = picker.selected;
        view.render(&sources, &mut next);
        picker.set_if_neq(next);
    }
}
