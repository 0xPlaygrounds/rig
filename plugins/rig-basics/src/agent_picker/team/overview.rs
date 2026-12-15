//! A read-only team overlay. The tree is ownership, not the wait graph.

use super::{Lifecycle, Sources};
use crate::activity::{Activity, ActivityStatus};
use rig_ecs::prelude::*;
use rig_harness::prelude::AgentTitle;
use rig_tui::crossterm::event::{Event, KeyCode, KeyEventKind};
use rig_tui::ratatui::{
    layout::{Constraint, Rect},
    style::{Style, Stylize},
    text::Line,
    widgets::{Paragraph, Widget},
};
use rig_tui::{
    InputContext, InputSystems, KeyInput, PanelCanvas, PendingInput, Placement, RequestRedraw,
    Theme, TuiKeys, TuiPanel, TuiSystems,
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

pub(super) fn add(app: &mut App) {
    app.add_systems(
        TuiKeys,
        keys.in_set(InputSystems::Filter)
            .run_if(any_with_component::<Overview>),
    )
    .add_systems(
        PostUpdate,
        refresh
            .in_set(TuiSystems::Prepare)
            .run_if(any_with_component::<Overview>),
    )
    .add_systems(
        PostUpdate,
        draw.in_set(TuiSystems::Draw)
            .run_if(any_with_component::<Overview>),
    );
}

#[derive(Component)]
struct Overview {
    origin: Entity,
    snapshot: Snapshot,
    change: Option<String>,
}

#[derive(Default, PartialEq, Eq)]
struct Snapshot {
    members: BTreeMap<Entity, Member>,
    path: BTreeSet<Entity>,
    waits: Vec<Wait>,
    relations: Vec<String>,
}

#[derive(PartialEq, Eq)]
struct Wait {
    owner: Entity,
    target: Entity,
    text: String,
}

#[derive(PartialEq, Eq)]
struct Member {
    parent: Option<Entity>,
    short: String,
    label: String,
    status: String,
    model: String,
    pending: usize,
    active: bool,
    waiting: bool,
    attention: bool,
}

pub(super) fn open(origin: Entity, commands: &mut Commands) {
    commands.queue(move |world: &mut World| {
        if world.query::<&Overview>().iter(world).next().is_none() {
            let size = Constraint::Percentage(100);
            world.spawn((
                Overview {
                    origin,
                    snapshot: Snapshot::default(),
                    change: None,
                },
                TuiPanel::new(Placement::Over {
                    width: size,
                    height: size,
                }),
            ));
        }
    });
}

fn keys(
    open: Query<Entity, With<Overview>>,
    mut events: ResMut<PendingInput>,
    input: Res<InputContext>,
    mut commands: Commands,
) {
    if input.picking().is_some() || input.answering().is_some() {
        return;
    }
    events.0.retain(|item| match item {
        KeyInput::Event(Event::Key(k)) => {
            if k.code == KeyCode::Esc && k.kind != KeyEventKind::Release {
                for entity in &open {
                    commands.entity(entity).try_despawn();
                }
            }
            false
        }
        KeyInput::Event(Event::Paste(_) | Event::Mouse(_)) => false,
        _ => true,
    });
}

fn clean(text: &str) -> String {
    text.chars().filter(|c| !c.is_control()).collect()
}

fn refresh(
    open: Single<(Entity, &mut Overview)>,
    questions: Query<&rig_tui::PickerInput>,
    mut commands: Commands,
    sources: Sources,
    details: Query<(Option<&AgentTitle>, Option<&Activity>), With<Agent>>,
    mut redraw: MessageWriter<RequestRedraw>,
) {
    let (panel, mut open) = open.into_inner();
    // The answer editor is under this panel, unlike the modal choices above it.
    if questions.iter().any(rig_tui::PickerInput::in_input) {
        commands.entity(panel).try_despawn();
        return;
    }
    let mut next = Snapshot::default();
    // Short IDs are display labels, not unique keys. Resolve collisions before
    // formatting any edges so the tree and the wait path agree.
    let mut counts = BTreeMap::new();
    for agent in &sources.agents {
        *counts.entry(clean(agent.id.short())).or_insert(0usize) += 1;
    }
    for agent in &sources.agents {
        let id = agent.entity;
        let (title, activity) = details.get(id).unwrap_or_default();
        let mut short = clean(agent.id.short());
        if short.is_empty() || counts.get(&short).is_some_and(|count| *count > 1) {
            let full = clean(&agent.id.0);
            short = if full.len() <= 16 && full == agent.id.0 && !full.is_empty() {
                full
            } else {
                format!("@{id}")
            };
        }
        let label = match title {
            Some(title) => format!("{short} · {}", clean(&title.0)),
            None => short.clone(),
        };
        let mut active = agent.busy || matches!(agent.lifecycle, Some(Lifecycle::Working));
        let mut waiting = matches!(agent.lifecycle, Some(Lifecycle::WaitingOn(_)));
        let asking = activity.is_some_and(|a| matches!(a.status, ActivityStatus::Asking(_)));
        let mut attention = asking;
        let status = if asking {
            "question".to_owned()
        } else if waiting {
            "parked".to_owned()
        } else if active {
            if let Some(call) = activity.and_then(|a| a.tools.first()) {
                let prefix = if !call.held_by.is_empty() {
                    "held · "
                } else if call.waiting {
                    "queued · "
                } else {
                    ""
                };
                format!("{prefix}{}", clean(&call.name))
            } else {
                activity
                    .filter(|a| a.is_busy())
                    .map_or_else(|| "working".to_owned(), |a| clean(&a.status.to_string()))
            }
        } else {
            let end = sources
                .conversations
                .get(id)
                .ok()
                .and_then(|(_, c)| c.turns().next_back()?.1.end);
            match end {
                Some(TurnEnd::Failed { .. }) => {
                    attention = true;
                    "failed"
                }
                Some(TurnEnd::Stopped { .. }) => "stopped",
                _ if matches!(agent.lifecycle, Some(Lifecycle::Finished(_))) => "finished",
                _ => "idle",
            }
            .to_owned()
        };
        if asking {
            waiting = true;
        }
        active &= !waiting;
        next.members.insert(
            id,
            Member {
                parent: agent.parent.map(SpawnedBy::parent),
                short,
                label,
                status,
                model: agent.choice.map_or_else(String::new, |m| clean(&m.0)),
                pending: agent.ledger.map_or(0, |l| l.0.len()),
                active,
                waiting,
                attention,
            },
        );
    }
    next.follow(open.origin, &sources);
    let agents: BTreeMap<_, _> = sources
        .agents
        .iter()
        .map(|a| (a.id.0.as_str(), a.entity))
        .collect();
    let mut pending = BTreeSet::new();
    for agent in &sources.agents {
        let from = agent.entity;
        if let Some(Lifecycle::WaitingOn(other)) = agent.lifecycle {
            let text = format!(
                "{} parked · possible resumer {}",
                next.short(from),
                next.short(*other)
            );
            if next.path.contains(&from) {
                next.waits.push(Wait {
                    owner: from,
                    target: *other,
                    text,
                });
            } else {
                next.relations.push(text);
            }
        }
        if let Some(open) = agent.ledger {
            for request in &open.0 {
                let target = agents
                    .get(request.to.0.as_str())
                    .map_or_else(|| "unavailable".to_owned(), |to| next.short(*to));
                pending.insert(format!("{} request pending to {target}", next.short(from)));
            }
        }
    }
    let endpoint = |id| {
        if let Some(member) = next.members.get(&id) {
            return member.short.clone();
        }
        sources
            .entities
            .get(id)
            .ok()
            .flatten()
            .map_or_else(|| id.to_string(), |name| clean(&name.0))
    };
    let mut facts: Vec<_> = sources
        .facts
        .iter()
        .map(|(_, fact)| {
            let outgoing = next.path.contains(&fact.from);
            let incoming = next.path.contains(&fact.to);
            let relation = match fact.relation.as_str() {
                super::TeamFact::DECLARED_INPUT => "declared input from",
                other => other,
            };
            let text = format!(
                "{:?} · {} {} {}",
                fact.evidence,
                endpoint(fact.from),
                clean(relation),
                endpoint(fact.to)
            );
            (!outgoing, !incoming, text)
        })
        .collect();
    facts.sort_unstable();
    let related = facts.partition_point(|(outside, away, _)| !outside || !away);
    let other = facts.split_off(related);
    next.relations
        .splice(0..0, facts.into_iter().map(|(_, _, text)| text));
    next.relations
        .extend(other.into_iter().map(|(_, _, text)| text));
    next.relations.extend(pending);
    if open.snapshot != next {
        open.change = next.change_since(&open.snapshot);
        open.snapshot = next;
        redraw.write(RequestRedraw);
    }
}

impl Snapshot {
    // An open request alone is not evidence of blocking. Follow only unanswered
    // wait effects, including those started by a program outside a model turn.
    fn follow(&mut self, origin: Entity, sources: &Sources) {
        let mut edges: BTreeMap<Entity, Vec<_>> = BTreeMap::new();
        for work in &sources.work {
            if let Some((from, to, joined)) = work.dependency() {
                edges
                    .entry(from)
                    .or_default()
                    .push((to, joined, work.entity));
            }
        }
        for targets in edges.values_mut() {
            targets.sort_unstable_by_key(|&(target, joined, call)| {
                let member = self.members.get(&target);
                (
                    !member.is_some_and(|m| m.attention),
                    !member.is_some_and(|m| m.active),
                    target,
                    joined,
                    call,
                )
            });
        }
        let mut queue = VecDeque::from([origin]);
        while let Some(from) = queue.pop_front() {
            if !self.path.insert(from) {
                continue;
            }
            for (to, joined, call) in edges.remove(&from).unwrap_or_default() {
                self.link(from, to, joined, Some(call));
                queue.push_back(to);
            }
        }
        for (from, targets) in edges {
            for (to, joined, _) in targets {
                self.link(from, to, joined, None);
            }
        }
    }

    fn link(&mut self, from: Entity, to: Entity, joined: bool, primary: Option<Entity>) {
        let target = self.short(to);
        let detail = self.members.get(&to).map_or_else(String::new, |m| {
            let title = m.label.strip_prefix(&m.short).unwrap_or_default();
            format!(" · {}{title}", m.status)
        });
        let Some(member) = self.members.get_mut(&from) else {
            return;
        };
        // A program can join one worker while other calls continue.
        member.waiting = true;
        let kind = if joined { "final report" } else { "message" };
        let text = format!(
            "Call · {} waits for {target} · {kind}{detail}",
            member.short
        );
        if let Some(owner) = primary {
            self.waits.push(Wait {
                owner,
                target: to,
                text,
            });
        } else {
            self.relations.push(text);
        }
    }

    fn change_since(&self, old: &Self) -> Option<String> {
        if old.members.is_empty() {
            return None;
        }
        let mut previous: BTreeMap<_, _> = old.waits.iter().map(|w| (w.owner, w)).collect();
        for wait in &self.waits {
            if previous.remove(&wait.owner) != Some(wait) {
                return Some(wait.text.clone());
            }
        }
        if let Some(wait) = previous.values().next() {
            return Some(format!(
                "Wait for {} no longer shown",
                old.short(wait.target)
            ));
        }
        let mut changed = self
            .members
            .iter()
            .filter(|(id, m)| old.members.get(id) != Some(*m));
        if let Some((_, m)) = changed.next() {
            let others = changed.count();
            let extra = if others == 0 {
                String::new()
            } else {
                format!(" · +{others} other changes")
            };
            Some(format!("{} · {}{extra}", m.short, m.status))
        } else if self.members.len() < old.members.len() {
            Some("participant retired".to_owned())
        } else {
            Some("links changed".to_owned())
        }
    }

    fn short(&self, id: Entity) -> String {
        self.members
            .get(&id)
            .map_or_else(|| "unobserved participant".to_owned(), |m| m.short.clone())
    }

    fn tree(
        &self,
        origin: Entity,
        limit: usize,
        children: &BTreeMap<Option<Entity>, Vec<Entity>>,
    ) -> Vec<Line<'static>> {
        // Keep the origin and live work in the frame before filling spare rows with idle branches.
        let mut ranked: Vec<_> = self.members.iter().collect();
        ranked.sort_by_key(|(id, m)| {
            (
                **id != origin,
                !m.attention,
                !m.active,
                !self.path.contains(id),
                m.active && m.waiting,
                !m.waiting,
            )
        });
        let visible: BTreeSet<_> = ranked.into_iter().take(limit).map(|(&id, _)| id).collect();
        let mut stack = Vec::new();
        let mut rows = Vec::new();
        for &id in &visible {
            if self
                .members
                .get(&id)
                .and_then(|m| m.parent)
                .is_some_and(|p| self.members.contains_key(&p) && !visible.contains(&p))
            {
                stack.push((id, String::new(), true));
            }
        }
        if let Some(roots) = children.get(&None) {
            for &root in roots.iter().rev().filter(|root| visible.contains(root)) {
                stack.push((root, String::new(), true));
            }
        }
        while let Some((id, prefix, last)) = stack.pop() {
            let Some(m) = self.members.get(&id) else {
                continue;
            };
            let mut indent = prefix;
            let branch = if m.parent.is_none() {
                "◆ "
            } else if m
                .parent
                .is_some_and(|parent| !self.members.contains_key(&parent))
            {
                "?↳ "
            } else if indent.is_empty() {
                "…↳ "
            } else if last {
                "└─ "
            } else {
                "├─ "
            };
            let marker = if self.path.contains(&id) { "▸" } else { " " };
            let name = format!("{marker}{indent}{branch}{}", m.short);
            let title = m.label.strip_prefix(&m.short).unwrap_or_default();
            let mut row = Line::from(vec![
                name.bold(),
                m.state().into(),
                format!("{title}  {}", m.model).into(),
            ]);
            if m.attention {
                row = row.reversed();
            }
            rows.push(row);
            if indent.len() < 30 {
                indent.push_str(if last { "   " } else { "│  " });
            }
            if let Some(kids) = children.get(&Some(id)) {
                for (i, &kid) in kids
                    .iter()
                    .rev()
                    .filter(|kid| visible.contains(kid))
                    .enumerate()
                {
                    stack.push((kid, indent.clone(), i == 0));
                }
            }
        }
        rows
    }
}

impl Member {
    fn state(&self) -> String {
        let symbol = if self.attention {
            "!"
        } else if self.waiting {
            "◇"
        } else if self.active {
            "●"
        } else {
            "·"
        };
        let mut state = format!(" {symbol} {}", self.status);
        if self.pending > 0 {
            state.push_str(&format!(" · {} pending", self.pending));
        }
        state
    }
}

/// Each leaf gets a lane. Parents share the first child's lane, so adding
/// a sibling does not move its parent. Fall back to the tree if it won't fit.
fn map(
    canvas: &mut PanelCanvas,
    area: Rect,
    theme: &Theme,
    snap: &Snapshot,
    children: &BTreeMap<Option<Entity>, Vec<Entity>>,
) -> bool {
    let Some(roots) = children.get(&None) else {
        return false;
    };
    let mut stack: Vec<_> = roots.iter().rev().map(|&id| (id, 0u16)).collect();
    let mut places = BTreeMap::new();
    let mut lanes = 0u16;
    let mut columns = 0u16;
    while let Some((id, depth)) = stack.pop() {
        columns = columns.max(depth + 1);
        if columns > area.width / 24 || lanes >= area.height / 4 {
            return false;
        }
        places.insert(id, (depth, lanes));
        if let Some(kids) = children.get(&Some(id)) {
            stack.extend(kids.iter().rev().map(|&kid| (kid, depth + 1)));
        } else {
            lanes += 1;
        }
    }
    if columns < 2 || places.len() != snap.members.len() {
        return false;
    }
    let stride = area.width / columns;
    let top = area.y + (area.height - lanes * 4) / 2;
    let buf = canvas.buffer_mut();
    for (&id, &(depth, lane)) in &places {
        let Some(m) = snap.members.get(&id) else {
            continue;
        };
        let x = area.x + stride * depth;
        let y = top + lane * 4;
        let color = if m.attention {
            theme.call_failed
        } else if m.waiting {
            theme.call_waiting
        } else if m.active {
            theme.call_running
        } else {
            theme.panel_surface
        };
        let width = if depth + 1 == columns {
            area.right() - x
        } else {
            stride - 4
        };
        buf.set_style(Rect::new(x, y, width, 3), Style::new().bg(color));
        for (row, line) in [
            (y, Line::from(format!(" {}", m.label)).bold()),
            (y + 1, Line::from(m.state())),
            (y + 2, Line::from(format!(" {}", m.model))),
        ] {
            let clipped = line.width() > usize::from(width);
            let available = width - u16::from(clipped);
            line.render(Rect::new(x, row, available, 1), buf);
            if clipped {
                buf.set_string(x + available, row, "…", Style::new());
            }
        }
        let Some(kids) = children.get(&Some(id)) else {
            continue;
        };
        let mut prev = y + 1;
        for &kid in kids {
            let Some(&(_, row)) = places.get(&kid) else {
                continue;
            };
            let at = top + row * 4 + 1;
            let wire = match (at == y + 1, Some(&kid) == kids.last()) {
                (true, true) => "───▸",
                (true, false) => "─┬─▸",
                (false, true) => " └─▸",
                (false, false) => " ├─▸",
            };
            for line in prev + 1..at {
                buf.set_string(x + width + 1, line, "│", Style::new());
            }
            buf.set_string(x + width, at, wire, Style::new());
            prev = at;
        }
    }
    true
}

fn draw(mut panels: Query<(&Overview, &mut PanelCanvas)>, theme: Res<Theme>) {
    for (view, mut canvas) in &mut panels {
        let snap = &view.snapshot;
        let count = snap.members.len();
        let running = snap.members.values().filter(|m| m.active).count();
        let waiting = snap.members.values().filter(|m| m.waiting).count();
        let noun = if count == 1 { "agent" } else { "agents" };
        let title = format!(
            "Team overview · Esc to return · {count} {noun} · {running} running · {waiting} with waits"
        );
        let block = theme.raised(title);
        let inner = block.inner(canvas.area());
        let height = usize::from(inner.height);
        let path = snap.waits.len().min(height.saturating_sub(3) / 2);
        let recent = usize::from(view.change.is_some() && height >= 8);
        let links = snap.relations.len().min((height - path - recent) / 3);
        let space = height.saturating_sub(path + recent + links + usize::from(links > 0));
        let mut children: BTreeMap<_, Vec<_>> = BTreeMap::new();
        for (&id, m) in &snap.members {
            children
                .entry(m.parent.filter(|p| snap.members.contains_key(p)))
                .or_default()
                .push(id);
        }
        canvas.render(block);
        let band = Rect {
            height: u16::try_from(path).unwrap_or_default(),
            ..inner
        };
        if path > 0 {
            let lines: Vec<_> = snap
                .waits
                .iter()
                .take(path)
                .enumerate()
                .map(|(i, wait)| {
                    let text = &wait.text;
                    let prefix = if i + 1 == path && path < snap.waits.len() {
                        format!("+{} more · ", snap.waits.len() - path)
                    } else {
                        "▸ ".to_owned()
                    };
                    Line::from(format!("{prefix}{text}"))
                        .bold()
                        .bg(theme.call_waiting)
                })
                .collect();
            Paragraph::new(lines).render(band, canvas.buffer_mut());
        }
        let tree = Rect {
            y: band.bottom(),
            height: u16::try_from(space).unwrap_or_default(),
            ..inner
        };
        let footer = Rect {
            y: tree.bottom(),
            height: inner.bottom() - tree.bottom(),
            ..inner
        };
        if let Some(change) = view.change.as_ref().filter(|_| recent != 0) {
            Line::from(format!("Last update · {change}")).bold().render(
                Rect {
                    y: inner.bottom() - 1,
                    height: 1,
                    ..inner
                },
                canvas.buffer_mut(),
            );
        }
        if !map(&mut canvas, tree, &theme, snap, &children) {
            let mut rows = snap.tree(
                view.origin,
                space.saturating_sub(usize::from(count > space)),
                &children,
            );
            if rows.len() < count {
                rows.push(Line::from(format!("… {} more agents", count - rows.len())));
            }
            Paragraph::new(rows).render(tree, canvas.buffer_mut());
        }
        if links > 0 {
            let mut rows = vec![
                Line::from(format!("Other links · {links} of {}", snap.relations.len())).bold(),
            ];
            rows.extend(snap.relations.iter().take(links).cloned().map(Line::from));
            Paragraph::new(rows).render(footer, canvas.buffer_mut());
        }
    }
}
