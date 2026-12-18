//! The agents overview: every agent of every attached session, one row
//! each, grouped by session and nested under the agent that spawned it.
//!
//! It is a pure projection of the latest states and this window's drafts,
//! so it updates whenever a state arrives and never needs history.

use std::collections::BTreeSet;

use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use rig_session_protocol::{Agent, Block, CallStatus, Item, Role, State};

use super::draft::Recipient;
use super::link::SessionId;
use super::{Client, Slot, project};

/// What one overview line stands for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Row {
    /// A session's header.
    Session(SessionId),
    /// An agent, `depth` levels below a root agent.
    Agent {
        /// Where it runs.
        to: Recipient,
        /// How deep in the spawn tree.
        depth: usize,
    },
    /// Agents the owner left out of its state.
    Omitted(SessionId),
}

impl Row {
    /// The agent the row shows, if it shows one.
    pub fn recipient(&self) -> Option<&Recipient> {
        match self {
            Self::Agent { to, .. } => Some(to),
            _ => None,
        }
    }

    /// The session the row belongs to.
    pub fn session(&self) -> &str {
        match self {
            Self::Session(s) | Self::Omitted(s) => s,
            Self::Agent { to, .. } => &to.session,
        }
    }
}

/// The rows, in display order: sessions in attach order; within one, root
/// agents in the owner's order (main first), each followed depth-first by
/// the agents it spawned. An agent whose parent is not shown is a root.
pub fn rows(client: &Client) -> Vec<Row> {
    let mut out = Vec::new();
    for slot in client.slots() {
        let session = slot.info.id.clone();
        out.push(Row::Session(session.clone()));
        let Some(state) = &slot.state else {
            continue;
        };
        let ids: BTreeSet<&str> = state.agents.iter().map(|a| a.id.as_str()).collect();
        let mut seen = BTreeSet::new();
        for root in state.agents.iter().filter(|a| {
            a.parent
                .as_deref()
                .is_none_or(|p| !ids.contains(p) || p == a.id)
        }) {
            walk(state, root, 0, &session, &mut seen, &mut out);
        }
        // Agents only reachable through a parent cycle are still listed.
        for agent in &state.agents {
            walk(state, agent, 0, &session, &mut seen, &mut out);
        }
        if state.agents_omitted > 0 {
            out.push(Row::Omitted(session));
        }
    }
    out
}

fn walk<'a>(
    state: &'a State,
    agent: &'a Agent,
    depth: usize,
    session: &str,
    seen: &mut BTreeSet<&'a str>,
    out: &mut Vec<Row>,
) {
    if !seen.insert(agent.id.as_str()) {
        return;
    }
    out.push(Row::Agent {
        to: Recipient {
            session: session.to_owned(),
            agent: agent.id.clone(),
        },
        depth,
    });
    for child in state
        .agents
        .iter()
        .filter(|a| a.parent.as_deref() == Some(agent.id.as_str()))
    {
        walk(state, child, depth + 1, session, seen, out);
    }
}

/// The row for `to`'s agent, if shown.
pub fn row_of(rows: &[Row], to: &Recipient) -> Option<usize> {
    rows.iter().position(|r| r.recipient() == Some(to))
}

/// The overview's lines, one per [`rows`] entry, at `now_ms`.
pub fn lines(client: &Client, now_ms: u64) -> Vec<Line<'static>> {
    let rows = rows(client);
    if rows.is_empty() {
        return vec![Line::styled(
            "No sessions. `:new [path]` starts one; `:connect <host>` attaches a host.",
            dim(),
        )];
    }
    rows.iter()
        .map(|row| match row {
            Row::Session(id) => client
                .slot(id)
                .map_or_else(|| Line::from(id.clone()), |s| session_line(client, s)),
            Row::Agent { to, depth } => client
                .slot(&to.session)
                .and_then(|s| Some((s, s.agent(&to.agent)?)))
                .map_or_else(
                    || Line::from(to.agent.clone()),
                    |(slot, agent)| agent_line(client, slot, agent, *depth, now_ms),
                ),
            Row::Omitted(id) => {
                let n = client
                    .slot(id)
                    .and_then(|s| s.state.as_ref())
                    .map_or(0, |s| s.agents_omitted);
                Line::styled(
                    format!("    (+{n} more agents not sent by the owner)"),
                    dim(),
                )
            }
        })
        .collect()
}

fn dim() -> Style {
    Style::default().fg(Color::DarkGray)
}

fn session_line(client: &Client, slot: &Slot) -> Line<'static> {
    let active = client.active().is_some_and(|a| a.info.id == slot.info.id);
    let route = match (slot.is_remote(), slot.relayed) {
        (false, _) => String::new(),
        (true, Some(true)) => " · iroh relay".to_owned(),
        (true, Some(false)) => " · iroh direct".to_owned(),
        (true, None) => " · iroh ?".to_owned(),
    };
    let status = match &slot.stale {
        Some(why) => format!("stale: {why}"),
        None => project::status_word(slot).to_owned(),
    };
    let status_style = match (&slot.stale, project::status_word(slot)) {
        (Some(_), _) => Style::default().fg(Color::Red),
        (None, "working") => Style::default().fg(Color::Yellow),
        _ => Style::default().fg(Color::Green),
    };
    let agents = slot.state.as_ref().map_or(0, |s| s.agents.len());
    let busy = slot
        .state
        .as_ref()
        .map_or(0, |s| s.agents.iter().filter(|a| a.working).count());
    Line::from(vec![
        Span::styled(
            format!("{}{}", if active { "* " } else { "  " }, slot.info.label),
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(" · ", dim()),
        Span::styled(format!("{status} {busy}/{agents}"), status_style),
        Span::styled(
            format!(
                " · {}{route} · {}",
                slot.info.host,
                slot.info.project.display()
            ),
            dim(),
        ),
    ])
}

fn agent_line(
    client: &Client,
    slot: &Slot,
    agent: &Agent,
    depth: usize,
    now_ms: u64,
) -> Line<'static> {
    let indent = if depth == 0 {
        "  ".to_owned()
    } else {
        format!("{}└ ", "  ".repeat(depth))
    };
    let (mark, mark_style) = if agent.working {
        ("●", Style::default().fg(Color::Yellow))
    } else {
        ("○", dim())
    };
    let mut spans = vec![
        Span::raw(indent),
        Span::styled(format!("{mark} "), mark_style),
        Span::styled(
            agent.name.clone(),
            Style::default().add_modifier(Modifier::BOLD),
        ),
    ];
    let asks = slot.state.as_ref().is_some_and(|s| {
        s.pickers.iter().any(|p| match &p.agent {
            Some(id) => *id == agent.id,
            None => agent.main,
        })
    });
    if asks {
        spans.push(Span::styled(
            " ?question",
            Style::default().fg(Color::Black).bg(Color::Yellow),
        ));
    }
    let to = Recipient {
        session: slot.info.id.clone(),
        agent: agent.id.clone(),
    };
    if client
        .drafts
        .iter()
        .any(|d| d.recipient == to && !d.text.trim().is_empty())
    {
        spans.push(Span::styled(" draft", Style::default().fg(Color::Magenta)));
    }
    if !agent.queued.is_empty() {
        spans.push(Span::styled(
            format!(" +{} queued", agent.queued.len()),
            dim(),
        ));
    }
    let state = if agent.working {
        let since = agent
            .items
            .last()
            .map(|i| i.made)
            .filter(|m| *m > 0)
            .map(|m| format!(" {}", elapsed(now_ms.saturating_sub(m))))
            .unwrap_or_default();
        Span::styled(
            format!("  working{since}"),
            Style::default().fg(Color::Yellow),
        )
    } else {
        Span::styled("  idle", dim())
    };
    spans.push(state);
    let (now, style) = doing(agent);
    if !now.is_empty() {
        spans.push(Span::raw("  "));
        spans.push(Span::styled(now, style));
    }
    // Last: the model is the least urgent and longest, so narrow panes clip it first.
    if let Some(model) = &agent.model {
        spans.push(Span::styled(format!("  · {model}"), dim()));
    }
    Line::from(spans)
}

/// A short duration: `42s`, `3m05s`, `2h10m`.
pub fn elapsed(ms: u64) -> String {
    let s = ms / 1000;
    match s {
        0..60 => format!("{s}s"),
        60..3600 => format!("{}m{:02}s", s / 60, s % 60),
        _ => format!("{}h{:02}m", s / 3600, (s / 60) % 60),
    }
}

const DOING_CHARS: usize = 100;

/// What the agent is doing now, in one line, with its style: the running
/// tool call (name, target, progress), else the call or text streaming,
/// else the newest transcript item's last block.
pub fn doing(agent: &Agent) -> (String, Style) {
    let (text, style) = doing_full(agent);
    (one_line(&text, DOING_CHARS), style)
}

fn doing_full(agent: &Agent) -> (String, Style) {
    if let Some(live) = &agent.live {
        // A running call's block is in the reply in flight or, once
        // committed, in the newest items.
        let call_args = |id: &str| {
            let committed = agent.items.iter().rev().flat_map(|i| &i.blocks);
            live.blocks.iter().chain(committed).find_map(|b| match b {
                Block::ToolCall {
                    id: i, arguments, ..
                } if i == id => Some(arguments.as_str()),
                _ => None,
            })
        };
        if let Some(call) = live
            .calls
            .iter()
            .rev()
            .find(|c| c.status == CallStatus::Running)
            .or_else(|| live.calls.last())
        {
            let target = call_args(&call.id).map(summarize_args).unwrap_or_default();
            let progress = call
                .progress
                .as_deref()
                .map(|p| format!(" · {}", last_line(p)))
                .unwrap_or_default();
            return (
                format!(
                    "{} {} {target}{progress}",
                    status_mark(call.status),
                    call.name
                ),
                status_style(call.status),
            );
        }
        if let Some(block) = live.blocks.last() {
            return block_summary(block, Role::Assistant);
        }
        return ("thinking…".to_owned(), dim());
    }
    agent
        .items
        .last()
        .map_or_else(|| (String::new(), dim()), item_summary)
}

fn item_summary(item: &Item) -> (String, Style) {
    let Some(block) = item.blocks.last() else {
        return (String::new(), dim());
    };
    let (text, style) = block_summary(block, item.role);
    let who = match (item.role, &item.author) {
        (_, Some(author)) => format!("{author}: "),
        (Role::User, None) => "you: ".to_owned(),
        _ => String::new(),
    };
    let stopped = if item.stopped { " (stopped)" } else { "" };
    (format!("{who}{text}{stopped}"), style)
}

fn block_summary(block: &Block, role: Role) -> (String, Style) {
    match block {
        Block::Text { text } => (
            last_line(text).to_owned(),
            if role == Role::User {
                Style::default().fg(Color::Cyan)
            } else {
                Style::default()
            },
        ),
        Block::Reasoning { text } => (
            format!("thinking: {}", last_line(text)),
            dim().add_modifier(Modifier::ITALIC),
        ),
        Block::ToolCall {
            name,
            arguments,
            status,
            ..
        } => (
            format!(
                "{} {name} {}",
                status_mark(*status),
                summarize_args(arguments)
            ),
            status_style(*status),
        ),
        Block::File { label, .. } => (format!("[file {label}]"), dim()),
        Block::Media { kind } => (format!("[{kind}]"), dim()),
    }
}

/// A call's status as one mark.
pub fn status_mark(status: CallStatus) -> &'static str {
    match status {
        CallStatus::Streaming | CallStatus::Waiting => "…",
        CallStatus::Running => "»",
        CallStatus::Done => "✓",
        CallStatus::Failed => "✗",
    }
}

/// A call's status as a word.
pub fn status_word(status: CallStatus) -> &'static str {
    match status {
        CallStatus::Streaming => "writing",
        CallStatus::Waiting => "waiting",
        CallStatus::Running => "running",
        CallStatus::Done => "ok",
        CallStatus::Failed => "failed",
    }
}

/// A call's status colour.
pub fn status_style(status: CallStatus) -> Style {
    match status {
        CallStatus::Streaming | CallStatus::Waiting => dim(),
        CallStatus::Running => Style::default().fg(Color::Yellow),
        CallStatus::Done => Style::default().fg(Color::Green),
        CallStatus::Failed => Style::default().fg(Color::Red),
    }
}

/// The part of a call's JSON arguments a person looks for: its command,
/// path, pattern or similar; else the compact JSON. Cut JSON (arguments
/// may be truncated or still streaming) falls back to the raw text.
pub fn summarize_args(arguments: &str) -> String {
    const KEYS: &[&str] = &[
        "command",
        "cmd",
        "path",
        "file_path",
        "file",
        "pattern",
        "query",
        "url",
        "agent",
        "name",
        "description",
        "prompt",
        "text",
    ];
    let raw = || one_line(arguments.trim(), 120);
    let Ok(value) = serde_json::from_str::<serde_json::Value>(arguments) else {
        return raw();
    };
    let Some(map) = value.as_object() else {
        return raw();
    };
    if map.is_empty() {
        return String::new();
    }
    let picked: Vec<String> = KEYS
        .iter()
        .filter_map(|k| map.get(*k))
        .filter_map(|v| match v {
            serde_json::Value::String(s) => Some(s.clone()),
            serde_json::Value::Array(items) => Some(
                items
                    .iter()
                    .map(|i| i.as_str().map_or_else(|| i.to_string(), str::to_owned))
                    .collect::<Vec<_>>()
                    .join(" "),
            ),
            _ => None,
        })
        .take(2)
        .collect();
    if picked.is_empty() {
        return one_line(&value.to_string(), 120);
    }
    one_line(&picked.join(" · "), 120)
}

fn last_line(text: &str) -> &str {
    text.lines()
        .rev()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("")
}

/// `text` on one line, at most `max` characters, `…` where it was cut.
pub fn one_line(text: &str, max: usize) -> String {
    let flat: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() <= max {
        return flat;
    }
    let mut cut: String = flat.chars().take(max.saturating_sub(1)).collect();
    cut.push('…');
    cut
}
