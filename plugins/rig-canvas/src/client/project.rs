//! Projects an owner's visible state into lines for a pane.
//!
//! The projection is a pure function of the state, so redrawing never
//! needs history the owner did not send.

use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use rig_session_protocol::{Agent, Block, CallStatus, Item, Role, State};

use super::draft::Draft;
use super::{Client, Slot};

fn dim() -> Style {
    Style::default().fg(Color::DarkGray)
}

fn text_lines<'a>(out: &mut Vec<Line<'a>>, text: &str, style: Style) {
    for line in text.lines() {
        out.push(Line::styled(line.to_owned(), style));
    }
}

fn block_lines<'a>(out: &mut Vec<Line<'a>>, block: &Block, role: Role) {
    match block {
        Block::Text { text } => {
            let style = match role {
                Role::User => Style::default().fg(Color::Cyan),
                Role::Assistant => Style::default(),
                Role::Other => Style::default().fg(Color::Magenta),
            };
            text_lines(out, text, style);
        }
        Block::Reasoning { text } => {
            text_lines(out, text, dim().add_modifier(Modifier::ITALIC));
        }
        Block::ToolCall {
            name,
            arguments,
            status,
            output,
            ..
        } => {
            let mark = match status {
                CallStatus::Streaming | CallStatus::Waiting => "…",
                CallStatus::Running => "▸",
                CallStatus::Done => "✓",
                CallStatus::Failed => "✗",
            };
            let args: String = arguments.chars().take(160).collect();
            out.push(Line::from(vec![
                Span::styled(
                    format!("{mark} {name} "),
                    Style::default().fg(Color::Yellow),
                ),
                Span::styled(args, dim()),
            ]));
            if let Some(output) = output {
                for line in output.lines().take(8) {
                    out.push(Line::styled(format!("  {line}"), dim()));
                }
            }
        }
        Block::File { label, .. } => out.push(Line::styled(format!("[file {label}]"), dim())),
        Block::Media { kind } => out.push(Line::styled(format!("[{kind}]"), dim())),
    }
}

fn item_lines<'a>(out: &mut Vec<Line<'a>>, item: &Item) {
    let who = match (item.role, &item.author) {
        (_, Some(author)) => author.clone(),
        (Role::User, None) => "you".to_owned(),
        (Role::Assistant, None) => "assistant".to_owned(),
        (Role::Other, None) => "other".to_owned(),
    };
    out.push(Line::styled(
        format!("── {who}{}", if item.stopped { " (stopped)" } else { "" }),
        dim(),
    ));
    for block in &item.blocks {
        block_lines(out, block, item.role);
    }
    out.push(Line::default());
}

/// An agent's transcript as lines, oldest first, live tail last.
pub fn agent_lines(agent: &Agent) -> Vec<Line<'static>> {
    let mut out = Vec::new();
    if agent.earlier > 0 {
        out.push(Line::styled(
            format!("({} earlier items on the owner)", agent.earlier),
            dim(),
        ));
    }
    for item in &agent.items {
        item_lines(&mut out, item);
    }
    if let Some(live) = &agent.live {
        out.push(Line::styled("── live", dim()));
        for block in &live.blocks {
            block_lines(&mut out, block, Role::Assistant);
        }
        for call in &live.calls {
            let progress = call.progress.as_deref().unwrap_or("");
            out.push(Line::styled(format!("▸ {} {progress}", call.name), dim()));
        }
    }
    for queued in &agent.queued {
        out.push(Line::styled(format!("queued: {}", queued.text), dim()));
    }
    out
}

/// A draft buffer's lines.
pub fn draft_lines(client: &Client, draft: &Draft) -> Vec<Line<'static>> {
    let to = client
        .slot(&draft.recipient.session)
        .map(|slot| {
            let agent = slot
                .agent(&draft.recipient.agent)
                .map_or(draft.recipient.agent.as_str(), |a| a.name.as_str());
            format!("{agent}@{}", slot.info.label)
        })
        .unwrap_or_else(|| format!("{} (detached)", draft.recipient.session));
    let mut out = vec![Line::styled(
        format!("draft {} → {to} · rev {}", draft.id, draft.revision),
        dim(),
    )];
    text_lines(&mut out, &draft.text, Style::default());
    out
}

/// The session list's lines, the active one marked.
pub fn session_lines(client: &Client) -> Vec<Line<'static>> {
    let active = client.active().map(|slot| slot.info.id.clone());
    client
        .slots()
        .iter()
        .enumerate()
        .map(|(n, slot)| {
            let mark = if Some(&slot.info.id) == active.as_ref() {
                "*"
            } else {
                " "
            };
            Line::from(format!(
                "{mark}{} {} [{}] {} {}",
                n + 1,
                slot.info.label,
                slot.info.host,
                slot.info.project.display(),
                status_word(slot),
            ))
        })
        .collect()
}

/// `live`, `stale`, `working` or `connecting`.
pub fn status_word(slot: &Slot) -> &'static str {
    match (&slot.stale, &slot.state) {
        (Some(_), _) => "stale",
        (None, None) => "connecting",
        (None, Some(state)) if working(state) => "working",
        (None, Some(_)) => "live",
    }
}

fn working(state: &State) -> bool {
    state.agents.iter().any(|agent| agent.working)
}
