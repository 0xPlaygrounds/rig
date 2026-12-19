//! Projects an owner's visible state into lines for a pane.
//!
//! The projection is a pure function of the state, so redrawing never
//! needs history the owner did not send.

use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use rig_markdown::markdown::{Palette, Plain};
use rig_session_protocol::{Agent, Block, CallStatus, Item, LiveCall, Role, State};

use super::Slot;
use super::draft::Draft;
use super::overview::{status_mark, status_style, status_word as call_word, summarize_args};

fn dim() -> Style {
    Style::default().fg(Color::DarkGray)
}

fn text_lines(out: &mut Vec<Line<'static>>, text: &str, style: Style) {
    for line in text.lines() {
        out.push(Line::styled(line.to_owned(), style));
    }
}

/// A reply's text as Markdown: headings, lists, emphasis, code and tables
/// styled, not yet wrapped (the pane wraps to its width).
fn markdown_lines(out: &mut Vec<Line<'static>>, text: &str) {
    let theme = rig_tui::Theme::default();
    let palette = Palette {
        code: theme.code,
        note: theme.note,
        tip: theme.call_done,
        important: theme.important,
        warning: theme.call_running,
        caution: theme.call_failed,
        plain: theme.plain,
    };
    out.extend(
        rig_markdown::markdown::render(text, &palette, None, &Plain)
            .into_iter()
            .map(|(line, _)| line),
    );
}

/// Output lines shown under a finished call; a failure shows its tail,
/// where errors are.
const OUTPUT_LINES: usize = 6;

fn call_lines(
    out: &mut Vec<Line<'static>>,
    name: &str,
    arguments: &str,
    status: CallStatus,
    output: Option<&str>,
    progress: Option<&str>,
) {
    let style = status_style(status);
    let mut head = vec![
        Span::styled(format!("{} ", status_mark(status)), style),
        Span::styled(
            name.to_owned(),
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        ),
    ];
    let target = summarize_args(arguments);
    if !target.is_empty() {
        head.push(Span::raw(format!("  {target}")));
    }
    head.push(Span::styled(format!("  {}", call_word(status)), style));
    if let Some(progress) = progress.filter(|p| !p.trim().is_empty()) {
        head.push(Span::styled(
            format!(" · {}", super::overview::one_line(progress, 80)),
            dim(),
        ));
    }
    out.push(Line::from(head));
    let Some(output) = output else {
        return;
    };
    let lines: Vec<&str> = output.lines().collect();
    let (shown, skipped_before) = if status == CallStatus::Failed {
        let from = lines.len().saturating_sub(OUTPUT_LINES);
        (lines.get(from..).unwrap_or_default(), from)
    } else {
        (
            lines
                .get(..OUTPUT_LINES.min(lines.len()))
                .unwrap_or_default(),
            0,
        )
    };
    if skipped_before > 0 {
        out.push(Line::styled(format!("  │ … {skipped_before} lines"), dim()));
    }
    let body = if status == CallStatus::Failed {
        Style::default().fg(Color::LightRed)
    } else {
        dim()
    };
    for line in shown {
        out.push(Line::styled(format!("  │ {line}"), body));
    }
    let after = lines.len().saturating_sub(skipped_before + shown.len());
    if after > 0 {
        out.push(Line::styled(format!("  │ … {after} more lines"), dim()));
    }
}

fn block_lines(out: &mut Vec<Line<'static>>, block: &Block, role: Role, calls: &[LiveCall]) {
    match block {
        Block::Text { text } => match role {
            Role::Assistant => markdown_lines(out, text),
            Role::User => text_lines(out, text, Style::default().fg(Color::Cyan)),
            Role::Other => text_lines(out, text, Style::default().fg(Color::Magenta)),
        },
        Block::Reasoning { text } => {
            text_lines(out, text, dim().add_modifier(Modifier::ITALIC));
        }
        Block::ToolCall {
            id,
            name,
            arguments,
            status,
            output,
        } => {
            // A running call's live status and progress replace the block's.
            let live = calls.iter().find(|c| &c.id == id);
            call_lines(
                out,
                name,
                arguments,
                live.map_or(*status, |c| c.status),
                output.as_deref(),
                live.and_then(|c| c.progress.as_deref()),
            );
        }
        Block::File { label, .. } => out.push(Line::styled(format!("[file {label}]"), dim())),
        Block::Media { kind } => out.push(Line::styled(format!("[{kind}]"), dim())),
    }
}

fn item_lines(out: &mut Vec<Line<'static>>, item: &Item, calls: &[LiveCall]) {
    let who = match (item.role, &item.author) {
        (_, Some(author)) => author.clone(),
        (Role::User, None) => "you".to_owned(),
        (Role::Assistant, None) => "assistant".to_owned(),
        (Role::Other, None) => "other".to_owned(),
    };
    let style = match item.role {
        Role::User => Style::default().fg(Color::Cyan),
        _ => dim(),
    };
    out.push(Line::styled(
        format!("── {who}{}", if item.stopped { " (stopped)" } else { "" }),
        style,
    ));
    for block in &item.blocks {
        block_lines(out, block, item.role, calls);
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
    // A committed call that still runs shows its live status in place.
    let calls = agent.live.as_ref().map_or(&[][..], |l| l.calls.as_slice());
    for item in &agent.items {
        item_lines(&mut out, item, calls);
    }
    if let Some(live) = &agent.live {
        out.push(Line::styled(
            "── working",
            Style::default().fg(Color::Yellow),
        ));
        if live.truncated {
            out.push(Line::styled("…", dim()));
        }
        for block in &live.blocks {
            block_lines(&mut out, block, Role::Assistant, &live.calls);
        }
        // Calls whose block the owner did not send still show, once.
        for call in &live.calls {
            let shown = live
                .blocks
                .iter()
                .chain(agent.items.iter().flat_map(|i| &i.blocks))
                .any(|b| matches!(b, Block::ToolCall { id, .. } if *id == call.id));
            if !shown {
                call_lines(
                    &mut out,
                    &call.name,
                    "",
                    call.status,
                    None,
                    call.progress.as_deref(),
                );
            }
        }
        if live.blocks.is_empty() && live.calls.is_empty() {
            out.push(Line::styled("thinking…", dim()));
        }
    }
    for queued in &agent.queued {
        out.push(Line::styled(format!("queued: {}", queued.text), dim()));
    }
    out
}

/// A draft buffer's lines.
pub fn draft_lines(client: &super::Client, draft: &Draft) -> Vec<Line<'static>> {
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
