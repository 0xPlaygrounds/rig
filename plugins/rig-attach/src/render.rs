//! The owner's visible state as terminal rows, wrapped here so scrolling
//! counts real rows.

use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use rig_native_client::Outcome;
use rig_session_protocol::{Agent, Block, CallStatus, Item, Level, Picker, Role, State};

use crate::draft::wrap;
use crate::model::{Client, Link};

const OUTPUT_ROWS: usize = 4;

fn dim() -> Style {
    Style::default().add_modifier(Modifier::DIM)
}

fn push(rows: &mut Vec<Line<'static>>, text: &str, width: usize, indent: &str, style: Style) {
    let inner = width.saturating_sub(indent.chars().count()).max(1);
    for line in text.lines() {
        for row in wrap(line, inner) {
            rows.push(Line::from(vec![
                Span::raw(indent.to_owned()),
                Span::styled(row, style),
            ]));
        }
    }
}

fn status(s: CallStatus) -> (&'static str, Color) {
    match s {
        CallStatus::Streaming => ("…", Color::Yellow),
        CallStatus::Waiting => ("waiting", Color::Yellow),
        CallStatus::Running => ("running", Color::Yellow),
        CallStatus::Done => ("done", Color::Green),
        CallStatus::Failed => ("failed", Color::Red),
    }
}

fn one_line(text: &str, max: usize) -> String {
    let flat: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() > max {
        let cut: String = flat.chars().take(max).collect();
        format!("{cut}…")
    } else {
        flat
    }
}

fn blocks(rows: &mut Vec<Line<'static>>, blocks: &[Block], width: usize, live: bool) {
    let base = if live { dim() } else { Style::default() };
    for block in blocks {
        match block {
            Block::Text { text } => push(rows, text, width, "  ", base),
            Block::Reasoning { text } => {
                push(
                    rows,
                    text,
                    width,
                    "  ┊ ",
                    dim().add_modifier(Modifier::ITALIC),
                );
            }
            Block::ToolCall {
                name,
                arguments,
                status: s,
                output,
                ..
            } => {
                let (label, color) = status(*s);
                rows.push(Line::from(vec![
                    Span::raw("  ⚙ "),
                    Span::styled(name.clone(), Style::default().add_modifier(Modifier::BOLD)),
                    Span::styled(format!(" {}", one_line(arguments, 60)), dim()),
                    Span::styled(format!(" · {label}"), Style::default().fg(color)),
                ]));
                if let Some(out) = output {
                    let head: Vec<&str> = out.lines().take(OUTPUT_ROWS).collect();
                    push(rows, &head.join("\n"), width, "    │ ", dim());
                    let more = out.lines().count().saturating_sub(OUTPUT_ROWS);
                    if more > 0 {
                        rows.push(Line::styled(format!("    │ … {more} more lines"), dim()));
                    }
                }
            }
            Block::File { label, .. } => rows.push(Line::raw(format!("  📎 {label}"))),
            Block::Media { kind } => rows.push(Line::styled(format!("  [{kind}]"), dim())),
        }
    }
}

fn header(item: &Item, agent: &Agent) -> Line<'static> {
    let (who, color) = match item.role {
        Role::User => ("you".to_owned(), Color::Cyan),
        Role::Assistant => (agent.name.clone(), Color::Magenta),
        Role::Other => (
            item.author.clone().unwrap_or_else(|| "other".into()),
            Color::Blue,
        ),
    };
    let mut spans = vec![Span::styled(
        who,
        Style::default().fg(color).add_modifier(Modifier::BOLD),
    )];
    if item.stopped {
        spans.push(Span::styled(" (stopped)", Style::default().fg(Color::Red)));
    }
    Line::from(spans)
}

/// The viewed agent's transcript, live tail and queue, wrapped to `width`.
pub fn transcript(agent: &Agent, width: usize) -> Vec<Line<'static>> {
    let mut rows = Vec::new();
    if agent.earlier > 0 {
        rows.push(Line::styled(
            format!("… {} earlier items", agent.earlier),
            dim(),
        ));
    }
    for item in &agent.items {
        rows.push(header(item, agent));
        blocks(&mut rows, &item.blocks, width, false);
        rows.push(Line::raw(""));
    }
    if let Some(live) = &agent.live {
        rows.push(Line::from(vec![
            Span::styled(agent.name.clone(), Style::default().fg(Color::Magenta)),
            Span::styled(" ▍ live", dim()),
        ]));
        if live.truncated {
            rows.push(Line::styled("  …", dim()));
        }
        blocks(&mut rows, &live.blocks, width, true);
        for call in &live.calls {
            let (label, color) = status(call.status);
            let progress = call.progress.as_deref().unwrap_or_default();
            rows.push(Line::from(vec![
                Span::raw(format!("  ⚙ {} ", call.name)),
                Span::styled(label, Style::default().fg(color)),
                Span::styled(format!(" {progress}"), dim()),
            ]));
        }
    }
    for q in &agent.queued {
        push(
            &mut rows,
            &format!("queued: {}", q.text),
            width,
            "  ",
            dim(),
        );
    }
    rows
}

/// The open picker as numbered rows.
pub fn picker(p: &Picker, width: usize) -> Vec<Line<'static>> {
    let mut rows = vec![Line::styled(
        format!(
            "{} — :pick N{} · :close",
            p.title,
            if p.free_text { " [TEXT]" } else { "" }
        ),
        Style::default().add_modifier(Modifier::BOLD),
    )];
    if !p.body.is_empty() {
        push(&mut rows, &p.body, width, " ", dim());
    }
    if p.truncated {
        rows.push(Line::styled(" too large to show", dim()));
        return rows;
    }
    for (i, item) in p.items.iter().enumerate() {
        let mark = if i == p.selected { "›" } else { " " };
        let tick = if p.multiple {
            if item.checked { "[x] " } else { "[ ] " }
        } else {
            ""
        };
        let detail = item
            .detail
            .as_deref()
            .map(|d| format!("  {d}"))
            .unwrap_or_default();
        rows.push(Line::from(vec![
            Span::raw(format!("{mark}{:>3}. {tick}{}", i + 1, item.label)),
            Span::styled(detail, dim()),
        ]));
    }
    rows
}

fn outcome(o: Option<&Outcome>) -> (String, Color) {
    match o {
        None => ("sending".into(), Color::Yellow),
        Some(Outcome::Returned(value)) => (crate::model::returned_text(value), Color::Green),
        Some(Outcome::Refused(why)) => (format!("refused: {why}"), Color::Red),
        Some(Outcome::Failed(why)) => (format!("failed: {why}"), Color::Red),
        Some(Outcome::Unknown) => ("unknown: it may have been carried out".into(), Color::Red),
        Some(o @ (Outcome::Accepted | Outcome::Delivered)) => (o.label().into(), Color::Yellow),
        Some(o) => (o.label().into(), Color::Green),
    }
}

/// Outcomes of this client's requests, then owner notices and local notes.
pub fn messages(client: &Client, state: Option<&State>, width: usize) -> Vec<Line<'static>> {
    let mut rows = Vec::new();
    for t in &client.tracked {
        let (label, color) = outcome(t.outcome.as_ref());
        let short: String = t.id.chars().take(8).collect();
        rows.push(Line::from(vec![
            Span::styled(format!("#{short} "), dim()),
            Span::raw(one_line(&t.what, 40)),
            Span::raw(" → "),
            Span::styled(
                one_line(&label, width.saturating_sub(60).max(20)),
                Style::default().fg(color),
            ),
        ]));
    }
    if let Some(state) = state {
        for n in state.notices.iter().rev().take(3).rev() {
            let color = match n.level {
                Level::Info => Color::Reset,
                Level::Warn => Color::Yellow,
                Level::Error => Color::Red,
            };
            rows.push(Line::styled(
                one_line(&n.text, width.max(10)),
                Style::default().fg(color),
            ));
        }
    }
    for note in &client.notes {
        push(&mut rows, note, width, "", Style::default().fg(Color::Cyan));
    }
    rows
}

/// The one-row status bar.
pub fn status_bar(client: &Client) -> Line<'static> {
    let (link, color) = match &client.link {
        Link::Connecting => ("connecting".to_owned(), Color::Yellow),
        Link::Live => ("live".to_owned(), Color::Green),
        Link::Stale(why) => (format!("reconnecting ({})", one_line(why, 30)), Color::Red),
    };
    let mut spans = vec![
        Span::styled(format!("● {link} "), Style::default().fg(color)),
        Span::raw(client.label.clone()),
    ];
    if let Some(relayed) = client.relayed {
        spans.push(Span::styled(
            if relayed { " · relayed" } else { " · direct" },
            dim(),
        ));
    }
    if let Some(a) = client.viewed() {
        spans.push(Span::raw(format!(" · {}", a.name)));
        if let Some(m) = &a.model {
            spans.push(Span::styled(format!(" ({m})"), dim()));
        }
        spans.push(if a.working {
            Span::styled(" working", Style::default().fg(Color::Yellow))
        } else {
            Span::styled(" idle", dim())
        });
    }
    spans.push(Span::styled(" · :help · Ctrl-D detach", dim()));
    Line::from(spans)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing)]
    use super::*;
    use rig_session_protocol::Live;
    use unicode_width::UnicodeWidthStr;

    fn text(rows: &[Line<'_>]) -> Vec<String> {
        rows.iter()
            .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect())
            .collect()
    }

    #[test]
    fn transcript_rows_fit_and_show_live_tail() {
        let block = |t: &str| Block::Text { text: t.into() };
        let agent = Agent {
            id: "a".into(),
            name: "main".into(),
            parent: None,
            main: true,
            working: true,
            turn: Some("t".into()),
            model: None,
            queued: vec![],
            items: vec![Item {
                id: "i".into(),
                role: Role::User,
                author: None,
                made: 0,
                blocks: vec![block(&"漢字 wide words ".repeat(20))],
                stopped: false,
                truncated: false,
            }],
            earlier: 3,
            live: Some(Live {
                blocks: vec![block("partial reply")],
                calls: vec![],
                truncated: false,
            }),
        };
        let rows = text(&transcript(&agent, 30));
        assert!(rows.iter().all(|r| r.width() <= 30), "{rows:?}");
        assert!(rows[0].contains("3 earlier"));
        assert!(rows.iter().any(|r| r.contains("live")));
        assert!(rows.last().unwrap().contains("partial reply"));
    }
}
