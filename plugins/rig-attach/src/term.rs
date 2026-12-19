//! The terminal loop: raw mode on the alternate screen, the owner's state
//! drawn each time it or the draft changes, keys edited locally.

use std::io;
use std::sync::Arc;
use std::time::Duration;

use ratatui::crossterm::event::{
    self, DisableBracketedPaste, EnableBracketedPaste, Event as Term, KeyCode, KeyEvent,
    KeyEventKind, KeyModifiers,
};
use ratatui::crossterm::execute;
use ratatui::layout::{Constraint, Layout, Position};
use ratatui::text::Line;
use ratatui::widgets::Paragraph;
use ratatui::{DefaultTerminal, Frame};
use rig_native_client::{Connection, SessionInfo};

use crate::model::{Action, Client};
use crate::render;

/// How long to wait for a key before looking at the connection again.
const TICK: Duration = Duration::from_millis(50);
const DRAFT_ROWS: usize = 8;

/// Restores the terminal however the loop ends.
struct Restore;

impl Drop for Restore {
    fn drop(&mut self) {
        let _ = execute!(io::stdout(), DisableBracketedPaste);
        ratatui::restore();
    }
}

/// Presents `session` until the user detaches; returns what to print.
pub fn run(session: &SessionInfo) -> io::Result<String> {
    let conn = Connection::connect(&session.id, Arc::new(|| {}))?;
    let mut terminal = ratatui::try_init()?;
    let _restore = Restore;
    execute!(io::stdout(), EnableBracketedPaste)?;
    let mut client = Client::new(session.label.clone());
    let mut dirty = true;
    loop {
        while let Some(ev) = conn.try_recv() {
            client.apply(ev);
            dirty = true;
        }
        if dirty {
            draw(&mut terminal, &mut client)?;
            dirty = false;
        }
        if !event::poll(TICK)? {
            continue;
        }
        dirty = true;
        match event::read()? {
            Term::Paste(text) => client.draft.insert(&text),
            Term::Key(key) if key.kind != KeyEventKind::Release => {
                if let Some(action) = key_action(&mut client, key) {
                    match client.local(action) {
                        Action::Detach => break,
                        Action::Send { op, what } => {
                            let id = conn.send(op);
                            client.sent(id, what);
                            client.scroll = 0;
                        }
                        Action::Note(text) => client.note(text),
                        Action::Nothing => {}
                    }
                }
            }
            _ => {}
        }
    }
    drop(conn);
    Ok(format!(
        "Detached; the session keeps running. Reattach with: rig attach {}",
        session.id
    ))
}

fn key_action(c: &mut Client, key: KeyEvent) -> Option<Action> {
    let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
    let alt = key.modifiers.contains(KeyModifiers::ALT);
    match key.code {
        KeyCode::Enter if alt || key.modifiers.contains(KeyModifiers::SHIFT) => {
            c.draft.insert("\n")
        }
        KeyCode::Char('j') if ctrl => c.draft.insert("\n"),
        KeyCode::Enter => return Some(c.submit()),
        KeyCode::Char('d') if ctrl => {
            if c.draft.is_empty() {
                return Some(Action::Detach);
            }
            c.draft.delete();
        }
        KeyCode::Char('c') if ctrl => {
            if c.draft.is_empty() {
                return Some(Action::Note(
                    "Ctrl-D or :detach leaves (the session keeps running); :stop stops the turn"
                        .into(),
                ));
            }
            c.draft.take();
        }
        KeyCode::Char('a') if ctrl => c.draft.home(),
        KeyCode::Char('e') if ctrl => c.draft.end(),
        KeyCode::Char('u') if ctrl => c.draft.kill_line(),
        KeyCode::Char('w') if ctrl => c.draft.kill_word(),
        KeyCode::Char('l') if ctrl => {}
        KeyCode::Char(ch) if !ctrl => {
            let mut buf = [0; 4];
            c.draft.insert(ch.encode_utf8(&mut buf));
        }
        KeyCode::Backspace => c.draft.backspace(),
        KeyCode::Delete => c.draft.delete(),
        KeyCode::Left => c.draft.left(),
        KeyCode::Right => c.draft.right(),
        KeyCode::Home => c.draft.home(),
        KeyCode::End => c.draft.end(),
        KeyCode::Up => {
            if !c.draft.up() {
                c.scroll += 1;
            }
        }
        KeyCode::Down => {
            if !c.draft.down() {
                c.scroll = c.scroll.saturating_sub(1);
            }
        }
        KeyCode::PageUp => c.scroll += 10,
        KeyCode::PageDown => c.scroll = c.scroll.saturating_sub(10),
        KeyCode::Tab => c.complete(),
        _ => {}
    }
    None
}

fn draw(terminal: &mut DefaultTerminal, client: &mut Client) -> io::Result<()> {
    terminal.draw(|frame| frame_ui(frame, client))?;
    Ok(())
}

fn frame_ui(frame: &mut Frame<'_>, client: &mut Client) {
    let area = frame.area();
    let width = usize::from(area.width);
    let state = client.state.clone();
    let viewed = client.viewed().cloned();
    let picker = crate::model::open_picker(state.as_ref(), viewed.as_ref())
        .map(|p| render::picker(p, width))
        .unwrap_or_default();
    let messages = render::messages(client, state.as_ref(), width);
    let (draft_rows, cursor) = client.draft.layout(width.saturating_sub(2));
    let fit = |n: usize, max: usize| u16::try_from(n.min(max)).unwrap_or(1);
    let draft_height = fit(draft_rows.len().max(1), DRAFT_ROWS);
    let [main, pick, msgs, bar, input] = Layout::vertical([
        Constraint::Min(1),
        Constraint::Length(fit(picker.len(), 10)),
        Constraint::Length(fit(messages.len(), 6)),
        Constraint::Length(1),
        Constraint::Length(draft_height),
    ])
    .areas(area);

    let rows = match &viewed {
        Some(agent) => render::transcript(agent, width),
        None => vec![Line::raw("waiting for the session…")],
    };
    let height = usize::from(main.height);
    let max_scroll = rows.len().saturating_sub(height);
    client.scroll = client.scroll.min(max_scroll);
    let top = max_scroll - client.scroll;
    let visible: Vec<Line<'static>> = rows.into_iter().skip(top).take(height).collect();
    frame.render_widget(Paragraph::new(visible), main);
    frame.render_widget(Paragraph::new(picker), pick);
    let skip = messages.len().saturating_sub(usize::from(msgs.height));
    frame.render_widget(
        Paragraph::new(messages.into_iter().skip(skip).collect::<Vec<_>>()),
        msgs,
    );
    frame.render_widget(Paragraph::new(render::status_bar(client)), bar);

    let first = cursor.0.saturating_sub(DRAFT_ROWS - 1);
    let shown: Vec<Line<'static>> = draft_rows
        .into_iter()
        .enumerate()
        .skip(first)
        .map(|(i, row)| Line::raw(format!("{}{row}", if i == 0 { "› " } else { "  " })))
        .collect();
    frame.render_widget(Paragraph::new(shown), input);
    let col = u16::try_from(cursor.1 + 2).unwrap_or(input.width);
    let row = u16::try_from(cursor.0 - first).unwrap_or(0);
    frame.set_cursor_position(Position::new(
        input.x + col.min(input.width.saturating_sub(1)),
        input.y + row,
    ));
}
