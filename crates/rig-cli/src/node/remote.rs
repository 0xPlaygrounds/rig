//! A paired conversation view. Only typed operations cross the link, never PTY bytes.
use super::{ensure, held, request};
use crossterm::{
    event::{
        self, DisableBracketedPaste, EnableBracketedPaste, Event, KeyCode, KeyEventKind,
        KeyModifiers,
    },
    execute,
    terminal::{self, EnterAlternateScreen, LeaveAlternateScreen},
};
use ratatui::{
    Terminal, backend::CrosstermBackend, layout::Rect, style::Stylize, widgets::Paragraph,
};
use rig_harness_protocol::launch::Launch;
use rig_nodes::{Op, Origin, Reader, Reject, Reply, Target};
use serde_json::json;
use std::{error::Error, io, sync::mpsc, time::Duration};
use unicode_width::UnicodeWidthChar;
use uuid::Uuid;

pub(super) fn call(launch: &Launch, target: &Target, op: Op) -> io::Result<Reply> {
    let (_, value) = request(
        &launch.home(),
        json!({"call":{
            "node":target.node,"session":target.session,"agent":target.agent,"op":op
        }}),
    )?;
    Ok(serde_json::from_value(value)?)
}

fn peers(launch: &Launch) -> io::Result<Vec<(String, String)>> {
    let (_, status) = request(&launch.home(), json!({"status":true}))?;
    let list = status
        .get("peers")
        .ok_or_else(|| io::Error::other("no pairing list"))?;
    Ok(serde_json::from_value(list.clone())?)
}

pub(super) fn machine_target(launch: &Launch, machine: &str) -> io::Result<Target> {
    let (node, _) = peers(launch)?
        .into_iter()
        .find(|(_, name)| name == machine)
        .ok_or_else(|| io::Error::other("no such paired machine; see rig node status"))?;
    Ok(Target {
        node,
        session: String::new(),
        agent: String::new(),
    })
}

pub(super) fn attach(
    launch: &Launch,
    machine: &str,
    args: &[&str],
) -> Result<std::process::ExitCode, Box<dyn Error>> {
    if !launch.terminal {
        return Err("attach at a terminal".into());
    }
    ensure(launch)?;
    let mut target = machine_target(launch, machine)?;
    let Reply::Sessions(rows) = call(launch, &target, Op::Sessions)? else {
        return Err("cannot list paired sessions".into());
    };
    let session = held::select(&rows, args.first().copied())?;
    target.session = session.id.clone();
    let agent = match args.get(1) {
        Some(id) => session.agents.iter().find(|a| a.agent == *id),
        None => session.agents.first(),
    }
    .ok_or("no such live agent")?;
    target.agent = agent.agent.clone();
    let title = clean(&format!(
        "{machine} / {} / {}  {}",
        session.id, agent.agent, agent.title
    ));
    let incarnation = session.incarnation.clone();
    let launch = launch.clone();
    let (send, requests) = mpsc::sync_channel::<Op>(1);
    let (results, receive) = mpsc::sync_channel(1);
    std::thread::spawn(move || {
        let mut reader = Reader::new(target);
        loop {
            let asked = reader.next();
            let scoped = |op| Op::Attached {
                incarnation: incarnation.clone(),
                op: Box::new(op),
            };
            let update = match call(&launch, &asked.target, scoped(asked.op.clone())) {
                Ok(Reply::Rejected(Reject::Stale | Reject::Denied | Reject::Invalid)) => break,
                Ok(reply) if !matches!(reply, Reply::Rejected(_)) => {
                    if reader.take(&asked, reply).is_none() {
                        break;
                    }
                    Update::View(reader.clone())
                }
                _ if peers(&launch)
                    .is_ok_and(|known| !known.iter().any(|(id, _)| id == &asked.target.node)) =>
                {
                    break;
                }
                _ => Update::Offline,
            };
            let connected = matches!(update, Update::View(_));
            if results.send(update).is_err() {
                break;
            }
            let op = match requests.recv_timeout(Duration::from_millis(500)) {
                Ok(op) => op,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(_) => break,
            };
            let answer = if connected {
                call(&launch, &asked.target, scoped(op))
            } else {
                Ok(Reply::Rejected(Reject::Busy))
            };
            if results.send(Update::Answer(answer)).is_err() {
                break;
            }
        }
    });
    screen(title, send, receive)?;
    Ok(std::process::ExitCode::SUCCESS)
}

enum Update {
    View(Reader),
    Offline,
    Answer(io::Result<Reply>),
}

struct Screen;
impl Drop for Screen {
    fn drop(&mut self) {
        let _ = execute!(
            io::stdout(),
            DisableBracketedPaste,
            LeaveAlternateScreen,
            crossterm::cursor::Show
        );
        let _ = terminal::disable_raw_mode();
    }
}

fn clean(text: &str) -> String {
    text.chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect()
}

fn screen(
    title: String,
    send: mpsc::SyncSender<Op>,
    receive: mpsc::Receiver<Update>,
) -> io::Result<()> {
    terminal::enable_raw_mode()?;
    let _screen = Screen;
    execute!(io::stdout(), EnterAlternateScreen, EnableBracketedPaste)?;
    let mut term = Terminal::new(CrosstermBackend::new(io::stdout()))?;
    let mut view = None;
    let mut online = false;
    let mut draft = String::new();
    let mut notice = String::from("Connected");
    let mut pending = false;
    let mut offset = 0usize;
    let mut redraw = true;
    loop {
        loop {
            match receive.try_recv() {
                Ok(Update::View(reader)) => {
                    online = true;
                    view = Some(reader);
                }
                Ok(Update::Offline) => online = false,
                Ok(Update::Answer(answer)) => {
                    pending = false;
                    notice = match answer {
                        Ok(Reply::Accepted { .. }) => {
                            draft.clear();
                            offset = 0;
                            "Saved".into()
                        }
                        Ok(Reply::Rejected(why)) if why != Reject::Uncertain => {
                            format!("Rejected: {why:?}")
                        }
                        _ => {
                            draft.clear();
                            "Delivery unknown. Check the conversation; nothing will be resent."
                                .into()
                        }
                    };
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(_) => {
                    return Err(io::Error::other(
                        "remote session changed or access ended; attach again",
                    ));
                }
            }
            redraw = true;
        }
        if redraw {
            let state = if !online {
                "Disconnected. Reconnecting; input not sent."
            } else if pending {
                "Waiting for receipt"
            } else {
                &notice
            };
            term.draw(|frame| {
                draw(frame, &title, view.as_ref(), &mut offset, state, &draft);
            })?;
            redraw = false;
        }
        if !event::poll(Duration::from_millis(75))? {
            continue;
        }
        redraw = true;
        let key = match event::read()? {
            Event::Key(key) if key.kind != KeyEventKind::Release => key,
            Event::Paste(text) if !pending => {
                draft.extend(
                    clean(&text)
                        .chars()
                        .take(12000usize.saturating_sub(draft.len())),
                );
                continue;
            }
            _ => continue,
        };
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let op = match key.code {
            KeyCode::Esc => return Ok(()),
            KeyCode::Char('c' | 'd') if ctrl => return Ok(()),
            KeyCode::PageUp => {
                offset = offset.saturating_add(10);
                continue;
            }
            KeyCode::PageDown => {
                offset = offset.saturating_sub(10);
                continue;
            }
            _ if pending => continue,
            KeyCode::Char('x') if ctrl && draft.is_empty() => {
                let Some(turn) = view.as_ref().and_then(Reader::turn) else {
                    notice = "No active turn".into();
                    continue;
                };
                Op::Cancel {
                    id: Uuid::new_v4().to_string(),
                    turn,
                }
            }
            KeyCode::Char(c) if !ctrl && !c.is_control() && draft.len() < 12000 => {
                draft.push(c);
                continue;
            }
            KeyCode::Backspace => {
                draft.pop();
                continue;
            }
            KeyCode::Enter | KeyCode::Tab if !draft.trim().is_empty() => Op::Submit {
                attached: Vec::new(),
                continues: None,
                id: Uuid::new_v4().to_string(),
                text: draft.clone(),
                from: Origin::Person,
                queue: key.code == KeyCode::Tab,
            },
            _ => continue,
        };
        if online {
            send.try_send(op).map_err(io::Error::other)?;
            pending = true;
        }
    }
}

fn draw(
    frame: &mut ratatui::Frame<'_>,
    title: &str,
    view: Option<&Reader>,
    offset: &mut usize,
    state: &str,
    draft: &str,
) {
    let area = frame.area();
    let (width, height) = (area.width, area.height);
    if height < 5 || width < 4 {
        return;
    }
    let line = |y| Rect::new(0, y, width, 1);
    frame.render_widget(Paragraph::new(title).cyan(), line(0));
    let mut lines = Vec::new();
    if let Some(reader) = view {
        for row in reader.rows() {
            let label = row.call.as_ref().map_or_else(
                || row.by.clone().unwrap_or_else(|| format!("{:?}", row.kind)),
                |c| format!("{} {:?}", clean(&c.tool), c.status),
            );
            for text in format!("{label}: {}", row.text).lines() {
                let mut part = String::new();
                let mut columns = 0;
                for c in clean(text).chars() {
                    let cells = c.width().unwrap_or(0);
                    if columns + cells > usize::from(width) {
                        lines.push(std::mem::take(&mut part));
                        columns = 0;
                    }
                    columns += cells;
                    part.push(c);
                }
                lines.push(part);
            }
        }
    }
    let rows = usize::from(height - 4);
    *offset = (*offset).min(lines.len().saturating_sub(rows));
    let start = lines.len().saturating_sub(rows + *offset);
    for (y, text) in (1..height - 3).zip(lines.iter().skip(start)) {
        frame.render_widget(Paragraph::new(text.as_str()), line(y));
    }
    frame.render_widget(Paragraph::new(state).yellow(), line(height - 3));
    let help = "Enter send   Tab queue   Ctrl-X cancel turn   PgUp/PgDn scroll   Esc detach";
    frame.render_widget(Paragraph::new(help).dark_gray(), line(height - 2));
    let mut left = usize::from(width - 3);
    let mut tail = draft.len();
    for (i, c) in draft.char_indices().rev() {
        let Some(space) = left.checked_sub(c.width().unwrap_or(0)) else {
            break;
        };
        left = space;
        tail = i;
    }
    let visible = draft.get(tail..).unwrap_or_default();
    frame.render_widget(
        Paragraph::new(format!("> {visible}▏")).green(),
        line(height - 1),
    );
}
