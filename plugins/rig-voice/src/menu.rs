//! The command column: the prefix key lists every command of the agent
//! multiplexer with its key in the bottom right corner, and the same
//! corner holds what a command asks next: a name, a choice, a yes or no.
//!
//! The levels are a terminal multiplexer's. A tab is a top-level agent,
//! and the bar shows the tabs. A pane is a sub-agent of the agent on
//! screen. A workspace is a whole rig, local or remote, controlled through
//! `rig-workspaces` with `w`, `W`, `{` and `}`.
//!
//! [`ACTIONS`] is the one table of what can be done: the column, the
//! `/agent` command and its help read it.

use rig_harness::prelude::*;
use rig_harness::rig_ecs::commands::run_chosen;
use rig_tui::crossterm::event::{Event, KeyCode, KeyEventKind, KeyModifiers};
use rig_tui::ratatui::layout::Constraint;
use rig_tui::ratatui::style::{Modifier, Style};
use rig_tui::ratatui::text::Line;
use rig_tui::{
    CommandPrefix, InputContext, KeyInput, PanelCanvas, PendingInput, Placement, RequestRedraw,
    Theme, TuiPanel,
};

use crate::{multiplexer, roster};

/// The heading an action is listed under.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Group {
    /// The top-level agents: the bar's tabs.
    Agents,
    /// The sub-agents of the agent on screen.
    SubAgents,
    /// Other rigs, held on this machine or another, shown in this one
    /// (`rig-workspaces`).
    Workspaces,
    Session,
}

impl Group {
    const ALL: [Group; 4] = [
        Group::Agents,
        Group::SubAgents,
        Group::Workspaces,
        Group::Session,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::Agents => "Agents",
            Self::SubAgents => "Sub-agents",
            Self::Workspaces => "Workspaces",
            Self::Session => "Session",
        }
    }
}

/// What an action does once it is chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Does {
    /// Moves between the top-level agents.
    Agent { forward: bool },
    /// Moves between the agent on screen and its sub-agents.
    Sub { forward: bool },
    /// Goes to the top-level agent shown before.
    Last,
    /// Goes to the next top-level agent that needs the person.
    Attention,
    /// Asks which top-level agent to show.
    ChooseAgent,
    /// Asks which sub-agent of the agent on screen to show.
    ChooseSub,
    /// Asks for text, then does something with it.
    Ask(Asks),
    /// Asks before it closes the top-level agent on screen.
    Close,
    /// Runs another slash command, if rig has it.
    Command(&'static str),
}

/// A text an action asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Asks {
    /// A new name for the agent on screen.
    Rename,
    /// A name, and a directory if not the first agent's, for a new
    /// top-level agent.
    New,
    /// A top-level agent's number, then what to send it.
    Send,
}

impl Asks {
    fn title(self) -> &'static str {
        match self {
            Self::Rename => "Rename this agent",
            Self::New => "New agent: name, then a directory if another",
            Self::Send => "Send: agent number, then the text",
        }
    }
}

/// One thing the person can do with the agents.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Action {
    /// What `/agent` calls it.
    pub(crate) id: &'static str,
    /// The key after the prefix.
    pub(crate) key: &'static str,
    /// What the column says it does.
    pub(crate) label: &'static str,
    pub(crate) group: Group,
    pub(crate) does: Does,
}

const fn action(
    id: &'static str,
    key: &'static str,
    label: &'static str,
    group: Group,
    does: Does,
) -> Action {
    Action {
        id,
        key,
        label,
        group,
        does,
    }
}

/// Every action, in the order the column lists them.
#[rustfmt::skip]
pub(crate) const ACTIONS: &[Action] = &[
    action("prev", "[", "previous agent", Group::Agents, Does::Agent { forward: false }),
    action("next", "]", "next agent", Group::Agents, Does::Agent { forward: true }),
    action("choose", "T", "choose agent", Group::Agents, Does::ChooseAgent),
    action("new", "t", "new agent", Group::Agents, Does::Ask(Asks::New)),
    action("rename", "r", "rename", Group::Agents, Does::Ask(Asks::Rename)),
    action("attention", "a", "next that needs you", Group::Agents, Does::Attention),
    action("last", "backspace", "last shown", Group::Agents, Does::Last),
    action("send", "s", "send to an agent", Group::Agents, Does::Ask(Asks::Send)),
    action("close", "x", "close agent", Group::Agents, Does::Close),
    action("sub-next", "tab", "next sub-agent", Group::SubAgents, Does::Sub { forward: true }),
    action("sub-prev", "shift+tab", "previous sub-agent", Group::SubAgents, Does::Sub { forward: false }),
    action("subs", "p", "choose sub-agent", Group::SubAgents, Does::ChooseSub),
    action("ws-prev", "{", "previous workspace", Group::Workspaces, Does::Command("workspace prev")),
    action("ws-next", "}", "next workspace", Group::Workspaces, Does::Command("workspace next")),
    action("ws-list", "w", "list workspaces", Group::Workspaces, Does::Command("workspace")),
    action("ws-local", "W", "back to this rig", Group::Workspaces, Does::Command("workspace local")),
    action("agents", "A", "every agent", Group::Session, Does::Command("agents --all")),
    action("model", "m", "choose model", Group::Session, Does::Command("model")),
    action("reload", "R", "reload rig", Group::Session, Does::Command("reload")),
];

/// The action `/agent` calls `id`.
pub(crate) fn named(id: &str) -> Option<&'static Action> {
    ACTIONS.iter().find(|action| action.id == id)
}

/// The words `/agent` takes, for its help.
pub(crate) fn usage() -> String {
    let ids: Vec<&str> = ACTIONS.iter().map(|action| action.id).collect();
    format!(
        "N, {}; with what they act on: close [N], rename [N] NAME, send N TEXT, new [dir] \
         [name] [model]",
        ids.join(", ")
    )
}

/// Why `action` cannot be done now, if it cannot.
pub(crate) fn unavailable(world: &mut World, action: &Action) -> Option<String> {
    let family = |world: &World| {
        let top = multiplexer::selected(world);
        top.map_or(0, |top| multiplexer::tree(world, top).len())
    };
    match action.does {
        Does::Sub { .. } | Does::ChooseSub if family(world) < 2 => {
            Some("This agent has no sub-agents.".into())
        }
        Does::Agent { .. } | Does::ChooseAgent | Does::Ask(Asks::Send)
            if multiplexer::roots(world).len() < 2 =>
        {
            Some("There is only one agent: t makes another.".into())
        }
        Does::Close if multiplexer::roots(world).len() < 2 => {
            Some("The last agent stays open.".into())
        }
        Does::Last if !multiplexer::has_earlier(world) => {
            Some("No earlier agent to return to.".into())
        }
        Does::Command(line) if !has_command(world, line) => {
            let name = line.split_whitespace().next().unwrap_or_default();
            Some(format!("This rig has no /{name}."))
        }
        _ => None,
    }
}

/// Whether rig has the slash command `line` starts with.
fn has_command(world: &mut World, line: &str) -> bool {
    let name = format!("/{}", line.split_whitespace().next().unwrap_or_default());
    let mut commands = world.query_filtered::<&Name, With<SlashCommand>>();
    commands.iter(world).any(|known| known.as_str() == name)
}

/// What the corner shows, and takes the keys for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// Every action with its key; `selected` counts actions.
    Column { selected: usize },
    /// A choice among agents, or among an agent's sub-agents.
    List {
        title: &'static str,
        rows: Vec<(String, Entity)>,
        selected: usize,
    },
    /// A text being typed.
    Text { asks: Asks, typed: String },
    /// Whether to close the top-level agent `number`.
    Confirm { number: usize, name: String },
}

/// The open corner surface, if one is open.
#[derive(Resource, Default, Debug, PartialEq, Eq)]
pub(crate) struct Menu(pub(crate) Option<Mode>);

/// What the bar's right side says until the next key: the result of the
/// last action, and whether it was refused.
#[derive(Resource, Default, Clone, Debug, PartialEq, Eq)]
pub(crate) struct Said(pub(crate) Option<(String, bool)>);

/// The corner surface's panel, there while it is open.
#[derive(Component)]
struct MenuPanel;

/// Says how an action went: in the bar, or as a notice where no bar is.
fn say(world: &mut World, result: Result<String, String>) {
    let said = match result {
        Ok(text) if text.is_empty() => None,
        Ok(text) => Some((text, false)),
        Err(why) => Some((why, true)),
    };
    if let Some(mut bar) = world.get_resource_mut::<Said>() {
        bar.0 = said;
        return;
    }
    let shown = world.resource::<ShownAgent>().0;
    match said {
        Some((text, false)) => world.write_message(Notice::info(shown, text)),
        Some((why, true)) => world.write_message(Notice::error(shown, why)),
        None => return,
    };
}

/// Does `action` for the person at the keyboard, and what the corner shows
/// next, if anything.
pub(crate) fn act(world: &mut World, action: &Action) -> Option<Mode> {
    if let Some(why) = unavailable(world, action) {
        say(world, Err(why));
        return None;
    }
    let moved = |moved: Result<Entity, String>| moved.map(|_| String::new());
    let result = match action.does {
        Does::Sub { forward } => moved(multiplexer::cycle_sub(world, forward)),
        Does::Agent { forward } => {
            multiplexer::cycle(world, forward);
            Ok(String::new())
        }
        Does::Last => moved(multiplexer::last(world)),
        Does::Attention => moved(multiplexer::attention(world)),
        Does::ChooseSub => {
            let top = multiplexer::selected(world)?;
            let shown = world.resource::<ShownAgent>().0;
            let agents = multiplexer::tree(world, top);
            let selected = agents.iter().position(|agent| Some(*agent) == shown);
            let open = roster::questions(world);
            let rows = agents
                .into_iter()
                .map(|agent| {
                    let name = multiplexer::tab_name(world, agent);
                    (
                        format!("{name} · {}", roster::state(world, agent, &open)),
                        agent,
                    )
                })
                .collect();
            return Some(Mode::List {
                title: "Show a sub-agent",
                rows,
                selected: selected.unwrap_or(0),
            });
        }
        Does::ChooseAgent => {
            let current = multiplexer::selected(world);
            let open = roster::questions(world);
            let live = multiplexer::roots(world);
            let selected = live.iter().position(|(_, agent)| Some(*agent) == current);
            let rows = live
                .into_iter()
                .map(|(number, agent)| {
                    let name = multiplexer::tab_name(world, agent);
                    let state = roster::state(world, agent, &open);
                    (format!("{number}:{name} · {state}"), agent)
                })
                .collect();
            return Some(Mode::List {
                title: "Show an agent",
                rows,
                selected: selected.unwrap_or(0),
            });
        }
        Does::Ask(asks) => {
            return Some(Mode::Text {
                asks,
                typed: String::new(),
            });
        }
        Does::Close => {
            let current = multiplexer::selected(world)?;
            let number = multiplexer::number(world, current)?;
            let name = multiplexer::tab_name(world, current);
            return Some(Mode::Confirm { number, name });
        }
        Does::Command(line) => {
            if let Some(agent) = world.resource::<ShownAgent>().0 {
                // The keyboard menu can open a picker. Headless /agent ws-list
                // needs the plain transcript listing instead.
                let line = match line {
                    "workspace" if world.contains_resource::<Menu>() => "workspace pick",
                    line => line,
                };
                run_chosen(agent, line).apply(world);
            }
            Ok(String::new())
        }
    };
    say(world, result);
    None
}

/// Does what a typed text was asked for.
fn answer(world: &mut World, asks: Asks, typed: &str) {
    let typed = typed.trim();
    let result = match asks {
        Asks::Rename => roster::rename_shown(world, typed),
        Asks::New => {
            let (name, directory) = typed.split_once(char::is_whitespace).unwrap_or((typed, ""));
            match name.is_empty() {
                true => Err("Give the new agent a name.".to_owned()),
                false => roster::create(world, directory.trim(), name, "").and_then(|_| {
                    // The person asked for it at the keyboard: show it.
                    let newest = multiplexer::roots(world).last().map(|(number, _)| *number);
                    let shown = newest.and_then(|number| multiplexer::select(world, number));
                    let gone = || "The new agent is gone.".to_owned();
                    shown.map(|_| String::new()).ok_or_else(gone)
                }),
            }
        }
        Asks::Send => {
            let (number, text) = typed.split_once(char::is_whitespace).unwrap_or((typed, ""));
            match number.parse::<usize>() {
                Ok(number) => roster::send(world, number, text.trim_start()),
                Err(_) => Err("Start with the agent's number, then the text.".to_owned()),
            }
        }
    };
    say(world, result);
}

/// A move through a list of `len` rows from `at`.
fn step(code: KeyCode, at: usize, len: usize) -> Option<usize> {
    let last = len.saturating_sub(1);
    Some(match code {
        KeyCode::Up => at.saturating_sub(1),
        KeyCode::Down => (at + 1).min(last),
        KeyCode::PageUp => at.saturating_sub(8),
        KeyCode::PageDown => (at + 8).min(last),
        KeyCode::Home => 0,
        KeyCode::End => last,
        _ => return None,
    })
}

/// Whether the key `code` with `modifiers` is the one an action lists.
fn is_key(action: &Action, code: KeyCode, modifiers: KeyModifiers) -> bool {
    if modifiers.intersects(KeyModifiers::CONTROL | KeyModifiers::ALT | KeyModifiers::SUPER) {
        return false;
    }
    match code {
        KeyCode::Backspace => action.key == "backspace",
        KeyCode::BackTab => action.key == "shift+tab",
        KeyCode::Tab if modifiers.contains(KeyModifiers::SHIFT) => action.key == "shift+tab",
        KeyCode::Tab => action.key == "tab",
        KeyCode::Char(typed) => {
            let mut key = action.key.chars();
            key.next() == Some(typed) && key.next().is_none()
        }
        _ => false,
    }
}

/// The prefix opens the column, and while the corner is open it takes
/// every key: one filter of the terminal view's keys.
pub(crate) fn keys(world: &mut World) {
    let first = world.resource::<PendingInput>().0.first().cloned();
    let (code, modifiers, kind) = match first {
        Some(KeyInput::Event(Event::Key(key))) if key.kind != KeyEventKind::Release => {
            (key.code, key.modifiers, key.kind)
        }
        Some(KeyInput::Event(Event::Paste(text))) => {
            // A paste is text for a prompt, and never a row of commands.
            let open = match world.resource_mut::<Menu>().0.as_mut() {
                Some(Mode::Text { typed, .. }) => {
                    typed.extend(text.chars().filter(|c| !c.is_control()));
                    true
                }
                Some(_) => true,
                None => false,
            };
            if open {
                taken(world);
            }
            return;
        }
        _ => return,
    };
    let prefix = world.resource::<CommandPrefix>().0;
    let is_prefix = prefix == Some(rig_tui::KeyPress::new(code, modifiers));
    let Some(mode) = world.resource_mut::<Menu>().0.take() else {
        // The last action's word stays until the next key.
        if world.resource::<Said>().0.is_some() {
            world.resource_mut::<Said>().0 = None;
            world.write_message(RequestRedraw);
        }
        let quiet = {
            let state = world.resource::<InputContext>();
            state.picking().is_none() && state.answering().is_none()
        };
        if is_prefix && quiet {
            if kind != KeyEventKind::Repeat {
                world.resource_mut::<Menu>().0 = Some(Mode::Column { selected: 0 });
            }
            taken(world);
        }
        return;
    };
    world.resource_mut::<Said>().0 = None;
    let next = match mode {
        // The prefix twice is the key itself, for the input.
        Mode::Column { .. } if is_prefix && kind == KeyEventKind::Repeat => Some(mode),
        Mode::Column { .. } if is_prefix => {
            world.write_message(RequestRedraw);
            return;
        }
        Mode::Column { selected } => match code {
            KeyCode::Esc => None,
            KeyCode::Enter => ACTIONS.get(selected).and_then(|action| act(world, action)),
            _ => match step(code, selected, ACTIONS.len()) {
                Some(selected) => Some(Mode::Column { selected }),
                None => match ACTIONS.iter().find(|a| is_key(a, code, modifiers)) {
                    Some(action) => act(world, action),
                    // A key that is no command leaves the column open.
                    None => Some(Mode::Column { selected }),
                },
            },
        },
        Mode::List {
            title,
            rows,
            selected,
        } => match code {
            KeyCode::Esc | KeyCode::Char('q') => None,
            KeyCode::Enter => {
                if let Some((_, agent)) = rows.get(selected) {
                    multiplexer::show(world, *agent);
                }
                None
            }
            _ => {
                let code = match code {
                    KeyCode::Char('j') => KeyCode::Down,
                    KeyCode::Char('k') => KeyCode::Up,
                    other => other,
                };
                let selected = step(code, selected, rows.len()).unwrap_or(selected);
                Some(Mode::List {
                    title,
                    rows,
                    selected,
                })
            }
        },
        Mode::Text { asks, mut typed } => match code {
            KeyCode::Esc => None,
            KeyCode::Enter => {
                answer(world, asks, &typed);
                None
            }
            _ => {
                let plain = !modifiers.intersects(KeyModifiers::CONTROL | KeyModifiers::ALT);
                match code {
                    KeyCode::Backspace => {
                        typed.pop();
                    }
                    KeyCode::Char(c) if plain => typed.push(c),
                    _ => {}
                }
                Some(Mode::Text { asks, typed })
            }
        },
        Mode::Confirm { number, name } => match code {
            KeyCode::Char('y') => {
                let closed = roster::close(world, number);
                say(world, closed);
                None
            }
            KeyCode::Char('n') | KeyCode::Esc => None,
            _ => Some(Mode::Confirm { number, name }),
        },
    };
    world.resource_mut::<Menu>().0 = next;
    taken(world);
}

/// The key was the corner's: nothing else sees it.
fn taken(world: &mut World) {
    let mut events = world.resource_mut::<PendingInput>();
    if !events.0.is_empty() {
        events.0.remove(0);
    }
    world.write_message(RequestRedraw);
}

/// How a row of the corner is drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Look {
    /// A title or a group's heading.
    Heading,
    /// A row to choose; the selected one is reversed, one that cannot be
    /// done is dim.
    Row {
        selected: bool,
        dim: bool,
    },
    /// The text being typed.
    Typed,
    /// Help with the keys.
    Hint,
    Plain,
}

/// How a key is written in the column.
fn key_name(action: &Action, prefix: Option<rig_tui::KeyPress>) -> &'static str {
    // Repeating the prefix sends it literally, even when it names this row.
    if prefix.is_some_and(|key| is_key(action, key.code, key.modifiers)) {
        return "↑↓ ↵";
    }
    match action.key {
        "backspace" => "⌫",
        "tab" => "tab",
        "shift+tab" => "⇧tab",
        key => key,
    }
}

/// The rows the corner shows for `mode`, and which of them is selected.
pub(crate) fn rows(world: &mut World, mode: &Mode) -> (Vec<(String, Look)>, Option<usize>) {
    let mut lines = Vec::new();
    let mut at = None;
    match mode {
        Mode::Column { selected } => {
            let prefix = world.get_resource::<CommandPrefix>().and_then(|p| p.0);
            lines.push(("Commands".to_owned(), Look::Heading));
            for group in Group::ALL {
                lines.push((group.label().to_owned(), Look::Heading));
                for (index, action) in ACTIONS.iter().enumerate() {
                    if action.group != group {
                        continue;
                    }
                    let selected = index == *selected;
                    if selected {
                        at = Some(lines.len());
                    }
                    let dim = unavailable(world, action).is_some();
                    let text = format!("{:>4}  {}", key_name(action, prefix), action.label);
                    lines.push((text, Look::Row { selected, dim }));
                }
            }
        }
        Mode::List {
            title,
            rows,
            selected,
        } => {
            lines.push(((*title).to_owned(), Look::Heading));
            for (index, (label, _)) in rows.iter().enumerate() {
                let selected = index == *selected;
                if selected {
                    at = Some(lines.len());
                }
                let mark = if selected { "›" } else { " " };
                let look = Look::Row {
                    selected,
                    dim: false,
                };
                lines.push((format!("{mark} {label}"), look));
            }
            lines.push(("Enter shows · Esc cancels".to_owned(), Look::Hint));
        }
        Mode::Text { asks, typed } => {
            lines.push((asks.title().to_owned(), Look::Heading));
            at = Some(lines.len());
            lines.push((format!("{typed}▏"), Look::Typed));
            lines.push(("Enter accepts · Esc cancels".to_owned(), Look::Hint));
        }
        Mode::Confirm { number, name } => {
            lines.push((format!("Close agent {number} ({name})?"), Look::Heading));
            let kept = "Its sub-agents close with it. History is kept.";
            lines.push((kept.to_owned(), Look::Plain));
            at = Some(lines.len());
            lines.push(("y closes · n or Esc cancels".to_owned(), Look::Hint));
        }
    }
    (lines, at)
}

/// The `height` rows of `lines` to draw, the selected one among them, with
/// a mark for what is left out above and below.
pub(crate) fn fit(
    lines: Vec<(String, Look)>,
    selected: Option<usize>,
    height: usize,
) -> Vec<(String, Look)> {
    if lines.len() <= height || height == 0 {
        return lines.into_iter().take(height).collect();
    }
    // The title stays when there is room for it and the marks.
    let title = usize::from(height >= 4);
    let body = lines.get(title..).unwrap_or_default();
    let room = height - title;
    let selected = selected.map_or(0, |at| at.saturating_sub(title));
    let mut start = 0;
    let (above, below, shown) = loop {
        let above = room >= 3 && start > 0;
        let below = room >= 3 && body.len() - start > room - usize::from(above);
        let shown = room - usize::from(above) - usize::from(below);
        if selected < start + shown || shown == 0 {
            break (above, below, shown);
        }
        start += 1;
    };
    let mut fitted: Vec<_> = lines.iter().take(title).cloned().collect();
    if above {
        fitted.push((format!("▲ {start} more"), Look::Hint));
    }
    fitted.extend(body.iter().skip(start).take(shown).cloned());
    if below {
        let left = body.len() - start - shown;
        fitted.push((format!("▼ {left} more"), Look::Hint));
    }
    fitted
}

/// Keeps the corner's panel as large as what it shows, while it is open.
pub(crate) fn place(world: &mut World) {
    let mode = world.resource::<Menu>().0.clone();
    let mut panels = world.query_filtered::<(Entity, &TuiPanel), With<MenuPanel>>();
    let panel = panels.iter(world).next().map(|(e, at)| (e, at.clone()));
    let Some(mode) = mode else {
        if let Some((panel, _)) = panel {
            world.despawn(panel);
        }
        return;
    };
    let (lines, _) = rows(world, &mode);
    let wide = lines.iter().map(|(text, _)| text.chars().count()).max();
    let width = u16::try_from(wide.unwrap_or(0) + 2).unwrap_or(u16::MAX);
    let height = u16::try_from(lines.len()).unwrap_or(u16::MAX);
    let placed = TuiPanel::new(Placement::Corner {
        width: Constraint::Length(width),
        height: Constraint::Length(height),
    });
    match panel {
        Some((panel, at)) if at != placed => {
            world.entity_mut(panel).insert(placed);
        }
        None => {
            world.spawn((Name::new("tui:commands"), MenuPanel, placed));
        }
        Some(_) => {}
    }
}

/// Draws the corner: a surface a step off the transcript, no border.
pub(crate) fn draw(world: &mut World) {
    let Some(mode) = world.resource::<Menu>().0.clone() else {
        return;
    };
    let (lines, selected) = rows(world, &mode);
    let surface = world
        .get_resource::<Theme>()
        .map(|theme| theme.raised_surface);
    let mut panels = world.query_filtered::<&mut PanelCanvas, With<MenuPanel>>();
    for mut canvas in panels.iter_mut(world) {
        let area = canvas.area();
        let base = surface.map_or(Style::new(), |surface| Style::new().bg(surface));
        canvas.buffer_mut().set_style(area, base);
        let fitted = fit(lines.clone(), selected, usize::from(area.height));
        for (y, (text, look)) in (area.y..area.bottom()).zip(fitted) {
            let style = match look {
                Look::Heading => base.add_modifier(Modifier::BOLD),
                Look::Row { selected, dim } => {
                    let style = match selected {
                        true => base.add_modifier(Modifier::REVERSED),
                        false => base,
                    };
                    match dim {
                        true => style.add_modifier(Modifier::DIM),
                        false => style,
                    }
                }
                Look::Typed => base.add_modifier(Modifier::REVERSED),
                Look::Hint => base.add_modifier(Modifier::DIM),
                Look::Plain => base,
            };
            let line = Line::styled(format!(" {text}"), style);
            canvas.buffer_mut().set_line(area.x, y, &line, area.width);
        }
    }
}
