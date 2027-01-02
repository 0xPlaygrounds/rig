//! The agent multiplexer: numbered top-level agents, the bar that shows
//! them and the keys that move between them. A sub-agent belongs to the
//! agent that started it and is never in the bar.

pub(crate) mod menu;
pub mod roster;

use rig_harness::prelude::*;
use rig_harness::rig_ecs::session_log::SessionLog;
use rig_harness::rig_ecs::spawn::spawn;
use rig_harness::rig_ecs::turn::BackgroundWork;
use rig_tui::{AgentPositions, Editor, MainEditor, ShowAgent};
use roster::Seats;

/// The bar, the list of commands and their keys, and `/agent`.
#[derive(Default)]
pub struct MultiplexerPlugin;

impl Plugin for MultiplexerPlugin {
    fn build(&self, app: &mut App) {
        rig_harness::load::<crate::agent_picker::AgentPickerPlugin>(app, "rig-basics", "");
        roster::install(app);
        install(app);
        app.add_setting::<Keys>("multiplexer");
    }

    fn finish(&self, app: &mut App) {
        if app.runs_front(rig_tui::FRONT) {
            install_bar(app);
        }
    }
}

/// What follows the selection, for any front.
pub(crate) fn install(app: &mut App) {
    app.init_resource::<Visited>()
        .insert_resource(rig_harness::roster::Closes(close_agent))
        .add_observer(mark_unseen)
        .add_systems(PostUpdate, track_selection);
}

pub fn root(world: &World, mut entity: Entity) -> Option<Entity> {
    while let Some(parent) = world.get::<SpawnedBy>(entity) {
        entity = parent.parent();
    }
    world.get::<Agent>(entity).map(|_| entity)
}

pub fn selected(world: &World) -> Option<Entity> {
    root(world, world.resource::<ShownAgent>().0?)
}

pub fn roots(world: &mut World) -> Vec<(usize, Entity)> {
    let mut agents =
        world.query_filtered::<(&AgentId, Entity), (With<Agent>, Without<SpawnedBy>)>();
    world
        .resource::<Seats>()
        .numbered(agents.iter(world))
        .collect()
}

/// Resolve a human address without consulting focus. A retired seat never redirects.
pub fn resolve(world: &mut World, number: usize) -> Option<Entity> {
    let mut agents =
        world.query_filtered::<(Entity, &AgentId), (With<Agent>, Without<SpawnedBy>)>();
    let id = world.resource::<Seats>().id(number)?;
    agents
        .iter(world)
        .find_map(|(entity, got)| (got == id).then_some(entity))
}

/// Create an independent root, without moving the view.
pub fn create(
    world: &mut World,
    directory: &str,
    name: &str,
    model: &str,
) -> Result<Entity, String> {
    let Some(main) = rig_harness::roster::first_ordinary(world) else {
        return Err("No agent to copy.".into());
    };
    let dir = if directory.is_empty() {
        world.get::<WorkDir>(main).cloned()
    } else {
        let path = match std::path::Path::new(directory).strip_prefix("~") {
            Ok(rest) => std::env::home_dir()
                .ok_or("No home directory for ~.")?
                .join(rest),
            Err(_) => world.resource::<ProjectRoot>().0.join(directory),
        };
        let dir = path
            .canonicalize()
            .ok()
            .filter(|path| path.is_dir())
            .ok_or_else(|| format!("Not a directory: {}.", path.display()))?;
        Some(WorkDir(dir))
    };
    let spec = AgentSpec {
        name: name.into(),
        model: (!model.is_empty()).then(|| model.into()),
        ..Default::default()
    };
    let agent = spawn(world, Origin::Like(main), spec).map_err(|why| why.to_string())?;
    if let Some(dir) = dir {
        world.entity_mut(agent).insert(dir);
    }
    if !name.is_empty() {
        world.entity_mut(agent).insert(AgentTitle(name.into()));
    }
    keep_unused(world);
    Ok(agent)
}

/// Initial components and saved resources alone don't start an unused log.
/// Record creation even on empty roots, without a model message.
pub fn keep_unused(world: &mut World) {
    for (_, entity) in roots(world) {
        if let Some(mut log) = world.get_mut::<Conversation>(entity)
            && log.messages().is_empty()
            && !log.asides().any(|(_, aside)| aside.saved)
        {
            log.add_aside(Aside::new(
                "multiplexer.kept",
                Author::plugin("multiplexer"),
                serde_json::Value::Null,
            ));
        }
    }
}

/// The longest name an agent can be given.
const NAME_MAX: usize = 40;

/// Rename a live agent, top-level or a sub-agent, and return the new
/// name. Its number and id stay, so nothing addressed to it moves. The
/// saved title is the name's one owner; `Name` follows it here too, for an
/// app without the subagents plugin.
pub fn rename(world: &mut World, agent: Entity, name: &str) -> Result<String, String> {
    let name: String = name.chars().filter(|c| !c.is_control()).collect();
    let name = name.split_whitespace().collect::<Vec<_>>().join(" ");
    if name.is_empty() {
        return Err("Give the new name.".into());
    }
    if name.chars().all(|c| c.is_ascii_digit()) {
        return Err(format!(
            "`{name}` would read as an agent number. Use a name with a letter in it."
        ));
    }
    if name.chars().count() > NAME_MAX {
        return Err(format!("A name is at most {NAME_MAX} characters."));
    }
    if world.get::<Agent>(agent).is_none() {
        return Err("That agent is gone.".into());
    }
    world
        .entity_mut(agent)
        .insert((AgentTitle(name.clone()), Name::new(name.clone())));
    Ok(name)
}

/// Change the terminal selection. The harness alone has no ShowAgent observer.
pub fn select(world: &mut World, number: usize) -> Option<Entity> {
    let entity = resolve(world, number)?;
    show(world, entity);
    Some(entity)
}

/// Put `entity`, a top-level agent or a sub-agent, on screen.
pub(crate) fn show(world: &mut World, entity: Entity) {
    world.trigger(ShowAgent { entity });
    world
        .resource_mut::<ShownAgent>()
        .set_if_neq(ShownAgent(Some(entity)));
}

/// The top-level agent on screen and the one before it, by id, so a closed one
/// is never returned to.
#[derive(Resource, Default)]
struct Visited {
    current: Option<AgentId>,
    previous: Option<AgentId>,
}

/// On a top-level agent that finished a turn while another was on screen.
/// Looking at it takes this off.
#[derive(Component)]
pub(crate) struct Unseen;

/// Follows the selection however it changed: a key, a picker or voice.
fn track_selection(world: &mut World) {
    let current = selected(world);
    let id = current.and_then(|agent| world.get::<AgentId>(agent).cloned());
    if let Some(agent) = current
        && world.get::<Unseen>(agent).is_some()
    {
        world.entity_mut(agent).remove::<Unseen>();
    }
    let mut visited = world.resource_mut::<Visited>();
    if id.is_some() && visited.current != id {
        visited.previous = std::mem::replace(&mut visited.current, id);
    }
}

/// A turn of a top-level agent that is not on screen ended.
fn mark_unseen(
    settled: On<Add<Settled>>,
    turns: Query<&ForAgent, With<TurnOutcome>>,
    parents: Query<&SpawnedBy>,
    agents: Query<(), With<Agent>>,
    shown: Option<Res<ShownAgent>>,
    mut commands: Commands,
) {
    let Ok(&ForAgent(agent)) = turns.get(settled.entity) else {
        return;
    };
    let top = |mut entity: Entity| {
        while let Ok(parent) = parents.get(entity) {
            entity = parent.parent();
        }
        entity
    };
    // A sub-agent's turn is the business of the agent that started it, not
    // yet the person's.
    let looking = shown.and_then(|shown| shown.0).map(top);
    if !parents.contains(agent) && looking != Some(agent) && agents.contains(agent) {
        commands.entity(agent).try_insert(Unseen);
    }
}

/// Whether a top-level agent was shown before this one and is still open.
pub(crate) fn has_earlier(world: &World) -> bool {
    let previous = world.resource::<Visited>().previous.as_ref();
    previous.is_some_and(|id| world.resource::<Seats>().number(id).is_some())
}

/// Return to the top-level agent shown before this one.
pub fn last(world: &mut World) -> Result<Entity, String> {
    let previous = world.resource::<Visited>().previous.clone();
    let number = previous.and_then(|id| world.resource::<Seats>().number(&id));
    number
        .and_then(|number| select(world, number))
        .ok_or_else(|| "No earlier agent to return to.".into())
}

/// Go to the next top-level agent that needs the person: one with an open
/// question first, then one that finished while it was not on screen.
pub fn attention(world: &mut World) -> Result<Entity, String> {
    let live = roots(world);
    let current = selected(world);
    let at = live.iter().position(|(_, agent)| Some(*agent) == current);
    let after = at.map_or(0, |at| at + 1);
    let order: Vec<_> = live.iter().cycle().skip(after).take(live.len()).collect();
    let open = roster::questions(world);
    let asking = |agent: &Entity| open.iter().any(|q| q.root == Some(*agent));
    let needs = order
        .iter()
        .find(|(_, agent)| Some(*agent) != current && asking(agent))
        .or_else(|| {
            order
                .iter()
                .find(|(_, agent)| world.get::<Unseen>(*agent).is_some())
        });
    match needs {
        Some(&&(number, _)) => select(world, number).ok_or_else(|| "That agent is gone.".into()),
        None => Err("No other agent needs you.".into()),
    }
}

/// The agents of `root`'s tree, itself first, each parent before the
/// agents it spawned, in the order it spawned them.
pub(crate) fn tree(world: &World, root: Entity) -> Vec<Entity> {
    let mut order = Vec::new();
    let mut stack = vec![root];
    while let Some(agent) = stack.pop() {
        if world.get::<Agent>(agent).is_none() || order.contains(&agent) {
            continue;
        }
        order.push(agent);
        if let Some(children) = world.get::<Spawned>(agent) {
            let children: Vec<Entity> = children.iter().collect();
            stack.extend(children.into_iter().rev());
        }
    }
    order
}

/// Show the next or previous sub-agent of the agent on screen, itself
/// among them, as a
/// multiplexer moves between the tabs of one session.
pub fn cycle_sub(world: &mut World, forward: bool) -> Result<Entity, String> {
    let shown = world.resource::<ShownAgent>().0;
    let top = shown.and_then(|agent| root(world, agent));
    let (Some(shown), Some(top)) = (shown, top) else {
        return Err("No agent is shown.".into());
    };
    let tabs = tree(world, top);
    if tabs.len() < 2 {
        return Err("This agent has no sub-agents.".into());
    }
    let at = tabs.iter().position(|tab| *tab == shown).unwrap_or(0);
    let step = if forward { 1 } else { tabs.len() - 1 };
    let next = tabs.get((at + step) % tabs.len()).copied();
    let next = next.ok_or("That agent is gone.")?;
    show(world, next);
    Ok(next)
}

/// Retire an idle numbered root, including its completed descendants. The
/// address remains reserved; history stays in the session's agent logs.
pub fn close(world: &mut World, number: usize) -> Result<(), String> {
    let live = roots(world);
    let at = live.iter().position(|(n, _)| *n == number);
    let at = at.ok_or_else(|| roster::unknown(world, number))?;
    let agent = live.get(at).map(|(_, agent)| *agent);
    let agent = agent.ok_or_else(|| roster::unknown(world, number))?;
    let left = at.checked_sub(1).and_then(|at| live.get(at));
    let Some(&(next, _)) = live.get(at + 1).or(left) else {
        return Err(
            "Cannot close the last agent. Create another agent first, or use /quit to leave Rig."
                .into(),
        );
    };
    if let Some(why) = world.resource::<SessionLog>().failure() {
        return Err(format!(
            "Cannot close agent {number}: history is not being saved: {why}"
        ));
    }
    if roster::questions(world)
        .iter()
        .any(|q| q.root == Some(agent))
    {
        return Err(format!(
            "Agent {number} or a sub-agent has an open question. Answer it or stop the work before closing."
        ));
    }
    // A just-sent prompt may not have started a turn yet. A typed close
    // command itself is already decided at the command gate.
    let mut pending = world.query_filtered::<(&ForAgent, &Decision, Option<&Incoming>, Has<Started>), (Without<Outcome>, Without<Settled>, Without<SupersededBy>)>();
    if busy_roots(world).contains(&agent)
        || pending
            .iter(world)
            .any(|(of, decision, message, accepted)| {
                // One that only goes along with the next turn is no work.
                let waits = accepted && message.is_some_and(|it| it.mode == DeliveryMode::Inform);
                !waits && !decision.is_decided() && root(world, of.0) == Some(agent)
            })
    {
        return Err(format!(
            "Closing agent {number} would interrupt work in its tree. Wait for it to finish or stop agent {number} first, then close it."
        ));
    }
    let mut agents = world.query_filtered::<(Entity, &AgentId), With<Agent>>();
    let ids: Vec<_> = agents
        .iter(world)
        .filter(|(e, _)| root(world, *e) == Some(agent))
        .map(|(_, id)| id.clone())
        .collect();
    let mut editors = world.query_filtered::<&Editor, With<MainEditor>>();
    if let Some(positions) = world.get_resource::<AgentPositions>() {
        let editor = editors.single(world).ok();
        if ids.iter().any(|id| positions.has_draft(id, editor)) {
            return Err(format!(
                "Agent {number} or a sub-agent has an unsent draft. Send or clear it before closing."
            ));
        }
    }
    if selected(world) == Some(agent) {
        select(world, next).ok_or("The replacement agent is gone.")?;
    }
    world.trigger(Retire { entity: agent });
    world.flush();
    if let Some(mut positions) = world.get_resource_mut::<AgentPositions>() {
        for id in &ids {
            positions.forget(id);
        }
    }
    Ok(())
}

/// [`close`] by the agent itself. A sub-agent is closed with the one that it works for.
fn close_agent(world: &mut World, agent: Entity) -> Result<(), String> {
    let number = world
        .get::<AgentId>(agent)
        .and_then(|id| world.resource::<Seats>().number(id));
    let number = number
        .filter(|_| root(world, agent) == Some(agent))
        .ok_or("A sub-agent is closed with the agent that it works for.")?;
    close(world, number)
}

/// Send the person's literal work without changing the view or interpreting
/// slash commands.
pub fn send(world: &mut World, agent: Entity, text: &str) -> Result<(), &'static str> {
    send_by(world, agent, text, Author::user())
}

/// Send `author`'s literal work, as [`send`] does the person's.
pub(crate) fn send_by(
    world: &mut World,
    agent: Entity,
    text: &str,
    author: Author,
) -> Result<(), &'static str> {
    if world.get::<Agent>(agent).is_none() {
        return Err("that agent is gone");
    }
    if text.trim().is_empty() {
        return Err("no text was given");
    }
    if roster::questions(world).iter().any(|q| {
        q.agent == Some(agent)
            && world
                .get::<Ask>(q.entity)
                .is_some_and(|ask| ask.free_text && !ask.inline)
    }) {
        return Err("answer the open question with answer_question first");
    }
    let work = Deliver::new(agent, text, DeliveryMode::Steer);
    world.trigger(work.with_author(author).literal());
    Ok(())
}

/// Cycle in address order, skipping closed seats. A singleton keeps its shown child.
pub fn cycle(world: &mut World, forward: bool) {
    let mut live = roots(world);
    if live.len() < 2 {
        return;
    }
    if !forward {
        live.reverse();
    }
    let current = selected(world);
    let mut order = live.iter().cycle();
    order
        .by_ref()
        .take(live.len())
        .find(|(_, agent)| Some(*agent) == current);
    if let Some((number, _)) = order.next() {
        select(world, *number);
    }
}

use rig_tui::ratatui::layout::Constraint;
use rig_tui::ratatui::style::{Color, Modifier, Style};
use rig_tui::ratatui::text::{Line, Span};
use rig_tui::{
    AppKeyBindingsExt, KeyBinding, PanelCanvas, Placement, RequestRedraw, TerminalWrite, TuiPanel,
    TuiSystems,
};

/// `[multiplexer]` in `settings.toml`: a key sequence for each action, `""`
/// for none, and whether the terminal is asked to notify.
#[derive(rig_harness::rig_core::schemars::JsonSchema, Resource, serde::Deserialize, Clone)]
#[schemars(crate = "rig_harness::rig_core::schemars", extend("x-rig-public" = true))]
#[serde(default, deny_unknown_fields)]
pub(crate) struct Keys {
    /// Show the next agent.
    next: String,
    /// Show the previous agent.
    prev: String,
    /// Close the shown agent.
    close: String,
    /// Go to the next agent needing attention.
    attention: String,
    /// Return to the last agent.
    last: String,
    /// Show the next sub-agent.
    sub_next: String,
    /// Show the previous sub-agent.
    sub_prev: String,
    /// The key that opens the list of commands; `ctrl+b` unless set.
    prefix: String,
    /// Ask the terminal for a desktop notification when an agent that
    /// is not on screen asks a question or finishes. On unless `false`.
    notify: bool,
}

impl Default for Keys {
    fn default() -> Self {
        Self {
            prev: "f6".into(),
            next: "f7".into(),
            attention: "f8".into(),
            last: "shift+f8".into(),
            sub_prev: "shift+f6".into(),
            sub_next: "shift+f7".into(),
            close: "f9".into(),
            prefix: "ctrl+b".into(),
            notify: true,
        }
    }
}

pub(crate) fn install_bar(app: &mut App) {
    let keys = app.world().resource::<Keys>().clone();
    for (action, key) in [
        ("prev", keys.prev.as_str()),
        ("next", keys.next.as_str()),
        ("attention", keys.attention.as_str()),
        ("last", keys.last.as_str()),
        ("sub-prev", keys.sub_prev.as_str()),
        ("sub-next", keys.sub_next.as_str()),
        ("close", keys.close.as_str()),
    ] {
        if key.is_empty() {
            continue;
        }
        match key.parse::<rig_tui::Keys>() {
            Ok(binding) => {
                let bound = app.add_key_binding(
                    KeyBinding::new(binding, format!("Agent: {action}")),
                    rig_tui::run_command(format!("agent {action}")),
                );
                let _ = bound;
            }
            Err(why) => {
                app.world_mut()
                    .write_message(Notice::error(None, format!("multiplexer.{action}: {why}")));
            }
        }
    }
    // The one key to know: it lists the rest.
    let prefix = keys.prefix.as_str();
    let parsed = match prefix.is_empty() {
        true => None,
        // One key: the next one is the command.
        false => match prefix.parse::<rig_tui::KeyPress>() {
            Ok(press) => Some(press),
            Err(why) => {
                let said = format!("multiplexer.prefix: {why}");
                app.world_mut().write_message(Notice::error(None, said));
                None
            }
        },
    };
    if parsed.is_some() && prefix == "ctrl+b" {
        use rig_tui::{AppKeyHintsExt, KeyHint};
        app.add_key_hint(KeyHint::new("Ctrl+B commands", 9));
    }
    app.init_resource::<rig_tui::AgentPositions>()
        .init_resource::<Bar>()
        .init_resource::<menu::Menu>()
        .init_resource::<menu::Said>()
        .insert_resource(rig_tui::CommandPrefix(parsed))
        .add_systems(
            rig_tui::TuiKeys,
            menu::keys.in_set(rig_tui::InputSystems::Filter),
        )
        .add_systems(
            PostUpdate,
            (
                (show_bar, menu::place).in_set(TuiSystems::Prepare),
                (draw_bar, menu::draw).in_set(TuiSystems::Draw),
            ),
        );
    if keys.notify {
        app.init_resource::<Notified>()
            .add_systems(PostUpdate, notify.after(track_selection));
    }
}

/// Whether `agent` has a turn or background work, as the kernel knows it now.
pub(crate) fn works(world: &World, agent: Entity) -> bool {
    world.get::<ActiveTurn>(agent).is_some() || BackgroundWork::owned_by(world, agent)
}

/// StopTurn targets the same tree the activity indicator describes. A second
/// stop can force the cleanup of a cancelled handler that is still draining.
pub(crate) fn busy_roots(world: &mut World) -> std::collections::HashSet<Entity> {
    let mut agents = world.query_filtered::<Entity, With<Agent>>();
    let mut drains = world.query::<&Draining>();
    agents
        .iter(world)
        .filter(|&agent| works(world, agent))
        .chain(drains.iter(world).filter_map(Draining::agent))
        .filter_map(|agent| root(world, agent))
        .collect()
}

/// Whether `agent` or one below it works. A cancelled handler that still
/// drains counts for a top-level agent.
pub(crate) fn busy(world: &mut World, agent: Entity) -> bool {
    tree(world, agent).iter().any(|&agent| works(world, agent))
        || busy_roots(world).contains(&agent)
}

/// One entry of the bar: a top-level agent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Tab {
    pub(crate) label: String,
    pub(crate) current: bool,
}

/// What the bar shows, kept so a frame is drawn only on a change.
#[derive(Resource, Default, Clone, Debug, PartialEq, Eq)]
pub(crate) struct Bar {
    /// Every top-level agent, in number order. Never a sub-agent: those are
    /// reached through the list of commands.
    pub(crate) tabs: Vec<Tab>,
    /// The last action's word, at the right until the next key, and
    /// whether it was a refusal.
    pub(crate) said: Option<(String, bool)>,
    /// The columns the rows were fitted to.
    width: u16,
}

/// The bar's panel: the last row, always there, and a second row above it
/// only while the agents do not fit one.
#[derive(Component)]
struct BarPanel;

/// The longest name a bar entry shows.
const TAB_NAME: usize = 20;
/// The rows the bar may take.
const BAR_ROWS: usize = 2;

pub(crate) fn tab_name(world: &World, agent: Entity) -> String {
    let name = world.get::<Name>(agent).map_or("agent", Name::as_str);
    name.chars()
        .filter(|c| !c.is_control())
        .take(TAB_NAME)
        .collect()
}

/// The number of the top-level agent `agent`.
pub(crate) fn number(world: &World, agent: Entity) -> Option<usize> {
    world
        .resource::<Seats>()
        .number(world.get::<AgentId>(agent)?)
}

/// What the bar is to show now: each top-level agent with the marks of its whole
/// tree, the one on screen current whichever of its agents is shown.
pub(crate) fn bar_now(world: &mut World) -> Bar {
    let current = selected(world);
    let open = roster::questions(world);
    let busy = busy_roots(world);
    let mut tabs = Vec::new();
    for (number, entity) in roots(world) {
        let mut label = format!("{number}:{}", tab_name(world, entity));
        if busy.contains(&entity) {
            label.push('●');
        }
        if world.get::<Unseen>(entity).is_some() {
            label.push('*');
        }
        for q in open.iter().filter(|q| q.root == Some(entity)) {
            label.push('?');
            label.push_str(&q.id);
        }
        tabs.push(Tab {
            label,
            current: Some(entity) == current,
        });
    }
    // The terminal's width, or where it is not said, such as on a screen
    // that is no terminal, the width the bar was last drawn at.
    let size = world.get_resource::<rig_tui::TerminalSize>();
    let mut width = size.map_or(0, |size| size.0.width);
    if width == 0 {
        let mut drawn = world.query_filtered::<&PanelCanvas, With<BarPanel>>();
        width = drawn
            .iter(world)
            .next()
            .map_or(0, |canvas| canvas.area().width);
    }
    let said = world.get_resource::<menu::Said>();
    Bar {
        tabs,
        said: said.and_then(|said| said.0.clone()),
        width,
    }
}

/// The bar as plain text: the agent on screen in brackets.
#[cfg(test)]
pub(crate) fn bar(world: &mut World) -> String {
    let tabs: Vec<_> = bar_now(world)
        .tabs
        .iter()
        .map(|tab| match tab.current {
            true => format!("[{}]", tab.label),
            false => tab.label.clone(),
        })
        .collect();
    tabs.join(" ")
}

/// The entries of `tabs` that fit `width` columns, kept around the current
/// one, and whether some were left out before and after them.
fn window(tabs: &[Tab], width: usize) -> (std::ops::Range<usize>, bool, bool) {
    let cost = |tab: &Tab| tab.label.chars().count() + 3;
    let at = tabs.iter().position(|tab| tab.current).unwrap_or(0);
    let (mut from, mut to) = (at, (at + 1).min(tabs.len()));
    let mut used: usize = tabs.get(at).map_or(0, cost);
    // Room for the two marks that say entries were left out.
    let room = width.saturating_sub(4);
    loop {
        let after = tabs.get(to).map(cost).filter(|more| used + more <= room);
        if let Some(more) = after {
            used += more;
            to += 1;
        }
        let before = from.checked_sub(1).and_then(|i| tabs.get(i)).map(cost);
        let before = before.filter(|more| used + more <= room);
        if let Some(more) = before {
            used += more;
            from -= 1;
        }
        if after.is_none() && before.is_none() {
            break;
        }
    }
    (from..to, from > 0, to < tabs.len())
}

/// The last action's word as the right of a row `width` columns wide
/// shows it, in half the row at most.
fn word(bar: &Bar, width: usize) -> String {
    let room = (width / 2).saturating_sub(3);
    match &bar.said {
        Some((said, _)) if width >= 12 => rig_harness::rig_tools::shorten(said, room),
        _ => String::new(),
    }
}

/// The bar's rows in `width` columns, top first: the agents in one
/// row, in two when one does not hold them, and when two do not either
/// those around the one on screen, with whether some were left out before
/// and after.
pub(crate) fn bar_rows(bar: &Bar, width: usize) -> (Vec<Vec<Tab>>, bool, bool) {
    let said = word(bar, width);
    // The word takes the right of every row, so the rows stay as they are
    // while it shows.
    let room = match said.is_empty() {
        true => width,
        false => width.saturating_sub(Span::raw(said.as_str()).width() + 3),
    };
    let cost = |tab: &Tab| tab.label.chars().count() + 3;
    let wrap = |tabs: &[Tab], room: usize| {
        let mut rows: Vec<Vec<Tab>> = vec![Vec::new()];
        let mut used = 0;
        for tab in tabs {
            let full = used + cost(tab) > room;
            match rows.last_mut() {
                Some(row) if !full || row.is_empty() => row.push(tab.clone()),
                _ => {
                    rows.push(vec![tab.clone()]);
                    used = 0;
                }
            }
            used += cost(tab);
        }
        rows
    };
    let all = wrap(&bar.tabs, room);
    if all.len() <= BAR_ROWS {
        return (all, false, false);
    }
    // Too many for two rows: fewer and fewer around the one on screen,
    // until two rows hold them and their marks.
    let marked = room.saturating_sub(4);
    let mut budget = marked * BAR_ROWS;
    loop {
        let (shown, before, after) = window(&bar.tabs, budget + 4);
        let rows = wrap(bar.tabs.get(shown).unwrap_or_default(), marked);
        if rows.len() <= BAR_ROWS || budget == 0 {
            let rows = rows.into_iter().take(BAR_ROWS).collect();
            return (rows, before, after);
        }
        budget = budget.saturating_sub(4);
    }
}

/// Keeps what the bar shows, and its panel as many rows as that takes.
fn show_bar(world: &mut World) {
    let now = bar_now(world);
    // Before the terminal said its size, one row.
    let width = match now.width {
        0 => usize::MAX,
        width => usize::from(width),
    };
    let (rows, ..) = bar_rows(&now, width);
    let height = u16::try_from(rows.len().clamp(1, BAR_ROWS)).unwrap_or(1);
    let placed = TuiPanel::new(Placement::BelowInput(Constraint::Length(height)));
    let mut panels = world.query_filtered::<(Entity, &TuiPanel), With<BarPanel>>();
    let panel = panels.iter(world).next().map(|(e, at)| (e, at.clone()));
    match panel {
        Some((panel, at)) if at != placed => {
            world.entity_mut(panel).insert(placed);
        }
        None => {
            world.spawn((Name::new("tui:agents"), BarPanel, placed));
        }
        Some(_) => {}
    }
    if *world.resource::<Bar>() != now {
        *world.resource_mut::<Bar>() = now;
        world.write_message(RequestRedraw);
    }
}

/// The agents on a surface of their own, the one on screen reversed,
/// and at the right of the last row the last action's word.
fn draw_bar(
    mut panels: Query<&mut PanelCanvas, With<BarPanel>>,
    bar: Res<Bar>,
    theme: Option<Res<rig_tui::Theme>>,
) {
    let surface = theme.map(|theme| theme.panel_surface);
    let base = surface.map_or(Style::new(), |surface| Style::new().bg(surface));
    let dim = base.add_modifier(Modifier::DIM);
    let here = base.add_modifier(Modifier::REVERSED | Modifier::BOLD);
    for mut canvas in &mut panels {
        let area = canvas.area();
        let width = usize::from(area.width);
        if width == 0 || area.height == 0 {
            continue;
        }
        canvas.buffer_mut().set_style(area, base);
        let (rows, before, after) = bar_rows(&bar, width);
        let last = rows.len().saturating_sub(1);
        for (at, (y, tabs)) in (area.y..area.bottom()).zip(&rows).enumerate() {
            let mut spans = Vec::new();
            if before && at == 0 {
                spans.push(Span::styled("‹ ", dim));
            }
            for tab in tabs {
                let style = if tab.current { here } else { base };
                spans.push(Span::styled(format!(" {} ", tab.label), style));
                spans.push(Span::styled(" ", base));
            }
            if after && at == last {
                spans.push(Span::styled("›", dim));
            }
            canvas
                .buffer_mut()
                .set_line(area.x, y, &Line::from(spans), area.width);
        }
        let said = word(&bar, width);
        if said.is_empty() {
            continue;
        }
        let style = match &bar.said {
            Some((_, true)) => base.fg(Color::Red),
            _ => base.fg(Color::Yellow),
        };
        let taken = u16::try_from(Span::raw(said.as_str()).width() + 3).unwrap_or(area.width);
        let text = vec![Span::styled("│ ", dim), Span::styled(said, style)];
        let x = area.right().saturating_sub(taken);
        let y = area.bottom().saturating_sub(1);
        canvas.buffer_mut().set_line(x, y, &Line::from(text), taken);
    }
}

/// What the terminal was last asked to notify, so each is asked once.
#[derive(Resource, Default)]
struct Notified {
    questions: Vec<Entity>,
    finished: Vec<Entity>,
}

/// A desktop notification, as terminals take it (OSC 9).
fn notification(text: &str) -> TerminalWrite {
    let text: String = text.chars().filter(|c| !c.is_control()).collect();
    TerminalWrite(format!("\x1b]9;{text}\x1b\\").into_bytes())
}

/// Asks the terminal to notify once for each question and each finished
/// turn of an agent that is not on screen.
fn notify(world: &mut World) {
    let current = selected(world);
    let open = roster::questions(world);
    let mut unseen = world.query_filtered::<Entity, (With<Unseen>, With<Agent>)>();
    let finished: Vec<Entity> = unseen.iter(world).collect();
    let mut told = Vec::new();
    world.resource_scope(|world, mut notified: Mut<Notified>| {
        notified
            .questions
            .retain(|q| open.iter().any(|o| o.entity == *q));
        notified.finished.retain(|agent| finished.contains(agent));
        for q in &open {
            let elsewhere = q.root.is_some() && q.root != current;
            if elsewhere && !notified.questions.contains(&q.entity) {
                notified.questions.push(q.entity);
                told.push(format!("Rig: {}", q.describe(world)));
            }
        }
        for agent in finished {
            if !notified.finished.contains(&agent) {
                notified.finished.push(agent);
                let who = roster::label(world, agent).unwrap_or_default();
                told.push(format!("Rig: {who} finished."));
            }
        }
    });
    for text in told {
        world.write_message(notification(&text));
    }
}

#[cfg(test)]
mod tests;
