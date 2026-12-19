//! Numbered orchestrators. No microphone or model connection is required.
use crate::roster::Seats;
use rig_harness::prelude::*;
use rig_harness::rig_ecs::session_log::SessionLog;
use rig_harness::rig_ecs::spawn::spawn;
use rig_harness::rig_ecs::turn::BackgroundResult;
use rig_tui::{AgentPositions, Editor, MainEditor, ShowAgent};

/// Install the workspace controls independently of voice.
#[derive(Default)]
pub struct WorkspacesPlugin;

impl Plugin for WorkspacesPlugin {
    fn build(&self, app: &mut App) {
        crate::roster::install(app);
        app.add_setting::<Keys>("workspaces");
    }

    fn finish(&self, app: &mut App) {
        if app.runs_front(rig_tui::FRONT) {
            install_bar(app);
        }
    }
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
        world.query_filtered::<(Entity, &AgentId), (With<Agent>, Without<SpawnedBy>)>();
    let seats = world.resource::<Seats>();
    let mut roots = agents
        .iter(world)
        .filter_map(|(entity, id)| {
            let number = seats.number(id)?;
            Some((number, entity))
        })
        .collect::<Vec<_>>();
    roots.sort_unstable();
    roots
}

/// Resolve a human address without consulting focus. A retired seat never redirects.
pub fn resolve(world: &mut World, number: usize) -> Option<Entity> {
    let mut agents =
        world.query_filtered::<(Entity, &AgentId), (With<Agent>, Without<SpawnedBy>)>();
    let id = world
        .resource::<Seats>()
        .0
        .get(number.checked_sub(1)?)?
        .as_ref()?;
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
    let Some((_, main)) = roots(world).first().copied() else {
        return Err("No orchestrator to copy.".into());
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
    // Initial components and saved resources alone don't start an unused
    // log. Record creation even on empty roots, without a model message.
    for (_, entity) in roots(world) {
        if let Some(mut log) = world.get_mut::<Conversation>(entity)
            && log.messages().is_empty()
            && !log.asides().any(|(_, aside)| aside.saved)
        {
            log.add_aside(Aside::new(
                "voice.orchestrator",
                Author::plugin("rig-voice"),
                serde_json::Value::Null,
            ));
        }
    }
    Ok(agent)
}

/// The longest name an agent can be given.
const NAME_MAX: usize = 40;

/// Rename a live agent, an orchestrator or a sub-agent, and return the new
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
    world.trigger(ShowAgent { entity });
    world
        .resource_mut::<ShownAgent>()
        .set_if_neq(ShownAgent(Some(entity)));
    Some(entity)
}

/// Retire an idle numbered root, including its completed descendants. The
/// address remains reserved; history stays in the session's agent logs.
pub fn close(world: &mut World, number: usize) -> Result<(), String> {
    let live = roots(world);
    let agent = live
        .iter()
        .find(|(n, _)| *n == number)
        .map(|(_, e)| *e)
        .ok_or_else(|| crate::roster::unknown(world, number))?;
    let Some(&(next, _)) = live
        .iter()
        .find(|(n, _)| *n > number)
        .or_else(|| live.iter().rev().find(|(n, _)| *n < number))
    else {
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
    if crate::roster::questions(world)
        .iter()
        .any(|q| q.root == Some(agent))
    {
        return Err(format!(
            "Agent {number} or a sub-agent has an open question. Answer it or stop the work before closing."
        ));
    }
    // A just-sent prompt may not have started a turn yet. A typed close
    // command itself is already decided at the command gate.
    let mut pending = world.query_filtered::<(&ForAgent, &Decision), (Without<Outcome>, Without<Settled>, Without<SupersededBy>)>();
    if busy_roots(world).contains(&agent)
        || pending
            .iter(world)
            .any(|(of, decision)| !decision.is_decided() && root(world, of.0) == Some(agent))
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
    // Even a later root with the same AgentId cannot inherit this address.
    if let Some(slot) = world.resource_mut::<Seats>().0.get_mut(number - 1) {
        *slot = None;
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

/// Send literal work without changing the view or interpreting slash commands.
pub fn send(world: &mut World, agent: Entity, text: &str) -> Result<(), &'static str> {
    if root(world, agent) != Some(agent) {
        return Err("not a live orchestrator");
    }
    if text.trim().is_empty() {
        return Err("no text was given");
    }
    if crate::roster::questions(world).iter().any(|q| {
        q.agent == Some(agent)
            && world
                .get::<Ask>(q.entity)
                .is_some_and(|ask| ask.free_text && !ask.inline)
    }) {
        return Err("answer the open question with answer_question first");
    }
    world.trigger(Deliver::new(agent, text, DeliveryMode::Steer).literal());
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

use rig_tui::{
    AppKeyBindingsExt, AppStatus, AppStatusPartsExt, KeyBinding, Side, StatusItem, StatusSystems,
    Tone,
};

#[derive(Resource, Default, serde::Deserialize, Clone)]
#[serde(default, deny_unknown_fields)]
struct Keys {
    next: Option<String>,
    prev: Option<String>,
    close: Option<String>,
}

const BAR: StatusItem = StatusItem::new("workspaces", Side::Left, 1, 24).shrinks_to(12);

fn install_bar(app: &mut App) {
    let keys = app.world().resource::<Keys>().clone();
    for (action, key) in [
        ("prev", keys.prev.as_deref().unwrap_or("f6")),
        ("next", keys.next.as_deref().unwrap_or("f7")),
        ("close", keys.close.as_deref().unwrap_or("f9")),
    ] {
        if key.is_empty() {
            continue;
        }
        match key.parse::<rig_tui::Keys>() {
            Ok(binding) => {
                let bound = app.add_key_binding(
                    KeyBinding::new(binding, format!("Workspace: {action}")),
                    rig_tui::run_command(format!("orchestrator {action}")),
                );
                if bound.is_some() && action == "close" && key == "f9" {
                    use rig_tui::{AppKeyHintsExt, KeyHint};
                    app.add_key_hint(KeyHint::new("F9 close agent", 5));
                }
            }
            Err(why) => {
                app.world_mut()
                    .write_message(Notice::error(None, format!("workspaces.{action}: {why}")));
            }
        }
    }
    app.init_resource::<rig_tui::AgentPositions>()
        .init_resource::<AppStatus>()
        .add_status_part(&BAR, "Workspace numbers, activity and open questions")
        .add_systems(PostUpdate, show_bar.in_set(StatusSystems::Show));
}

/// The work link stays with the agent through handoff to its inbox.
pub(crate) fn background(world: &World, agent: Entity) -> bool {
    world
        .get::<AgentWork>(agent)
        .into_iter()
        .flat_map(AgentWork::iter)
        .any(|call| {
            world
                .get::<Detached>(call)
                .is_some_and(|d| d.agent() == agent)
                || (world
                    .get::<BackgroundResult>(call)
                    .is_some_and(|r| r.agent() == agent)
                    && world.get::<Settled>(call).is_none())
        })
}

/// StopTurn targets the same tree the activity indicator describes. A second
/// stop can force the cleanup of a cancelled handler that is still draining.
pub(crate) fn busy_roots(world: &mut World) -> std::collections::HashSet<Entity> {
    let mut agents = world.query_filtered::<Entity, With<Agent>>();
    let mut drains = world.query::<&Draining>();
    agents
        .iter(world)
        .filter(|&e| world.get::<ActiveTurn>(e).is_some() || background(world, e))
        .chain(drains.iter(world).filter_map(Draining::agent))
        .filter_map(|agent| root(world, agent))
        .collect()
}

pub(crate) fn bar(world: &mut World) -> String {
    let live = roots(world);
    if live.len() < 2 {
        return String::new();
    }
    let shown = world.resource::<ShownAgent>().0;
    let current = selected(world);
    let open = crate::roster::questions(world);
    let busy = busy_roots(world);
    let mut labels = Vec::new();
    for (number, entity) in live {
        let name = world.get::<Name>(entity).map_or("agent", Name::as_str);
        let name: String = name.chars().filter(|c| !c.is_control()).take(12).collect();
        let mut label = format!("{number}:{name}");
        if Some(entity) == current && shown != current {
            label.push_str("/child");
        }
        if busy.contains(&entity) {
            label.push('●');
        }
        for q in open.iter().filter(|q| q.root == Some(entity)) {
            label.push('?');
            label.push_str(&q.id);
        }
        labels.push(if Some(entity) == current {
            format!("[{label}]")
        } else {
            label
        });
    }
    labels.join(" ")
}

fn show_bar(world: &mut World) {
    let text = bar(world);
    let mut status = world.resource_mut::<AppStatus>();
    let current = status.0.iter().find(|item| item.name == BAR.name);
    if current.map_or(!text.is_empty(), |item| item.text != text) {
        status.0.show(BAR.says(text, Tone::Plain));
    }
}
