//! `/agents` lists active work; `/agents --all` includes history. Each agent is under the
//! agent that spawned it, with its number if it has one, marked when it is current or a fork, with the
//! [`AgentColumn`]s other plugins add to its line. Picking one, or
//! `/agents <id>`, shows it and makes its top-level agent the session's
//! current one (the harness's `CurrentAgent`), which a resumed session
//! shows again. [`AgentPickerPlugin`] is off by default; the plugins that
//! make more than one agent add it.
//!
//! ```
//! use rig_basics::agent_picker::{AgentColumn, ColumnOf};
//! use rig_harness::prelude::*;
//!
//! /// Shows on each agent's line that it is on call.
//! fn on_call(added: On<Add<Agent>>, mut commands: Commands) {
//!     commands.spawn((AgentColumn::new("on-call", "on call"), ColumnOf(added.entity)));
//! }
//! ```

use std::fmt::Write as _;

use crate::sessions::forks::tree::family;
use crate::subagents::Lifecycle;
use bevy_ecs::query::QueryData;
use bevy_ecs::system::SystemParam;
use rig_core::conversation::{TurnEnd, short_id};
use rig_ecs::agent::{ActiveTurn, Agent, AgentId, Conversation, Notice, Spawned, SpawnedBy};
use rig_ecs::commands::{AppCommandsExt, CommandArgs};
use rig_ecs::fork::ForkedFrom;
use rig_ecs::model::ModelChoice;
use rig_harness::pick::{Highlighted, PickItem, Picker};
use rig_harness::prelude::{
    Activity, AppPluginExt, CurrentAgentPlugin, CurrentAgentSystems, MainAgentQuery, ShownAgent,
    WorkDir, main_agent,
};
use rig_harness::roster::{ORCHESTRATOR_SEAT, Seats};

use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use bevy_reflect::prelude::*;

/// `/agents`.
#[derive(Default)]
pub struct AgentPickerPlugin;

impl Plugin for AgentPickerPlugin {
    fn build(&self, app: &mut App) {
        app.ensure_plugin(CurrentAgentPlugin)
            .init_resource::<BranchGrouping>();
        app.add_command(
            "agents",
            "Pick active work; /agents --all includes history; /agents <id> shows one",
            agents,
        );
        let relist = relist
            .run_if(any_with_component::<AgentList>)
            .after(CurrentAgentSystems);
        #[cfg(feature = "tui")]
        let relist = relist.before(rig_tui::ChoiceSystems);
        app.add_systems(Update, relist);
    }
}

/// A column of an agent's line in `/agents`, such as what it spent or why
/// it waits: spawn one with a [`ColumnOf`] the agent and keep its `text`
/// current. Columns follow the agent's name, model and state, by `tag`;
/// an empty `text`, or Bevy's `Disabled` on the entity, leaves one out.
#[derive(Component, Reflect, Clone, Debug, Default, PartialEq, Eq)]
#[reflect(Component, Clone, Debug, Default)]
pub struct AgentColumn {
    /// What it is, and what sorts it, such as `spent`.
    pub tag: String,
    /// What the line shows.
    pub text: String,
}

impl AgentColumn {
    /// `text` in an agent's line, sorted by `tag`.
    pub fn new(tag: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            tag: tag.into(),
            text: text.into(),
        }
    }
}

/// On an [`AgentColumn`]: the agent whose line it is in. Despawning the
/// agent despawns it; a restored agent is a new entity, so a plugin
/// spawns its columns again.
#[derive(Component, Reflect, Debug)]
#[reflect(Component)]
#[relationship(relationship_target = AgentColumns)]
pub struct ColumnOf(pub Entity);

/// The [`AgentColumn`]s of this agent.
#[derive(Component, Reflect, Debug)]
#[reflect(Component)]
#[relationship_target(relationship = ColumnOf, linked_spawn)]
pub struct AgentColumns(Vec<Entity>);

/// Shows `agent` in the front the user uses, and makes it the
/// [`ShownAgent`] in any app.
pub(crate) fn show(agent: Entity, commands: &mut Commands) {
    #[cfg(feature = "tui")]
    commands.trigger(rig_tui::ShowAgent { entity: agent });
    commands.queue(move |world: &mut World| {
        if let Some(mut shown) = world.get_resource_mut::<ShownAgent>() {
            shown.set_if_neq(ShownAgent(Some(agent)));
        }
    });
}

/// An agent as `/agents` lists it.
#[derive(QueryData)]
struct Listed {
    entity: Entity,
    id: &'static AgentId,
    name: &'static Name,
    model: Option<&'static ModelChoice>,
    busy: Has<ActiveTurn>,
    activity: Option<&'static Activity>,
    lifecycle: Option<&'static Lifecycle>,
    dir: Option<&'static WorkDir>,
    from: Option<&'static ForkedFrom>,
    columns: Option<&'static AgentColumns>,
    conversation: Option<&'static Conversation>,
}

#[derive(Resource, Default)]
pub(crate) struct BranchGrouping(pub bool);

/// The spawn tree and the columns of the agents in it.
#[derive(SystemParam)]
struct Agents<'w, 's> {
    agents: Query<'w, 's, Listed, With<Agent>>,
    grouping: Res<'w, BranchGrouping>,
    seats: Option<Res<'w, Seats>>,
    main: MainAgentQuery<'w, 's>,
    columns: Query<'w, 's, &'static AgentColumn>,
    spawned: Query<'w, 's, &'static Spawned>,
    parents: Query<'w, 's, &'static SpawnedBy>,
}

impl Agents<'_, '_> {
    fn state(&self, agent: &ListedItem<'_, '_>, working: bool) -> String {
        if let Some(activity) = agent.activity.filter(|activity| activity.is_busy()) {
            return activity.to_string();
        }
        let end = agent
            .conversation
            .and_then(|all| all.turns().next_back()?.1.end);
        match agent.lifecycle {
            Some(Lifecycle::WaitingOn(other)) => self.agents.get(*other).map_or_else(
                |_| "waiting".to_owned(),
                |other| format!("waiting on {}", other.id.short()),
            ),
            Some(Lifecycle::Working) => "working".to_owned(),
            _ if working => "working".to_owned(),
            _ if matches!(end, Some(TurnEnd::Failed { .. })) => "failed".to_owned(),
            Some(Lifecycle::Finished(_)) => "finished".to_owned(),
            None => "idle".to_owned(),
        }
    }

    /// A line per agent, top-level agents by id with the agents each
    /// spawned below it, and the position of `agent`'s line.
    fn items(
        &self,
        agent: Option<Entity>,
        all: bool,
        highlighted: Option<&str>,
    ) -> (Vec<PickItem>, usize) {
        let main = main_agent(&self.main);
        let mut roots: Vec<_> = (self.agents.iter())
            .filter(|agent| !self.parents.contains(agent.entity))
            .collect();
        // In the agent bar's order, where they have numbers.
        let number = |id| self.seats.as_ref().and_then(|seats| seats.number(id));
        let place = |id| match number(id) {
            Some(ORCHESTRATOR_SEAT) => 0,
            number => number.unwrap_or(usize::MAX),
        };
        roots.sort_by(|a, b| (place(a.id), &a.id.0).cmp(&(place(b.id), &b.id.0)));
        let mut branches = std::collections::HashMap::new();
        // Walk up from live work rather than scanning every subtree for every row.
        // Keep the path to the reader and the highlighted row too: finishing a
        // turn must not change what Enter will open under the user's cursor.
        let path = |entity| std::iter::once(entity).chain(self.parents.iter_ancestors(entity));
        let mut working = std::collections::HashSet::new();
        let mut pinned: std::collections::HashSet<_> = agent.into_iter().flat_map(path).collect();
        for row in &self.agents {
            if row.busy
                || row.activity.is_some_and(Activity::is_busy)
                || matches!(
                    row.lifecycle,
                    Some(Lifecycle::Working | Lifecycle::WaitingOn(_))
                )
            {
                for entity in path(row.entity) {
                    if !working.insert(entity) {
                        break; // Its ancestors are already marked too.
                    }
                }
            }
            if highlighted == Some(row.id.0.as_str()) {
                pinned.extend(path(row.entity));
            }
        }
        let visible = |entity| all || working.contains(&entity) || pinned.contains(&entity);
        if self.grouping.0 && !all {
            for root in &roots {
                let (owner, _) = branches
                    .entry(family(root.id, root.from))
                    .or_insert((root.entity, 0usize));
                if Some(root.entity) == main || (Some(*owner) != main && root.from.is_none()) {
                    *owner = root.entity;
                }
            }
            roots.retain(|root| {
                // One in the agent bar is an agent of its own.
                if number(root.id).is_none()
                    && let Some((owner, count)) = branches.get_mut(family(root.id, root.from))
                    && *owner != root.entity
                    && !working.contains(&root.entity)
                {
                    *count += 1;
                    return false;
                }
                true
            });
        }
        let listed = roots.iter().flat_map(|root| {
            std::iter::once(root.entity).chain(
                self.spawned
                    .iter_descendants_depth_first(root.entity)
                    .filter(|&child| visible(child)),
            )
        });
        let (mut items, mut selected) = (Vec::new(), 0);
        for listed in listed.filter_map(|listed| self.agents.get(listed).ok()) {
            if Some(listed.entity) == agent {
                selected = items.len();
            }
            let depth = self.parents.iter_ancestors(listed.entity).count();
            let model = listed.model.map_or("no model", |model| model.0.as_str());
            let state = self.state(&listed, working.contains(&listed.entity));
            let number = number(listed.id).map_or_else(String::new, |n| format!("{n}:"));
            let mut label = format!(
                "{:indent$}{number}{} {} · {model} · {state}",
                "",
                listed.name,
                listed.id.short(),
                indent = depth * 2,
            );
            if Some(listed.entity) == main {
                label.push_str(" · current");
            }
            if let Some(from) = listed.from.and_then(|from| from.agents().next()) {
                let _ = write!(label, " · fork of {}", short_id(from));
            }
            let mut own: Vec<&AgentColumn> = (listed.columns.into_iter())
                .flat_map(|of| of.iter())
                .filter_map(|column| self.columns.get(column).ok())
                .filter(|column| !column.text.is_empty())
                .collect();
            own.sort_by(|a, b| a.tag.cmp(&b.tag));
            for column in own {
                label.push_str(" · ");
                label.push_str(&column.text);
            }
            if let Some(&(owner, count)) = branches.get(family(listed.id, listed.from))
                && owner == listed.entity
                && count != 0
            {
                let noun = if count == 1 { "branch" } else { "branches" };
                let _ = write!(label, " · {count} {noun} (/tree)");
            }
            if let Some(dir) = listed.dir {
                let _ = write!(label, " · {}", dir.0.display());
            }
            items.push(PickItem::new(label, format!("agents {}", listed.id.0)));
        }
        (items, selected)
    }
}

/// On the picker `/agents` opened, whose lines follow the agents.
#[derive(Component)]
struct AgentList {
    all: bool,
}

/// Resolve only among agents the caller may address. An exact id wins even
/// when it is also a prefix. On ambiguity return the matching full ids.
pub(crate) fn resolve<'a, T>(
    wanted: &str,
    candidates: impl Iterator<Item = (T, &'a AgentId)>,
) -> Result<Option<T>, Vec<&'a str>> {
    let mut found = None;
    let mut ids = Vec::new();
    for (item, id) in candidates {
        if id.0 == wanted {
            return Ok(Some(item));
        }
        if id.0.starts_with(wanted) {
            ids.push(id.0.as_str());
            found = Some(item);
        }
    }
    if ids.len() > 1 { Err(ids) } else { Ok(found) }
}

/// `/agents`: picks an agent to show, each listed under the agent that
/// spawned it, marked when it is current or a fork, with its
/// [`AgentColumn`]s, or shows the one whose id starts with the argument.
fn agents(
    In(args): In<CommandArgs>,
    agents: Agents,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    let all = args.args == "--all";
    if !all && !args.args.is_empty() {
        let candidates = agents.agents.iter().map(|a| (a.entity, a.id));
        let why = match resolve(&args.args, candidates) {
            Ok(Some(agent)) => return show(agent, &mut commands),
            Ok(None) => format!("No agent's id starts with `{}`.", args.args),
            Err(ids) => format!("Ambiguous agent id. Choose one of: {}.", ids.join(", ")),
        };
        notices.write(Notice::error(args.agent, why));
        return;
    }
    let (items, selected) = agents.items(Some(args.agent), all, None);
    let title = if all {
        "Show an agent · all"
    } else {
        "Show an agent · /agents --all for history"
    };
    commands.spawn((
        Picker {
            items,
            selected,
            ..Picker::new(title).for_agent(args.agent)
        },
        AgentList { all },
    ));
}

/// Keeps the lines of an open `/agents` picker current, such as an agent's
/// state once its turn ended, before the terminal view finds its
/// selection again.
fn relist(mut lists: Query<(&mut Picker, &AgentList, Option<&Highlighted>)>, agents: Agents) {
    for (mut picker, list, highlighted) in &mut lists {
        let id = highlighted
            .and_then(|at| picker.items.get(at.0))
            .and_then(|item| item.command.strip_prefix("agents "));
        let (items, _) = agents.items(picker.agent, list.all, id);
        if picker.items != items {
            picker.items = items;
        }
    }
}

#[cfg(test)]
mod tests;
