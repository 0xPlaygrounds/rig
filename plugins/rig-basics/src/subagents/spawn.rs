//! How a subagent is spawned: a [`SpawnSubagent`] request moves through the
//! stages like any effect, so plugins shape it in Prepare and refuse or
//! hold it in Gate, and this plugin spawns the agent when it starts.

use bevy_ecs::lifecycle::HookContext;
use bevy_ecs::query::QueryData;
use bevy_ecs::world::DeferredWorld;
use rig_core::effect::EffectKind;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::join::Join;
use super::tools::{MESSAGE, WAIT};
use super::{
    Awaiting, Environment, Helper, Lifecycle, ORIGIN, Peers, SubagentsPlugin, Subtask, answered,
    refused,
};
use rig_ecs::session_log::Never;
use rig_harness::prelude::*;

/// The kind of a [`SpawnSubagent`] effect in the record.
pub const SUBAGENT: &str = "subagent";

/// A request to spawn an agent for its parent (the [`ForAgent`]): an open
/// effect of kind [`SUBAGENT`], recorded with the new agent's id. Prepare
/// systems edit it (`Query<&mut SpawnSubagent, Added<Admitted>>`), Gate
/// systems refuse or hold it, and at Start
/// [`SubagentsPlugin`](super::SubagentsPlugin) spawns the agent, answers
/// with its id and inserts [`SpawnedAgent`]. A `task` call makes one as its
/// child (`ChildOf`); a plugin spawns one for agents of its own, such as
/// the sides of a debate.
///
/// Each setting left `None` is the parent's, as a [`Spawner`] gives it,
/// and so is the [`Environment`]. A task's subagent has
/// `message` and `wait`, to reach the agents it works with, whenever its
/// parent has them: never a tool its parent lacks.
#[derive(Component, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[component(on_add = record_request)]
#[require(Name = Name::new(SUBAGENT))]
pub struct SpawnSubagent {
    /// A short title that names the agent, such as a task's.
    pub title: String,
    /// Its first message, sent from its parent once it is spawned; it
    /// stays idle without one. A task's brief.
    pub brief: String,
    /// What it is to its parent.
    pub role: Role,
    /// A catalog model as `vendor/model`.
    pub model: Option<String>,
    /// An effort, such as `low`, which becomes the agent's reasoning
    /// setting.
    pub effort: Option<String>,
    /// The tools it may use, from its parent's.
    pub tools: Option<Vec<String>>,
    /// An existing absolute local directory for the new agent's [`WorkDir`].
    /// A parent with a `WorkDir` may only pass it down by leaving this unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    /// Its own system prompt.
    pub system_prompt: Option<String>,
    /// What it must know of its environment that it cannot see, its
    /// [`Environment`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub environment: Option<String>,
    /// For a task: it may `message` and `wait` for its siblings started with
    /// `peers`, and they for it.
    pub peers: bool,
    /// For a helper: it does one job ([`once`](Self::once)).
    #[serde(default)]
    pub once: bool,
    /// The new agent's id, a fresh one when `None`; refused when an agent
    /// has it. A replay gives the recorded agent's, so what names the
    /// agent (a task's answer, a `wait`) reads as it was recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<AgentId>,
    /// What other plugins carry on the request, such as the arguments they
    /// added to `task`'s parameters (`ToolDef`), which a `task` call puts
    /// here by name; read it in Prepare or Review. Recorded with the rest.
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub extra: Map<String, Value>,
}

/// What a spawned agent is to its parent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// It works on a task for its parent and reports on it, as `task`
    /// starts one: it has a [`Subtask`] and a [`Lifecycle`], is told its
    /// role, and its parent can `message` it.
    #[default]
    Task,
    /// It works for the plugin that spawned it, which talks to it: it has a
    /// [`Helper`], reports to no one, and `message` cannot reach it.
    Helper,
}

impl SpawnSubagent {
    /// A subagent working on the task `title`, briefed with `brief`.
    pub fn task(title: impl Into<String>, brief: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            brief: brief.into(),
            ..Self::default()
        }
    }

    /// A helper named `title`, idle until it is sent a message.
    pub fn helper(title: impl Into<String>) -> Self {
        Self {
            role: Role::Helper,
            ..Self::task(title, "")
        }
    }

    /// The same request, briefed with `brief`.
    #[must_use]
    pub fn brief(self, brief: impl Into<String>) -> Self {
        Self {
            brief: brief.into(),
            ..self
        }
    }

    /// The same request for a helper that does one job: it retires when
    /// its first turn ends, so it is despawned and a restart does not
    /// bring it back. Read its answer in an `On<Add<Settled>>` observer of
    /// that turn. A [`Role::Task`] subagent ignores it: it lives on for
    /// its parent's follow-ups.
    #[must_use]
    pub fn once(self) -> Self {
        Self { once: true, ..self }
    }

    /// The same request, with the system prompt `prompt`.
    #[must_use]
    pub fn system_prompt(self, prompt: impl Into<String>) -> Self {
        Self {
            system_prompt: Some(prompt.into()),
            ..self
        }
    }
}

/// On a helper that does one job ([`SpawnSubagent::once`]); a fork of it
/// goes on.
#[derive(Component, Reflect, Clone, Copy, Debug, Default)]
#[reflect(Component, Saved(Never), Default, Clone, Debug)]
pub(super) struct Once;

/// On an answered [`SpawnSubagent`]: the agent it spawned.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpawnedAgent(pub Entity);

/// On a [`SpawnSubagent`] a `task` call made: the request it opens, by
/// its asker and the call's place, which the report names.
#[derive(Component)]
pub(super) struct TaskCall {
    pub(super) id: RequestId,
    /// The model or tool defaults to mention on refusal.
    pub(super) defaulted: bool,
    pub(super) join: Option<Entity>,
}

/// On a subagent just spawned: its first message, sent once the other
/// subagents spawned with it are there too, so that it names its peers.
#[derive(Component)]
pub(super) struct Brief(pub(super) Deliver, pub(super) Option<Entity>);

pub(super) fn add(app: &mut App) {
    app.keeps_saved::<Once>()
        .add_observer(spawn_requested)
        .add_observer(follow_successor::<SpawnSubagent>)
        .add_observer(follow_successor::<TaskCall>)
        .add_observer(answer_task)
        .add_observer(despawn_open_children::<TaskCall>)
        .add_observer(retire_once);
}

/// Makes the request an open effect the kernel records.
fn record_request(mut world: DeferredWorld, context: HookContext) {
    if let Some(request) = world.get::<SpawnSubagent>(context.entity) {
        let effect = open_effect(request);
        world
            .commands()
            .entity(context.entity)
            .insert_if_new(effect);
    }
}

/// The open effect of `request`.
fn open_effect(request: &SpawnSubagent) -> EffectRequest {
    let kind = EffectKind::Custom {
        kind: SUBAGENT.into(),
        payload: serde_json::to_value(request).unwrap_or_default(),
    };
    EffectRequest {
        kind,
        handler: None,
    }
}

/// The parent of a request.
#[derive(QueryData)]
struct Parent {
    id: &'static AgentId,
    access: &'static ToolAccess,
    confined: Has<WorkDir>,
    model: Option<&'static ModelChoice>,
    environment: Option<&'static Environment>,
}

/// Spawns the agent of a request that started, and answers the request
/// with its id, or with why none was spawned.
fn spawn_requested(
    started: On<Add<Started>>,
    mut requests: Query<(
        &SpawnSubagent,
        &ForAgent,
        &Effect,
        Option<&TaskCall>,
        &mut Decision,
    )>,
    parents: Query<Parent>,
    callers: Query<&ForAgent, ToolCalls>,
    workspace: Res<ProjectWorkspace>,
    tools: Query<&ToolDef>,
    wake: Res<Wake>,
    me: Option<Res<PluginEntity<SubagentsPlugin>>>,
    mut spawner: Spawner,
    mut commands: Commands,
) {
    let entity = started.entity;
    let Ok((request, &ForAgent(parent), effect, task, mut decision)) = requests.get_mut(entity)
    else {
        return;
    };
    commands.entity(entity).insert(open_effect(request));
    let mut refuse = |why: String| {
        decision.decide(Decider::plugin(ORIGIN), Outcome::refused(why));
    };
    let Ok(from) = parents.get(parent) else {
        return refuse("its parent is not an agent".to_owned());
    };
    let joining = task.and_then(|task| task.join);
    if let Some(call) = joining
        && !callers.get(call).is_ok_and(|of| of.0 == parent)
    {
        return refuse("A joined task cannot change its parent".into());
    }
    if joining.is_some() && request.role != Role::Task {
        return refuse("A joined task must return a report".into());
    }
    let briefless = request.role == Role::Task && request.brief.trim().is_empty();
    if request.title.trim().is_empty() || briefless {
        return refuse(
            "the title and brief (`task`'s `description` and `prompt`) must not be empty"
                .to_owned(),
        );
    }
    if from.model.is_none() && request.model.is_none() {
        return refuse("You have no model to give the subagent; name one in `model`".to_owned());
    }
    let dir = request.cwd.as_deref().map(std::path::Path::new);
    if let Some(dir) = dir {
        if from.confined {
            return refuse("Omit `cwd` to inherit your assigned working directory".to_owned());
        }
        if !dir.is_absolute() || workspace.0.host_for(dir).is_some() {
            return refuse("`cwd` must be an absolute local path".to_owned());
        }
        match workspace.0.stat(dir) {
            Ok(rig_tools::workspace::Stat::Dir) => {}
            Ok(_) => return refuse(format!("`cwd` is not a directory: {}", dir.display())),
            Err(error) => return refuse(format!("Cannot check `cwd` {}: {error}", dir.display())),
        }
    }
    // A task's subagent also has `message` and `wait` when its parent keeps them.
    let mut named = request.tools.clone();
    if request.role == Role::Task
        && let Some(names) = &mut named
    {
        for tool in [MESSAGE, WAIT] {
            if from.access.keeps(tool)
                && !names.iter().any(|name| name == tool)
                && tools.iter().any(|def| def.0.name.as_str() == tool)
            {
                names.push(tool.to_owned());
            }
        }
    }
    let id = request.id.clone().unwrap_or_default();
    let spec = AgentSpec {
        name: String::new(),
        id: Some(id.clone()),
        model: request.model.clone(),
        effort: request.effort.clone(),
        tools: named,
        system_prompt: request.system_prompt.clone(),
        under: Some(effect.id()),
    };
    let mut child = match spawner.spawn(Origin::ChildOf(parent), spec) {
        Ok(child) => child,
        Err(why) => return refuse(why.to_string()),
    };
    if let Some(dir) = dir {
        child.insert(WorkDir(dir.to_owned()));
    }
    child.insert(AgentTitle(request.title.trim().to_owned()));
    let asked = match request.role {
        Role::Task => {
            child.insert((Subtask, Lifecycle::Working));
            child.insert_if(Peers, || request.peers);
            let asked = match task {
                Some(call) => call.id.clone(),
                None => RequestId(format!("{SUBAGENT}-{}", effect.id())),
            };
            if let Some(call) = joining {
                commands.entity(call).try_insert((
                    super::Awaits(child.id()),
                    Join {
                        request: asked.clone(),
                        worker: id.clone(),
                        spawned: false,
                        result: None,
                    },
                ));
            }
            Some(Awaiting::ask(&mut commands, parent, &id, asked))
        }
        Role::Helper => {
            child.insert(Helper);
            child.insert_if(Once, || request.once);
            None
        }
    };
    let brief = request.brief.trim();
    if !brief.is_empty() {
        let author = Author::agent(from.id.clone(), asked);
        let brief = Deliver::new(child.id(), brief, DeliveryMode::Queue);
        let mut brief = brief.with_author(author);
        if joining.is_some() {
            brief.message.text_mut().push_str("\n\nYour parent is blocked on this report. Do not wait on it. Report any blockers in your final answer.");
        }
        child.insert(Brief(brief, joining));
    }
    let environment = request.environment.as_deref().map(str::trim);
    let environment = environment.or(from.environment.map(|known| known.0.as_str()));
    if let Some(environment) = environment.filter(|known| !known.is_empty()) {
        child.insert(Environment(environment.to_owned()));
    }
    if let Some(me) = me {
        child.insert(ProvidedBy(me.entity()));
    }
    let child = child.id();
    wake.wake();
    commands.entity(entity).insert(SpawnedAgent(child));
    decision.decide(
        Decider::plugin(ORIGIN),
        Outcome::custom(serde_json::json!({ "agent": id.0 })),
    );
}

/// Answers the `task` call whose request settled: with the subagent it
/// started, or with why none did.
fn answer_task(
    settled: On<Add<Settled>>,
    requests: Query<(
        &SpawnSubagent,
        &Outcome,
        &ChildOf,
        &ForAgent,
        &TaskCall,
        Option<&SpawnedAgent>,
    )>,
    agents: Query<(&AgentId, &ReasoningSetting)>,
    mut calls: Query<(&mut Decision, Option<&mut Join>), ToolCalls>,
) {
    let Ok((request, outcome, of, &ForAgent(parent), task, agent)) = requests.get(settled.entity)
    else {
        return;
    };
    let child = agent.and_then(|agent| agents.get(agent.0).ok());
    // A model of its own and no effort: its model's default, said, as it is
    // not the effort the parent works at.
    let reset = request.model.is_some() && request.effort.is_none();
    let effort = match (child, agents.get(parent).ok()) {
        (Some((_, child)), Some((_, yours))) if reset && child != yours => {
            " Its effort is its model's default, as its model differs from yours; give \
             `effort` to choose one."
        }
        _ => "",
    };
    let output = match (&outcome.0, child.map(|(id, _)| id)) {
        (Ok(_), Some(id)) => answered(format!(
            "Started subagent `{}` on \"{}\". It works in the background; its report will \
             arrive as a message when it is done. Continue it with `message`; /agents shows \
             it.{effort}",
            id.short(),
            request.title.trim(),
        )),
        (Err(report), _) => refused(format!(
            "{}.{} No subagent was started; fix the call and send it again.",
            report.message.trim_end_matches('.'),
            match task.defaulted {
                true =>
                    " It had the default model or tools of [subagents] in settings.toml; \
                         name `model` and `tools` to choose others.",
                false => "",
            }
        )),
        (Ok(_), None) => refused("No subagent was started.".to_owned()),
    };
    if let Ok((mut call, join)) = calls.get_mut(of.parent()) {
        if task.join.is_some() && outcome.0.is_ok() && child.is_some() {
            let Some(mut join) = join else {
                call.decide(
                    Decider::plugin(ORIGIN),
                    refused("The joined worker is unavailable.".into()),
                );
                return;
            };
            join.spawned = true;
            if let Some(result) = join.result.take() {
                call.decide(Decider::plugin(ORIGIN), result);
            }
        } else {
            call.decide(Decider::plugin(ORIGIN), output);
        }
    }
}

/// Retires a helper that does one job when its turn ends.
fn retire_once(
    settled: On<Add<Settled>>,
    turns: Query<&ForAgent, With<Turn>>,
    once: Query<(), With<Once>>,
    mut commands: Commands,
) {
    if let Ok(&ForAgent(agent)) = turns.get(settled.entity)
        && once.contains(agent)
    {
        commands.trigger(Retire { entity: agent });
    }
}
