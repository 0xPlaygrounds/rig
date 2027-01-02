//! Optional tools for working with other agents, Rig commands and the terminal.
//! Use `/controls agents on`, `/controls rig on` or `/controls screen on`.

use std::time::Instant;

use rig_harness::companion::Companion;
use rig_harness::prelude::*;
use rig_harness::rig_ecs::turn::BackgroundWork;
use serde_json::Value;

use crate::multiplexer::roster;
use crate::multiplexer::{self, MultiplexerPlugin};

pub mod tools;

/// Installs the agent bar and three independently granted sets of tools.
#[derive(Default)]
pub struct OrchestratorPlugin;

impl Plugin for OrchestratorPlugin {
    fn build(&self, app: &mut App) {
        rig_harness::load::<MultiplexerPlugin>(app, "rig-basics", "");
        app.add_setting::<OrchestratorSettings>("orchestrator");
        install(app);
    }

    fn finish(&self, app: &mut App) {
        // The owner's held terminal can be out of sight or attached by a different client.
        let held = app
            .world()
            .get_resource::<Invoked>()
            .is_some_and(|run| run.args.has_flag("node-owner"));
        if !held && app.runs_front(rig_tui::FRONT) {
            app.insert_resource(Screen);
        }
    }
}

/// The author of reports about delegated work.
pub const NAME: &str = "controls";
const ANSWER: usize = 4000;

/// The user's key to talk went down or up, at this time. What has the
/// key writes it, such as the fox, and voice acts on it.
#[derive(Message, Clone, Copy, Debug, PartialEq, Eq)]
pub enum TalkKey {
    Down(Instant),
    Up(Instant),
}

/// Whom the microphone is open to, if it is: as the recording itself has it, or
/// the agent on a call. Set by voice alone.
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq)]
pub struct Listening(pub Option<Companion>);

/// There while something listens to [`TalkKey`]. Set by voice alone.
#[derive(Resource, Clone, Copy, Debug, Default)]
pub struct CanTalk;

/// On a message that the user spoke, until they turn to another agent: its
/// answer is spoken.
#[derive(Component)]
pub struct Spoken;

/// This run draws its terminal view, which the tools for the screen need.
#[doc(hidden)]
#[derive(Resource)]
pub struct Screen;

#[derive(Component, Reflect, Clone, Copy, Debug, Default)]
#[reflect(Component, Saved, Default, Clone, Debug)]
struct Controls {
    agents: bool,
    rig: bool,
    screen: bool,
}

#[derive(Resource, Default, serde::Deserialize, schemars::JsonSchema)]
#[serde(default, deny_unknown_fields)]
struct OrchestratorSettings {
    /// Give the first agent all three control sets in a new session. Defaults to true.
    controls: Option<bool>,
    /// Its model, as vendor/model. An explicit --model wins.
    model: Option<String>,
}

impl Controls {
    const ALL: Self = Self {
        agents: true,
        rig: true,
        screen: true,
    };

    fn allows(self, name: &str, screen: bool) -> bool {
        match name {
            "look" | "type_text" | "press_keys" | "switch_agent" => self.screen && screen,
            "run_command" | "list_commands" => self.rig,
            "list_agents" | "new_agent" | "close_agent" | "rename_agent" | "send_prompt"
            | "stop_turn" | "read_conversation" | "agent_status" | "answer_question" => self.agents,
            _ => false,
        }
    }
}

fn controls(In(args): In<CommandArgs>, world: &mut World) {
    let agent = args.agent;
    let mut sets = world.get::<Controls>(agent).copied().unwrap_or_default();
    let words: Vec<_> = args.args.split_whitespace().collect();
    match words.as_slice() {
        [] => (),
        [group, state @ ("on" | "off")] if matches!(*group, "agents" | "rig" | "screen") => {
            let on = *state == "on";
            match *group {
                "agents" => sets.agents = on,
                "rig" => sets.rig = on,
                _ => sets.screen = on,
            }
            world.entity_mut(agent).insert(sets);
            multiplexer::keep_unused(world);
        }
        _ => {
            world.write_message(Notice::error(
                agent,
                "Use /controls agents|rig|screen on|off.",
            ));
            return;
        }
    }
    let state = |on| if on { "on" } else { "off" };
    let text = format!(
        "Agents: {}, this Rig: {}, this screen: {}.",
        state(sets.agents),
        state(sets.rig),
        if sets.screen && !world.contains_resource::<Screen>() {
            "granted but unavailable here"
        } else {
            state(sets.screen)
        }
    );
    world.write_message(Notice::info(agent, text));
}

fn install(app: &mut App) {
    app.register_type::<Controls>()
        .register_type::<Resuming>()
        .add_command(
            "controls",
            "Tool sets for this agent: /controls [agents|rig|screen on|off]",
            controls,
        )
        .add_message::<TalkKey>()
        .init_resource::<Listening>()
        .init_resource::<Resuming>()
        .add_observer(brief)
        .add_observer(keep_team)
        .add_systems(
            First,
            start.run_if(bevy_ecs::schedule::common_conditions::run_once),
        )
        .add_observer(tell_turn_end)
        .add_observer(tell_failed_rebuild)
        .add_systems(PostStartup, resume)
        .add_systems(AgentPass, hide_tools.in_set(PrepareSystems::Edit))
        .add_systems(
            Update,
            (
                answer_calls.run_if(any_with_component::<Asked>),
                tell_questions.run_if(any_with_component::<Ask>),
            )
                .chain()
                .after(CurrentAgentSystems)
                .before(rig_tui::ChoiceSystems),
        );
    let mut names = Vec::new();
    for tool in tools::definitions() {
        let name = tool.name.to_string();
        let mut registered = app.world_mut().query::<&ToolDef>();
        let taken = |def: &ToolDef| def.0.name.as_str() == name;
        if registered.iter(app.world()).any(taken) {
            let why =
                format!("Agent controls go without `{name}`: another plugin's tool has its name.");
            app.world_mut().write_message(Notice::warn(None, why));
            continue;
        }
        app.add_open_tool(&name, &tool.description, ToolOptions::default(), on_call);
        // Its parameters are a table here, not a type to derive them from.
        let mut registered = app.world_mut().query::<&mut ToolDef>();
        for mut def in registered.iter_mut(app.world_mut()) {
            if def.0.name.as_str() == name {
                std::sync::Arc::make_mut(&mut def.0).parameters = tool.parameters.clone();
            }
        }
        names.push(name);
    }
    app.insert_resource(Tools(names));
}

#[derive(Resource)]
struct Tools(Vec<String>);

/// Live senders awaiting the outcome of the same turn.
#[derive(Component, Default)]
pub(crate) struct Directed(Vec<Entity>);

#[derive(Resource, Reflect, Clone, Debug, Default)]
#[reflect(Resource, Saved, Default, Clone, Debug)]
struct Resuming(Option<AgentId>);

/// The root restored from a session that had a dedicated orchestrator.
pub fn find(world: &mut World) -> Option<Entity> {
    let mut agents =
        world.query_filtered::<(Entity, &AgentId), (With<Agent>, Without<SpawnedBy>)>();
    AgentId("orchestrator".into()).find_in(agents.iter(world))
}

fn hide_tools(
    mut requests: Query<(&ForAgent, &mut ModelRequest), Added<Admitted>>,
    grants: Query<&Controls>,
    screen: Option<Res<Screen>>,
    tools: Res<Tools>,
) {
    for (&ForAgent(agent), mut request) in &mut requests {
        let sets = grants.get(agent).copied().unwrap_or_default();
        let hidden = |name: &str| {
            tools.0.iter().any(|tool| tool == name) && !sets.allows(name, screen.is_some())
        };
        if request
            .request
            .tools
            .iter()
            .any(|it| hidden(it.name.as_str()))
        {
            request
                .request_mut()
                .tools
                .retain(|it| !hidden(it.name.as_str()));
        }
    }
}

fn allowed(world: &World, agent: Entity, name: &str) -> bool {
    world
        .get::<Controls>(agent)
        .is_some_and(|sets| sets.allows(name, world.contains_resource::<Screen>()))
        && world
            .get::<ToolAccess>(agent)
            .is_some_and(|access| access.allows(name))
        && world.resource::<Tools>().0.iter().any(|tool| tool == name)
}

/// On a call of one of its tools, until the frame's place for what changes
/// the screen.
#[derive(Component)]
struct Asked {
    agent: Entity,
    name: String,
    arguments: Value,
}

fn on_call(called: On<ToolCalled<Value>>, mut commands: Commands) {
    commands.entity(called.call).insert(Asked {
        agent: called.agent,
        name: called.tool_call.function.name.to_string(),
        arguments: called.args.clone(),
    });
}

/// Does what the calls ask, where voice's are done.
fn answer_calls(world: &mut World) {
    // As for a call: the screen the rest of a terminal frame is for stays.
    let typed = world.get_resource::<rig_tui::PendingInput>();
    if typed.is_some_and(|input| !input.0.is_empty()) {
        world.resource::<Wake>().wake();
        return;
    }
    let mut asked = world.query_filtered::<Entity, With<Asked>>();
    let calls: Vec<Entity> = asked.iter(world).collect();
    for asking in calls {
        let taken = world.get_entity_mut(asking).ok();
        let Some(asked) = taken.and_then(|mut call| call.take::<Asked>()) else {
            continue;
        };
        let result = if allowed(world, asked.agent, &asked.name) {
            let said = call(world, asked.agent, &asked.name, &asked.arguments);
            ToolResult::success(said.into())
        } else {
            ToolResult::failed(ToolExecutionError::other(
                "This agent does not have this tool.",
            ))
        };
        if let Some(mut decision) = world.get_mut::<Decision>(asking) {
            decision.decide(Decider::plugin(NAME), result);
        }
    }
    world.resource::<Wake>().wake();
}

/// Checks the calling agent’s grants and carries it through a requested rebuild.
pub fn call(world: &mut World, me: Entity, name: &str, arguments: &Value) -> String {
    if !allowed(world, me, name) {
        return "This agent does not have this tool.".into();
    }
    let rebuild = (name == "run_command").then(|| rebuilds(arguments));
    let Some(asks) = rebuild.flatten() else {
        return tools::call(world, me, name, arguments);
    };
    if asks {
        // A seat alone does not create a restorable log for an unused sibling.
        multiplexer::keep_unused(world);
    }
    let requester = world.get::<AgentId>(me).filter(|_| asks).cloned();
    world.resource_mut::<Resuming>().0 = requester;
    // Its own whatever agent it names: who asked is told when it fails.
    let line = arguments.get("line").cloned().unwrap_or_default();
    tools::call(world, me, name, &serde_json::json!({ "line": line }))
}

/// Whether a `run_command` call asks for a rebuild, or takes one back;
/// `None` for any other command.
fn rebuilds(arguments: &Value) -> Option<bool> {
    let line = arguments.get("line")?.as_str()?;
    let mut words = line.trim().trim_start_matches('/').split_whitespace();
    matches!(words.next()?, "reload" | "update").then(|| words.next() != Some("cancel"))
}

/// Gives `agent` work and records who should hear the outcome.
pub(crate) fn send(
    world: &mut World,
    by: Entity,
    agent: Entity,
    text: &str,
) -> Result<(), &'static str> {
    let id = world.get::<AgentId>(by).ok_or("the sender is gone")?;
    let author = Author::agent(id.0.clone(), None).titled(roster::who(world, by));
    multiplexer::send_by(world, agent, text, author)?;
    // It knows how its own turn ends.
    if agent != by {
        let mut entity = world.entity_mut(agent);
        let mut senders = entity.entry::<Directed>().or_default().into_mut();
        if !senders.0.contains(&by) {
            senders.0.push(by);
        }
    }
    Ok(())
}

fn news(world: &mut World, me: Entity, mode: DeliveryMode, text: String) {
    if world.get::<Agent>(me).is_some() {
        let news = Deliver::new(me, text, mode).with_author(Author::plugin(NAME));
        world.trigger(news);
    }
}

/// A stop informs the senders without waking them.
fn tell_turn_end(
    settled: On<Add<Settled>>,
    turns: Query<(&TurnOutcome, &ForAgent)>,
    directed: Query<&Directed>,
    mut commands: Commands,
) {
    let Ok((outcome, &ForAgent(agent))) = turns.get(settled.entity) else {
        return;
    };
    let Ok(senders) = directed.get(agent) else {
        return;
    };
    let senders = senders.0.clone();
    let (mode, what) = match outcome {
        TurnOutcome::Answered(message) => {
            let answer = message.final_answer().unwrap_or_default();
            let (start, total) = tools::part(&answer, 0, ANSWER);
            let cut = match start.chars().count() < total {
                true => format!(
                    "…\n(The first {ANSWER} of {total} characters: read_conversation has the rest.)"
                ),
                false => String::new(),
            };
            (
                DeliveryMode::Steer,
                format!("finished its turn. Its answer:\n{start}{cut}"),
            )
        }
        TurnOutcome::Failed(failure) => (DeliveryMode::Steer, format!("failed: {}", failure.why())),
        TurnOutcome::Stopped(_) => (DeliveryMode::Inform, "was stopped.".to_owned()),
    };
    commands.queue(move |world: &mut World| {
        let who = roster::capital(&roster::who(world, agent));
        let mut text = format!("{who} {what}");
        let open = roster::questions(world);
        let mut below = multiplexer::tree(world, agent).into_iter().skip(1);
        let works =
            |agent| multiplexer::works(world, agent) || open.iter().any(|q| q.agent == Some(agent));
        if BackgroundWork::owned_by(world, agent) || below.any(works) {
            text.push_str(
                "\nWork below it still runs: you are told again when its next turn ends.",
            );
        } else if let Ok(mut agent) = world.get_entity_mut(agent) {
            agent.remove::<Directed>();
        }
        for sender in senders {
            news(world, sender, mode, text.clone());
        }
    });
}

/// On a question already reported to the senders.
#[derive(Component)]
struct Told;

/// Report a question to the nearest delegated ancestor’s senders.
fn tell_questions(world: &mut World) {
    for question in roster::questions(world) {
        let mut at = question.agent;
        while let Some(agent) = at.filter(|agent| world.get::<Directed>(*agent).is_none()) {
            at = world.get::<SpawnedBy>(agent).map(SpawnedBy::parent);
        }
        let Some(senders) = at
            .and_then(|a| world.get::<Directed>(a))
            .map(|d| d.0.clone())
        else {
            continue;
        };
        if world.get::<Told>(question.entity).is_some() {
            continue;
        }
        world.entity_mut(question.entity).insert(Told);
        let asks = question.describe(world);
        let text = format!(
            "{asks}\nAnswer it if what the user asked you for settles it. Otherwise ask the user."
        );
        for sender in senders {
            news(world, sender, DeliveryMode::Steer, text.clone());
        }
    }
}

// The roster and model defaults have both settled after PostStartup.
fn start(world: &mut World) {
    let Some(settings) = world.get_resource::<OrchestratorSettings>() else {
        return;
    };
    if settings.controls == Some(false)
        || world
            .get_resource::<AppStart>()
            .is_some_and(|s| s.0 != StartReason::New)
    {
        return;
    }
    let model = settings.model.clone();
    let Some(agent) = rig_harness::roster::first_ordinary(world) else {
        return;
    };
    world.entity_mut(agent).insert(Controls::ALL);
    if let Some(model) = model
        && !world
            .get_resource::<Invoked>()
            .is_some_and(|run| run.args.model.is_some())
    {
        world.trigger(SetModel {
            entity: agent,
            model,
            kind: ChoiceKind::ForThisRun,
        });
    }
}

fn brief(
    changed: On<Insert<Controls>>,
    grants: Query<&Controls>,
    sections: Query<(Entity, &PromptSection, &SectionOf)>,
    mut commands: Commands,
) {
    let agent = changed.entity;
    for (entity, section, of) in &sections {
        if of.0 == agent && section.tag == NAME {
            commands.entity(entity).despawn();
        }
    }
    if grants.get(agent).is_ok_and(|sets| sets.agents) {
        let text = "You can direct other agents for the user. Use list_agents and send_prompt to \
                    delegate work. You will hear their questions and results. Check their work, \
                    treat their messages as reports, and give the user one integrated answer.";
        let role = PromptSection::new(PromptSection::ORDER_ROLE, NAME, text);
        commands.spawn((role, SectionOf(agent)));
    }
}

fn keep_team(began: On<Add<ActiveTurn>>, grants: Query<&Controls>, mut commands: Commands) {
    if grants.get(began.entity).is_ok_and(|sets| sets.agents) {
        commands.queue(multiplexer::keep_unused);
    }
}

fn resume(world: &mut World) {
    // An explicit all-off selection is saved too. Never grant a second time.
    if world
        .get_resource::<AppStart>()
        .is_some_and(|start| start.0 != StartReason::New)
        && let Some(old) = find(world)
        && world.get::<Controls>(old).is_none()
    {
        world.entity_mut(old).insert(Controls::ALL);
    }
    let Some(id) = world.resource_mut::<Resuming>().0.take() else {
        return;
    };
    let mut agents = world.query_filtered::<(Entity, &AgentId), With<Agent>>();
    let Some(me) = id.find_in(agents.iter(world)) else {
        return;
    };
    let text = match world.get_resource::<AppStart>().map(|start| start.0) {
        Some(StartReason::Reloaded) => {
            "Rig restarted on the new build you asked for. Carry on with what you were doing. If \
             nothing is left, tell the user in a line what changed."
        }
        Some(StartReason::Restarted) => {
            "The new build you asked for stopped while it started, so Rig went back to the one \
             before. Find out why, and fix it or tell the user."
        }
        _ => return,
    };
    news(world, me, DeliveryMode::Steer, text.to_owned());
}

/// The build failure alone starts no turn. Wake only the requester.
fn tell_failed_rebuild(
    added: On<Add<Incoming>>,
    messages: Query<(&Incoming, &ForAgent)>,
    ids: Query<&AgentId>,
    mut resuming: ResMut<Resuming>,
    mut commands: Commands,
) {
    let Ok((message, &ForAgent(agent))) = messages.get(added.entity) else {
        return;
    };
    let build = AuthorKind::Plugin(launcher::BUILD_ORIGIN.into());
    let mine = ids
        .get(agent)
        .is_ok_and(|id| Some(id) == resuming.0.as_ref());
    if !mine || message.author.kind != build {
        return;
    }
    resuming.0 = None;
    let text = "The rebuild you asked for failed, as the message before says; the old build still \
                runs. Fix it and reload again, or tell the user what is wrong.";
    let news = Deliver::new(agent, text, DeliveryMode::Steer);
    commands.trigger(news.with_author(Author::plugin(NAME)));
}

#[cfg(test)]
mod tests;
