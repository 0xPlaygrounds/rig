//! Plays a case on the real kernel: a headless app with the session log, on
//! simulated time, everything on this thread.

use std::sync::Arc;
use std::time::Duration;

use bevy_ecs::schedule::{LogLevel, ScheduleBuildSettings, SingleThreadedExecutor};
use bevy_time::TimeUpdateStrategy;
use rig_core::catalog::{Catalog, ModelSpec};
use rig_core::completion::ToolDefinition;
use rig_core::effect::{FamilyDescriptor, HandlerDescriptor, HandlerKey};
use rig_core::message::ToolName;
use rig_core::serve::ErasedHandler;
use rig_ecs::StartupSystems;
use rig_ecs::effects::Handler;
use rig_ecs::prelude::*;
use rig_ecs::session_log::SessionStore;
use rig_memory::MemoryStore;

use crate::case::{Case, Step, Tool as Named};
use crate::plugins::{self, Other, child, name, prompt_of, reply, say, stop, with_below};
use crate::pools::{drain, take_pools, update_exiting};
use crate::probes::{self, Seen};
use crate::sim::{Inner, Scripted, Sim};
use crate::timeline::{Fact, Timeline};

/// How long a frame takes.
const TICK: Duration = Duration::from_millis(100);
/// How long the clock jumps when a case waits: past any backoff's first steps.
const LEAP: Duration = Duration::from_secs(10);
/// The most frames a run gets to come to rest once its steps are over.
const SETTLES: usize = 150;
/// How many frames in a row must find nothing to do.
const QUIET: usize = 2;
/// The agent every session starts with.
const FIRST: &str = "main";

/// The model every agent is on.
#[derive(Resource, Clone)]
struct Mind(Connection);

fn connect(added: On<Add<Agent>>, mind: Res<Mind>, mut commands: Commands) {
    commands.entity(added.entity).try_insert(mind.0.clone());
}

/// The first agent of a new session, with an id that is always the same.
fn first_agent(world: &mut World) {
    let mut agents = world.query_filtered::<(), With<Agent>>();
    if agents.iter(world).next().is_none() {
        spawn_root(
            world,
            (AgentId(FIRST.to_owned()), SystemPrompt(prompt_of(FIRST))),
        );
    }
}

/// A question of the tool `ask`.
#[derive(serde::Deserialize, schemars::JsonSchema)]
struct Question {
    #[serde(rename = "n")]
    _word: String,
}

/// The app that plays a case, its session and its script.
struct Player {
    app: App,
    sim: Sim,
    store: MemoryStore,
    carries: bool,
}

/// A new app on the session in `store`, after its first frame.
fn open(sim: &Sim, store: &MemoryStore, carries: bool) -> App {
    let mut app = App::new();
    app.set_error_handler(bevy_ecs::error::warn)
        .insert_resource(SessionStore::new(store.clone()))
        .insert_resource(sim.clone())
        .add_plugins((AgentPlugin, SessionLogPlugin))
        .insert_resource(TimeUpdateStrategy::ManualDuration(TICK))
        .add_systems(Startup, first_agent.before(StartupSystems::FirstAgent))
        .add_observer(connect);
    if let Ok(spec) = Catalog::builtin().resolve("deepseek/deepseek-flash") {
        let spec = spec.shared();
        let mut toolless = (*spec).clone();
        toolless.tools = false;
        app.insert_resource(Mind(mind("mind", spec, sim)))
            .insert_resource(Other(mind("other", Arc::new(toolless), sim)));
    }
    add_tools(&mut app, sim);
    probes::add(&mut app);
    plugins::add(&mut app, sim, carries);
    app.finish();
    // Nobody reads the warnings, and finding them takes long.
    app.edit_schedule(AgentPass, |pass| {
        pass.set_build_settings(ScheduleBuildSettings {
            ambiguity_detection: LogLevel::Ignore,
            ..ScheduleBuildSettings::default()
        });
    });
    let world = app.world_mut();
    world
        .resource_mut::<Time<Virtual>>()
        .set_max_delta(Duration::from_secs(60));
    for (_, schedule) in world.resource_mut::<Schedules>().iter_mut() {
        schedule.set_executor(SingleThreadedExecutor::new());
    }
    sim.with(Inner::forget);
    sim.note(Fact::Opened { carries });
    frame(&mut app);
    app
}

/// The model `name`.
fn mind(name: &'static str, spec: Arc<ModelSpec>, sim: &Sim) -> Connection {
    let handler = Scripted {
        name,
        is: HandlerDescriptor {
            key: HandlerKey::from(name),
            family: FamilyDescriptor::Custom {
                kind: format!("test:{name}"),
            },
            layers: Vec::new(),
        },
        sim: sim.clone(),
    };
    Connection {
        spec,
        handler: Handler(ErasedHandler::new(handler)),
    }
}

fn add_tools(app: &mut App, sim: &Sim) {
    let parameters = serde_json::json!({
        "type": "object",
        "properties": { "n": { "type": "string" } },
    });
    let says = "A tool of the case.";
    for tool in [Named::Look, Named::Edit, Named::Paint, Named::Run] {
        let Ok(name) = ToolName::new(tool.name()) else {
            continue;
        };
        let hand = Scripted {
            is: HandlerDescriptor::tool(tool.name(), says, parameters.clone()),
            name: tool.name(),
            sim: sim.clone(),
        };
        let options = ToolOptions {
            footprint: Some(tool.touches()),
        };
        app.world_mut().spawn_tool(
            ToolDefinition::new(name, says, parameters.clone()),
            ErasedHandler::new(hand),
            options,
        );
    }
    app.add_open_tool(
        Named::Ask.name(),
        says,
        ToolOptions::default(),
        |called: On<ToolCalled<Question>>, sim: Res<Sim>| {
            sim.with(|sim| sim.asks.push(called.call));
        },
    );
}

fn frame(app: &mut App) {
    app.update();
    drain();
}

/// A frame before which the clock jumps.
fn leap(app: &mut App) {
    app.insert_resource(TimeUpdateStrategy::ManualDuration(LEAP));
    frame(app);
    app.insert_resource(TimeUpdateStrategy::ManualDuration(TICK));
}

/// Plays `case` to its end, and to rest.
pub(crate) fn play(case: &Case) -> Timeline {
    let _pools = take_pools();
    fastrand::seed(1);
    let sim = Sim::new(case);
    let store = MemoryStore::default();
    let app = open(&sim, &store, case.carries);
    let mut stage = Player {
        app,
        sim,
        store,
        carries: case.carries,
    };
    for step in &case.steps {
        stage = stage.take(*step);
    }
    stage.settle();
    let Player { mut app, sim, .. } = stage;
    let world = app.world_mut();
    let mut agents = world.query::<(&AgentId, &Conversation)>();
    let mut agents: Vec<_> = agents
        .iter(world)
        .map(|(id, log)| (id.0.clone(), log.0.clone()))
        .collect();
    agents.sort_by(|(a, _), (b, _)| a.cmp(b));
    drop(app);
    // The queue is the process's: what was cancelled goes now.
    drain();
    let mut run = sim.with(|sim| std::mem::take(&mut sim.run));
    run.agents = agents;
    run
}

impl Player {
    fn take(mut self, step: Step) -> Self {
        let first = self.agent(|name| name == FIRST);
        match step {
            Step::Say(mode) => {
                if let Some(first) = first {
                    say(self.app.world_mut(), &self.sim, first, mode, true);
                }
            }
            Step::Stop => {
                if let Some(first) = first {
                    stop(self.app.world_mut(), &self.sim, first, None);
                }
            }
            Step::Child => {
                if let Some(first) = first {
                    child(self.app.world_mut(), &self.sim, first);
                }
            }
            Step::Retire => {
                if let Some(newest) = self.agent(|name| name != FIRST) {
                    self.retire(newest);
                }
            }
            Step::Pass(frames) => (0..frames).for_each(|_| frame(&mut self.app)),
            Step::Wait => leap(&mut self.app),
            Step::Stream(which, items) => {
                self.sim.with(|sim| sim.stream(which, usize::from(items)));
                drain();
            }
            Step::Finish(which, well) => {
                self.sim.with(|sim| sim.finish(which, well));
                drain();
            }
            Step::Reply(which) => reply(self.app.world_mut(), &self.sim, usize::from(which)),
            Step::Crash => return self.reopen(false),
            Step::Exit => return self.reopen(true),
        }
        self.app.world_mut().flush();
        // What a stop cancelled is told so before the clock moves.
        drain();
        self
    }

    /// The newest agent whose name is right.
    fn agent(&mut self, right: impl Fn(&str) -> bool) -> Option<Entity> {
        let world = self.app.world_mut();
        let mut agents = world.query_filtered::<(Entity, &AgentId), With<Agent>>();
        let right = agents.iter(world).filter(|(_, id)| right(&id.0));
        // Names end in a number that grows.
        let newest = right.max_by_key(|(_, id)| (id.0.len(), id.0.clone()));
        newest.map(|(agent, _)| agent)
    }

    fn retire(&mut self, agent: Entity) {
        let world = self.app.world_mut();
        for agent in with_below(world, agent) {
            if let Some(name) = name(world, agent) {
                self.sim.note(Fact::Retired(name));
            }
        }
        world.trigger(Retire { entity: agent });
    }

    /// Ends the app, by an exit or a crash, and opens a new one.
    fn reopen(mut self, exit: bool) -> Self {
        if exit {
            self.sim.with(|sim| sim.leaving = true);
            self.app.world_mut().write_message(AppExit::Success);
            update_exiting(&mut self.app);
        }
        self.sim.note(Fact::Gone { exit });
        drop(self.app);
        drain();
        self.app = open(&self.sim, &self.store, self.carries);
        self
    }

    /// Finishes all open work until nothing is left to do, and notes what
    /// still is there if that never comes.
    fn settle(&mut self) {
        let mut quiet = 0;
        for _ in 0..SETTLES {
            self.sim.with(|sim| {
                while sim.open_work() {
                    sim.stream(0, usize::MAX);
                    sim.finish(0, true);
                }
            });
            for _ in 0..self.sim.with(|sim| sim.asks.len()) {
                reply(self.app.world_mut(), &self.sim, 0);
            }
            drain();
            leap(&mut self.app);
            quiet = match self.left().is_empty() {
                true => quiet + 1,
                false => 0,
            };
            if quiet == QUIET {
                return;
            }
        }
        for what in self.left() {
            self.sim.note(Fact::Unrest(what));
        }
    }

    /// What is not at rest.
    fn left(&mut self) -> Vec<String> {
        let world = self.app.world_mut();
        let mut left = Vec::new();
        let mut effects = world.query_filtered::<Seen, Without<Settled>>();
        for effect in effects.iter(world) {
            let id = effect.effect.id();
            left.push(format!("{:?} {id} is open", effect.kind()));
        }
        let mut turns = world.query_filtered::<&Turn, With<TurnOf>>();
        let turns = turns.iter(world);
        left.extend(turns.map(|turn| format!("turn {} runs", turn.index)));
        let mut rest = world.query_filtered::<(), Or<(
            With<HoldOf>,
            With<Running>,
            With<Draining>,
            With<Detached>,
            With<Waiting>,
        )>>();
        if rest.iter(world).next().is_some() {
            left.push("a hold, a task, a wait or a call left behind is there".to_owned());
        }
        if self.sim.with(Inner::open_work) {
            left.push("a handler still waits".to_owned());
        }
        left.sort_unstable();
        left
    }
}
