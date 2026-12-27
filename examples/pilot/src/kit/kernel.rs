//! The kernel behind the kit: how an app is built, what the user does to it
//! and what is seen of it. With [`companions`](super::companions) it is the
//! only file that names a kernel type, so porting the kit is rewriting the
//! two; [`Kernel`]'s methods are all the rest of the kit asks for.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant, SystemTime};

use bevy_ecs::error::{BevyError, ErrorContext};
use bevy_ecs::schedule::SingleThreadedExecutor;
use bevy_time::TimeUpdateStrategy;
use rig_core::catalog::{Catalog, Connector, ModelSpec, Transport};
use rig_core::completion::{ToolAnnotations, ToolDefinition};
use rig_core::effect::{Answered, HandlerDescriptor};
use rig_core::message::ToolName;
use rig_core::providers::registry::ProviderId;
use rig_core::serve::ErasedHandler;
use rig_ecs::spawn::spawn;
use rig_ecs::{StartupSystems, StopTurnsOnExit};
use rig_harness::harness_protocol::{Invocation, SessionId};
use rig_harness::host::launcher::Refused;
use rig_harness::prelude::*;
use rig_harness_test_support as support;
use rig_tools::{Edit, Read, Write};

use super::desk::{Desk, Scripted};
use super::plain::{self, Line, Question};
use super::pools;

/// The vendor of the scripted models.
const VENDOR: &str = "kit";

/// How a session's apps are built.
#[derive(Clone)]
pub(super) struct Setup {
    pub(super) home: Home,
    pub(super) session: SessionId,
    pub(super) dir: PathBuf,
    pub(super) settings: String,
    pub(super) flags: Vec<(String, Option<String>)>,
    pub(super) prompt: String,
    /// Whether somebody is there to answer and pick.
    pub(super) person: bool,
    pub(super) models: Vec<String>,
    /// The scripted tools: each one's name, its argument, and whether it may
    /// change something.
    pub(super) tools: Vec<(String, String, bool)>,
    /// What adds the plugins, in order.
    pub(super) add: Vec<Rc<dyn Fn(&mut App)>>,
}

/// How a run ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Ended {
    pub(crate) success: bool,
    /// Why it was refused, if it was.
    pub(crate) why: String,
}

/// What the app showed the user since it started, and what it used.
#[derive(Resource)]
struct Screen {
    desk: Desk,
    notices: Vec<String>,
    /// What came back to the input, not sent since.
    input: String,
    /// The text of the reply that streams, by agent.
    streams: BTreeMap<String, String>,
    /// How each turn ended, by agent.
    turns: Vec<(String, String)>,
    /// How many of them the transcript has.
    turns_told: usize,
    used: BTreeMap<String, (u64, u64)>,
}

/// A running app.
pub(super) struct Kernel {
    app: App,
    wakes: Receiver<()>,
    desk: Desk,
    stamps: Stamps,
    shown: Vec<(Entity, Question)>,
    /// The question that went last.
    gone: Option<(Entity, Question)>,
    pub(super) ended: Option<Ended>,
}

/// A failing system or command goes on, as in the agent, and is shown.
fn say_error(why: BevyError, context: ErrorContext) {
    eprintln!("{context} failed: {why}");
}

/// The model of an agent that has none, before anything runs.
fn own_model(agents: Query<Entity, (With<Agent>, Without<ModelChoice>)>, mut commands: Commands) {
    for agent in &agents {
        let own = ModelChoice(format!("{VENDOR}/own"));
        commands.entity(agent).insert(own);
    }
}

fn name_of(screen: &Screen, agents: &Query<(&AgentId, &Name)>, agent: Entity) -> String {
    let agent = agents.get(agent);
    agent.map_or_else(
        |_| "nobody".to_owned(),
        |(id, name)| screen.desk.name(&id.0, name.as_str()),
    )
}

/// Tells the desk whose work starts, before its handler runs.
fn on_started(
    started: On<Add<Started>>,
    effects: Query<(&Effect, &ForAgent, Option<&ToolRequest>)>,
    agents: Query<(&AgentId, &Name)>,
    screen: Res<Screen>,
) {
    let Ok((effect, &ForAgent(agent), tool)) = effects.get(started.entity) else {
        return;
    };
    let agent = name_of(&screen, &agents, agent);
    screen.desk.works_for(effect.id().as_u64(), &agent);
    let tool = tool.map(|ToolRequest { call }| &call.function);
    // The others' handlers say it themselves.
    if let Some(tool) = tool.filter(|tool| FILE_TOOLS.contains(&tool.name.as_str())) {
        (screen.desk).ran(tool.name.as_str(), &tool.raw_arguments(), &agent);
    }
}

const FILE_TOOLS: [&str; 3] = [Read::NAME, Write::NAME, Edit::NAME];

fn on_ended(
    settled: On<Add<Settled>>,
    turns: Query<(&TurnOutcome, &ForAgent)>,
    agents: Query<(&AgentId, &Name)>,
    mut screen: ResMut<Screen>,
) {
    let Ok((outcome, &ForAgent(agent))) = turns.get(settled.entity) else {
        return;
    };
    let how = match outcome {
        TurnOutcome::Answered(_) => "answered".to_owned(),
        TurnOutcome::Failed(why) => format!("failed: {}", why.why()),
        TurnOutcome::Stopped(stop) => format!("stopped: {}", stop.cause()),
    };
    let agent = name_of(&screen, &agents, agent);
    screen.turns.push((agent, how));
}

/// Reads what the frame showed, last of all.
fn on_frame(
    mut notices: MessageReader<Notice>,
    mut recalled: MessageReader<Recalled>,
    mut deltas: MessageReader<StreamDelta>,
    mut records: MessageReader<EffectRecorded>,
    calls: Query<(), With<TurnCall>>,
    agents: Query<(&AgentId, &Name)>,
    mut screen: ResMut<Screen>,
) {
    let mut said = BTreeMap::<String, String>::new();
    for StreamDelta {
        effect,
        agent,
        event,
    } in deltas.read()
    {
        // Nobody sees what a plugin asks a model for itself.
        let Some(agent) = agent.filter(|_| calls.contains(*effect)) else {
            continue;
        };
        let agent = name_of(&screen, &agents, agent);
        let stream = screen.streams.entry(agent.clone()).or_default();
        match event {
            StreamEvent::Start { part, .. } if *part == Part::new(0) => stream.clear(),
            StreamEvent::Text { text, .. } => {
                stream.push_str(text);
                said.entry(agent).or_default().push_str(text);
            }
            _ => {}
        }
    }
    for (agent, text) in said {
        screen
            .desk
            .log(format!("the user sees {agent} say: {text}"));
    }
    // After the last words of its reply.
    let screen = &mut *screen;
    for (agent, how) in screen.turns.iter().skip(screen.turns_told) {
        (screen.desk).log(format!("the turn of {agent} ended, {how}"));
        screen.streams.remove(agent);
    }
    screen.turns_told = screen.turns.len();
    for notice in notices.read() {
        let level = match notice.level {
            NoticeLevel::Info => "",
            NoticeLevel::Warn => " (warning)",
            NoticeLevel::Error => " (error)",
        };
        screen
            .desk
            .log(format!("the user is told{level}: {}", notice.text));
        screen.notices.push(notice.text.clone());
    }
    for back in recalled.read() {
        let why = back.why.as_ref().map(|why| format!(" ({why})"));
        let why = why.unwrap_or_default();
        screen
            .desk
            .log(format!("back in the input{why}: {}", back.text));
        screen.notices.extend(back.why.clone());
        if !screen.input.is_empty() {
            screen.input.push_str("\n\n");
        }
        screen.input.push_str(&back.text);
    }
    for EffectRecorded(record) in records.read() {
        if let Ok(Answered::Completion(reply)) = &record.outcome {
            let used = screen.used.entry(reply.origin.model.clone()).or_default();
            used.0 += reply.usage.input_tokens.unwrap_or_default();
            used.1 += reply.usage.output_tokens.unwrap_or_default();
        }
    }
}

/// Keeps what is stamped with the machine's clock on the test's clock.
struct Stamps {
    last: Instant,
    /// The deadlines seen so far, as they were left.
    wakes: HashMap<Entity, SystemTime>,
    waits: HashMap<Entity, Instant>,
}

impl Stamps {
    /// Takes the real time since the last frame out of every stamp, and puts
    /// `later` in: when an effect started, when its reply streamed, until
    /// when a failed request waits, and when a plugin is woken. In place and
    /// unseen by change detection, as time passing changes nothing.
    fn follow(&mut self, world: &mut World, later: Duration) {
        let (now, today) = (Instant::now(), SystemTime::now());
        let real = now - std::mem::replace(&mut self.last, now);
        // A stamp made since the last frame is as old as this one.
        let age = |at: &mut SystemTime| {
            let kept = at.checked_add(real).unwrap_or(*at).min(today);
            *at = kept.checked_sub(later).unwrap_or(kept);
        };
        let mut starts = world.query::<&mut Started>();
        for mut started in starts.iter_mut(world) {
            age(&mut started.bypass_change_detection().at);
        }
        let mut streams = world.query::<&mut StreamTiming>();
        for mut timing in streams.iter_mut(world) {
            let timing = timing.bypass_change_detection();
            age(&mut timing.first);
            age(&mut timing.last);
        }
        let mut firsts = world.query::<&mut FirstStreamed>();
        for mut first in firsts.iter_mut(world) {
            age(&mut first.bypass_change_detection().0);
        }
        // A deadline set since the last frame saw none of that time.
        let mut wakes = world.query::<(Entity, &mut WakeAt)>();
        for (entity, mut wake) in wakes.iter_mut(world) {
            let at = &mut wake.bypass_change_detection().0;
            if self.wakes.get(&entity) == Some(at) {
                *at = at.checked_add(real).unwrap_or(*at);
            }
            *at = at.checked_sub(later).unwrap_or(*at);
            self.wakes.insert(entity, *at);
        }
        let mut waits = world.query::<(Entity, &mut Backoff)>();
        for (entity, mut wait) in waits.iter_mut(world) {
            let until = &mut wait.bypass_change_detection().until;
            if self.waits.get(&entity) == Some(until) {
                *until = until.checked_add(real).unwrap_or(*until);
            }
            *until = until.checked_sub(later).unwrap_or(*until);
            self.waits.insert(entity, *until);
        }
    }
}

/// The scripted models, and no other: nothing reaches a network.
fn models(setup: &Setup, desk: &Desk) -> Models {
    let mut connector = Connector::new(Catalog::default());
    if let Ok(vendor) = ProviderId::declare(VENDOR) {
        for name in &setup.models {
            let model = ModelSpec::new(vendor, name.as_str()).with_tools(true);
            connector.catalog_mut().insert(model);
        }
        let desk = desk.clone();
        connector.provide(
            vendor,
            move |spec: &ModelSpec, _: &Catalog, _: &Transport| {
                Ok(ErasedHandler::new(Scripted::model(&spec.id, &desk)))
            },
        );
    }
    Models(connector)
}

/// A tool `name` that takes the text `argument`; the test answers it.
fn add_scripted(app: &mut App, desk: &Desk, name: &str, argument: &str, changes: bool) {
    let Ok(tool) = ToolName::new(name) else {
        return;
    };
    let parameters = serde_json::json!({
        "type": "object",
        "properties": { argument: { "type": "string" } },
    });
    let says = format!("The test's `{name}`.");
    let hints = ToolAnnotations::default().with_read_only(!changes);
    let definition = ToolDefinition::new(tool, says.as_str(), parameters.clone());
    let handler = Scripted {
        is: HandlerDescriptor::tool(name, says, parameters),
        name: name.to_owned(),
        desk: desk.clone(),
    };
    let options = ToolOptions {
        footprint: Some(match changes {
            true => Touches::default(),
            false => Touches::Reads(Scope::Anything),
        }),
    };
    let definition = definition.with_annotations(hints);
    (app.world_mut()).spawn_tool(definition, ErasedHandler::new(handler), options);
}

impl Kernel {
    /// The app on its session, after its first frame.
    pub(super) fn open(setup: &Setup, desk: &Desk) -> Self {
        let paths = setup.home.session(&setup.session);
        std::fs::create_dir_all(paths.path()).ok();
        let (sender, wakes) = channel();
        let front = Front::new("kit");
        let front = match setup.person {
            true => front.on_terminal().shows_pickers(),
            false => front.headless(),
        };
        let args = Invocation {
            flags: setup.flags.clone(),
            ..Invocation::default()
        };
        let mut app = App::new();
        app.insert_resource(Wake::new(move || {
            sender.send(()).ok();
        }))
        .insert_resource(Settings::from_toml(&setup.settings))
        .insert_resource(SessionPaths(paths))
        .insert_resource(RigHome(setup.home.clone()))
        .insert_resource(ProjectRoot(setup.dir.clone()))
        .insert_resource(Project {
            root: setup.dir.clone(),
            config: None,
        })
        .insert_resource(Invoked {
            args,
            terminal: setup.person,
        })
        .insert_resource(models(setup, desk))
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::ZERO))
        .insert_resource(Screen {
            desk: desk.clone(),
            notices: Vec::new(),
            input: String::new(),
            streams: BTreeMap::new(),
            turns: Vec::new(),
            turns_told: 0,
            used: BTreeMap::new(),
        })
        .set_error_handler(say_error)
        .add_plugins(RigHarnessPlugins)
        .add_front(front)
        .add_tool_per_call(Read::default(), ToolOptions::default())
        .add_tool_per_call(Write::default(), ToolOptions::default())
        .add_tool_per_call(Edit::default(), ToolOptions::default())
        .add_systems(
            Startup,
            own_model
                .after(StartupSystems::FirstAgent)
                .before(StartupSystems::Reconcile),
        )
        .add_systems(Last, on_frame.after(StopTurnsOnExit))
        .add_observer(on_started)
        .add_observer(on_ended);
        // The harness sends panics to the session's log; a test shows them.
        drop(std::panic::take_hook());
        if !setup.prompt.is_empty() {
            let rules = PromptSection::new(0, "rules", setup.prompt.clone());
            app.world_mut().spawn(rules);
        }
        if setup.person {
            app.world_mut().spawn(Answerer::default());
        }
        for (name, argument, changes) in &setup.tools {
            add_scripted(&mut app, desk, name, argument, *changes);
        }
        for add in &setup.add {
            add(&mut app);
        }
        app.finish();
        app.cleanup();
        // On this thread, so a run is the same each time.
        for (_, schedule) in app.world_mut().resource_mut::<Schedules>().iter_mut() {
            schedule.set_executor(SingleThreadedExecutor::new());
        }
        let mut kernel = Self {
            app,
            wakes,
            desk: desk.clone(),
            stamps: Stamps {
                last: Instant::now(),
                wakes: HashMap::new(),
                waits: HashMap::new(),
            },
            shown: Vec::new(),
            gone: None,
            ended: None,
        };
        kernel.frame(Duration::ZERO);
        kernel
    }

    /// Runs a frame, `later` than the last by the app's clock; whether it
    /// did something.
    pub(super) fn frame(&mut self, later: Duration) -> bool {
        if self.ended.is_some() {
            return false;
        }
        let before = self.desk.seen();
        self.desk.pass(later);
        self.stamps.follow(self.app.world_mut(), later);
        if self.app.world().contains_resource::<ExitReason>() {
            pools::update_exiting(&mut self.app);
        } else if later > Duration::ZERO {
            support::advance(&mut self.app, later);
        } else {
            self.app.update();
        }
        // Before the handlers run that the frame started.
        self.look();
        pools::drain();
        self.desk.sweep();
        if let Some(exit) = self.app.should_exit() {
            let world = self.app.world();
            let refused = world.get_resource::<Refused>().map(|why| why.0.clone());
            let ended = Ended {
                success: exit.is_success(),
                why: refused.unwrap_or_default(),
            };
            let how = if ended.success {
                "a success"
            } else {
                "a failure"
            };
            self.desk
                .log(format!("the run ends as {how} {}", ended.why));
            self.ended = Some(ended);
        }
        let woken = self.wakes.try_iter().count() > 0;
        woken || self.desk.seen() > before
    }

    /// Notes which questions opened, changed and went.
    fn look(&mut self) {
        let open = self.questions();
        for (at, question) in &open {
            let known = self.shown.iter().find(|(it, _)| it == at);
            if known.is_none_or(|(_, known)| known != question) {
                self.desk.log(format!("the user is asked: {question}"));
            }
        }
        for (at, question) in &self.shown {
            if !open.iter().any(|(it, _)| it == at) {
                let title = &question.title;
                self.desk.log(format!("the question is gone: {title}"));
                self.gone = Some((*at, question.clone()));
            }
        }
        self.shown = open;
    }

    /// How much runs on threads of its own, such as a file tool.
    pub(super) fn working(&mut self) -> usize {
        let world = self.app.world_mut();
        let mut running = world.query::<&Running>();
        let running = running.iter(world).filter(|it| !it.is_stream()).count();
        running.saturating_sub(self.desk.sweep())
    }

    /// Waits a moment, for a thread of its own to get on.
    pub(super) fn nap(&self) {
        self.wakes.recv_timeout(Duration::from_millis(10)).ok();
    }

    /// The agent that goes by `name`.
    fn agent(&mut self, name: &str) -> Option<Entity> {
        let world = self.app.world_mut();
        let mut agents = world.query_filtered::<(Entity, &AgentId, &Name), With<Agent>>();
        let mut agents: Vec<_> = agents.iter(world).collect();
        agents.sort_by_key(|(agent, ..)| *agent);
        let mut agents = agents.into_iter();
        let found = agents.find(|(_, id, its)| self.desk.name(&id.0, its.as_str()) == name);
        found.map(|(agent, ..)| agent)
    }

    /// The agents there are.
    pub(super) fn agents(&mut self) -> Vec<String> {
        let world = self.app.world_mut();
        let mut agents = world.query_filtered::<(Entity, &AgentId, &Name), With<Agent>>();
        let mut agents: Vec<_> = agents.iter(world).collect();
        agents.sort_by_key(|(agent, ..)| *agent);
        let names = agents
            .iter()
            .map(|(_, id, name)| self.desk.name(&id.0, name.as_str()));
        names.collect()
    }

    /// Another agent the user talks to, on the model `own`.
    pub(super) fn add_agent(&mut self, name: &str) -> bool {
        let spec = AgentSpec {
            name: name.to_owned(),
            model: Some(format!("{VENDOR}/own")),
            ..AgentSpec::default()
        };
        spawn(self.app.world_mut(), Origin::Root, spec).is_ok()
    }

    /// Sends what the user typed; `false` when there is no such agent.
    pub(super) fn send(&mut self, to: &str, text: &str, queued: bool) -> bool {
        let agent = self.agent(to);
        let mode = match queued {
            true => DeliveryMode::Queue,
            false => DeliveryMode::Steer,
        };
        let world = self.app.world_mut();
        world.resource_mut::<Screen>().input.clear();
        if let Some(agent) = agent {
            world.trigger(Deliver::new(agent, text, mode));
        }
        agent.is_some()
    }

    /// The user's stop.
    pub(super) fn stop(&mut self, agent: &str) -> bool {
        let agent = self.agent(agent);
        if let Some(agent) = agent {
            self.app.world_mut().trigger(StopTurn::new(agent));
        }
        agent.is_some()
    }

    pub(super) fn conversation(&mut self, agent: &str) -> Vec<Line> {
        let agent = self.agent(agent);
        let world = self.app.world();
        let log = agent.and_then(|agent| world.get::<Conversation>(agent));
        let entries = log.into_iter().flat_map(|log| log.entries());
        plain::lines(entries.map(|entry| (entry.message, entry.author)))
    }

    /// Whether a turn of `agent` runs.
    pub(super) fn busy(&mut self, agent: &str) -> bool {
        let agent = self.agent(agent);
        agent.is_some_and(|agent| self.app.world().get::<ActiveTurn>(agent).is_some())
    }

    /// The open questions and lists, the oldest first.
    pub(super) fn questions(&mut self) -> Vec<(Entity, Question)> {
        let world = self.app.world_mut();
        let mut names = world.query::<(&AgentId, &Name)>();
        let desk = &self.desk;
        let mut asks = world.query_filtered::<
            (Entity, &Ask, &Effect, &Decision, Option<&ForAgent>),
            (Without<Outcome>, Without<Settled>, Without<SupersededBy>),
        >();
        let mut asks: Vec<_> = (asks.iter(world))
            .filter(|(_, _, _, decision, _)| !decision.is_decided())
            .collect();
        asks.sort_by_key(|(_, _, effect, ..)| effect.id());
        let mut name = |agent: Option<Entity>| {
            let agent = agent.and_then(|agent| names.get(world, agent).ok());
            agent.map_or_else(String::new, |(id, name)| desk.name(&id.0, name.as_str()))
        };
        let mut open = Vec::new();
        for (entity, ask, _, _, agent) in asks {
            let choices = ask.choices.iter().map(|choice| plain::Choice {
                text: choice.label.clone(),
                more: choice.more.clone().unwrap_or_default(),
                ticked: choice.checked,
            });
            let question = Question {
                agent: name(agent.map(|agent| agent.0)),
                title: ask.title.clone(),
                body: ask.body.clone(),
                choices: choices.collect(),
                takes_text: ask.free_text,
                several: ask.multiple,
            };
            open.push((entity, question));
        }
        let Some(mut pickers) = world.try_query::<(Entity, &Picker)>() else {
            return open;
        };
        for (entity, picker) in pickers.iter(world) {
            let choices = picker.items.iter().map(|item| plain::Choice {
                text: item.label.clone(),
                more: item.detail.clone().unwrap_or_default(),
                ticked: item.checked,
            });
            let question = Question {
                agent: name(picker.agent),
                title: picker.title.clone(),
                body: picker.body.clone(),
                choices: choices.collect(),
                takes_text: picker.free_text,
                several: picker.multiple,
            };
            open.push((entity, question));
        }
        open
    }

    pub(super) fn gone(&self) -> Option<(Entity, Question)> {
        self.gone.clone()
    }

    /// Answers a question with the choices at these places and a text, or
    /// closes it.
    pub(super) fn pick(&mut self, question: Entity, chosen: Option<(Vec<usize>, Option<String>)>) {
        let chosen = chosen.map(|(items, text)| Chosen { items, text });
        (self.app.world_mut()).trigger(Pick::person(question, chosen));
    }

    fn screen(&self) -> &Screen {
        self.app.world().resource::<Screen>()
    }

    pub(super) fn notices(&self) -> Vec<String> {
        self.screen().notices.clone()
    }

    pub(super) fn input(&self) -> String {
        self.screen().input.clone()
    }

    /// The text of the reply `agent` streams, as far as it came.
    pub(super) fn streaming(&self, agent: &str) -> String {
        let streams = &self.screen().streams;
        streams.get(agent).cloned().unwrap_or_default()
    }

    /// How the turns of `agent` ended since the app started.
    pub(super) fn turns(&self, agent: &str) -> Vec<String> {
        let turns = self.screen().turns.iter().filter(|(of, _)| of == agent);
        turns.map(|(_, how)| how.clone()).collect()
    }

    /// Tokens in and out since the app started, by model.
    pub(super) fn used(&self) -> BTreeMap<String, (u64, u64)> {
        self.screen().used.clone()
    }

    /// Asks the app to exit as when the user quits.
    pub(super) fn quit(&mut self) {
        self.desk.leave();
        self.app.world_mut().trigger(Exit(ExitReason::Quit));
    }

    /// Drops the app, as a crash does when it was not asked to exit.
    pub(super) fn end(self) {
        drop(self.app);
        // The queues are the process's: what was cancelled goes now.
        pools::drain();
    }
}
