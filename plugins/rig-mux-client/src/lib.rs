//! A local interactive view of supervised sessions. The client installs
//! the same terminal view plugins but not the execution kernel. Only an
//! explicit submission crosses the bridge.
#![cfg(target_os = "linux")]

mod choices;
mod control;
mod handoff;
mod link;

use link::{Address, Event, Link, Route};
use rig_harness::pick::PickPlugin;
use rig_harness::prelude::*;
use rig_mux::wire::{Intent, PAGE, Receipt, Request, State, Update as Record, WINDOW};
use rig_tui::{
    AppStatus, AttachedTurn, CallState, LocalAttachments, PathCompletion, RequestRedraw, Side,
    StatusItem, Tone, ViewState as Position,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::time::Instant;
use uuid::Uuid;

#[derive(Default)]
struct History {
    revision: u64,
    start: usize,
    entries: Vec<Entry>,
    dirty: bool,
}

#[derive(Clone, Serialize, Deserialize)]
enum Returned {
    Owner(String, Option<String>),
    Transport(String, String),
}

struct Tab {
    route: Route,
    address: Option<Address>,
    link: Option<Link>,
    runtime: Option<Uuid>,
    negotiated: Option<u32>,
    restoring: bool,
    answering: HashMap<Uuid, Uuid>,
    sequence: u64,
    state: State,
    history: HashMap<String, History>,
    windows: HashMap<String, usize>,
    fetching: HashMap<String, (u64, usize)>,
    position: Position,
    focus: Option<String>,
    other: HashMap<String, Position>,
    paths: Option<Vec<String>>,
    refresh_paths: bool,
    pending: HashMap<Uuid, Option<(String, String)>>,
    retry: Instant,
    status: String,
    changed: bool,
    stopping: bool,
    notice: u64,
    returned: HashMap<String, Vec<Returned>>,
}

impl Tab {
    fn start(route: Route, id: Option<String>, wake: Wake) -> Self {
        let action = if id.is_some() { "attach" } else { "new" };
        Self::connect(route, action, id, wake)
    }
    fn connect(route: Route, action: &'static str, id: Option<String>, wake: Wake) -> Self {
        let link = Link::open(route.clone(), action, id, wake);
        Self {
            link: Some(link),
            ..Self::empty(route)
        }
    }
    fn empty(route: Route) -> Self {
        Self {
            route,
            address: None,
            link: None,
            runtime: None,
            negotiated: None,
            restoring: false,
            answering: HashMap::new(),
            sequence: 0,
            state: State::default(),
            history: HashMap::new(),
            windows: HashMap::new(),
            fetching: HashMap::new(),
            position: Position::default(),
            focus: None,
            other: HashMap::new(),
            paths: None,
            refresh_paths: true,
            pending: HashMap::new(),
            retry: Instant::now(),
            status: "connecting".into(),
            changed: true,
            stopping: false,
            notice: 0,
            returned: HashMap::new(),
        }
    }
    fn label(&self) -> String {
        let id = self.address.as_ref().map_or("new", |a| a.session.as_str());
        let shown = self
            .state
            .agents
            .iter()
            .find(|agent| Some(&agent.id) == self.state.shown.as_ref());
        let model = shown.and_then(|a| a.model.as_deref()).unwrap_or_default();
        let children = self
            .state
            .agents
            .iter()
            .filter(|a| a.parent.is_some() && a.busy)
            .count();
        let other = if children > 0 {
            format!(" · {children} working below")
        } else {
            String::new()
        };
        let more = shown.map_or("", |a| {
            if self.fetching.contains_key(&a.id) {
                " · loading history"
            } else if self.windows.contains_key(&a.id) {
                " · /older /latest"
            } else if self.history.get(&a.id).is_some_and(|h| h.start > 0) {
                " · /older"
            } else {
                ""
            }
        });
        format!(
            "{} / {}  {model}  {}{other}{more}",
            self.route.name, id, self.status
        )
    }
    fn send(&mut self, intent: Intent) -> bool {
        let (Some(runtime), Some(link)) = (self.runtime, self.link.as_ref()) else {
            return false;
        };
        if self.pending.len() >= 32 {
            return false;
        }
        let id = Uuid::new_v4();
        let pick = if let Intent::Pick { token, .. } = &intent {
            Some(*token)
        } else {
            None
        };
        let draft = match &intent {
            Intent::Submit { agent, text, .. } => Some((agent.clone(), text.clone())),
            _ => None,
        };
        if link
            .submit
            .try_send(Request::Act {
                runtime,
                id,
                intent,
            })
            .is_err()
        {
            return false;
        }
        if let Some(token) = pick {
            self.answering.insert(id, token);
        }
        self.pending.insert(id, draft);
        true
    }
    // Use source offsets, not entry counts: private messages leave holes.
    fn fetch(&mut self, agent: &str, revision: u64, start: usize) {
        if self.fetching.get(agent) == Some(&(revision, start)) {
            return;
        }
        if let Some(link) = &self.link
            && link
                .submit
                .try_send(Request::Older {
                    agent: agent.into(),
                    revision,
                    from: Some(start),
                    before: start.saturating_add(WINDOW),
                })
                .is_ok()
        {
            self.fetching.insert(agent.into(), (revision, start));
            self.changed = true;
        }
    }
    fn receive(&mut self, wake: &Wake) {
        if self.link.is_none()
            && Instant::now() >= self.retry
            && let Some(addr) = &self.address
        {
            self.link = Some(Link::open(
                self.route.clone(),
                "bridge",
                Some(addr.session.clone()),
                wake.clone(),
            ));
        }
        for _ in 0..32 {
            let Some(link) = &self.link else { break };
            let event = match link.events.try_recv() {
                Ok(event) => event,
                Err(crossbeam_channel::TryRecvError::Empty) => break,
                Err(crossbeam_channel::TryRecvError::Disconnected) => {
                    Event::Offline("bridge closed".into())
                }
            };
            match event {
                Event::Opened(addr) => {
                    self.route.environment = addr.environment.clone();
                    self.address = Some(addr);
                }
                Event::Offline(message) => {
                    self.link = None;
                    self.runtime = None;
                    self.answering.clear();
                    self.retry = Instant::now() + Duration::from_secs(1);
                    self.status = if self.stopping {
                        "disconnected · stop unconfirmed".into()
                    } else {
                        format!("offline: {message}")
                    };
                    self.changed = true;
                }
                Event::Update(Record::Welcome {
                    runtime, version, ..
                }) => {
                    self.negotiated = Some(version);
                    self.fetching.clear();
                    self.runtime = Some(runtime);
                    self.sequence = 0;
                    self.notice = 0;
                    if let Some(link) = &self.link {
                        for &id in self.pending.keys() {
                            let _ = link.submit.try_send(Request::Status(id));
                        }
                    }
                }
                Event::Update(Record::Paths { paths, .. }) => {
                    self.paths = Some(paths);
                    self.refresh_paths = true;
                    self.changed = true;
                }
                Event::Update(Record::Recalled { agent, text, why }) => {
                    self.returned
                        .entry(agent)
                        .or_default()
                        .push(Returned::Owner(text, why));
                    self.changed = true;
                }
                Event::Update(Record::History {
                    agent,
                    revision,
                    start,
                    entries,
                    requested,
                }) => {
                    if requested {
                        if self.fetching.get(&agent) != Some(&(revision, start)) {
                            continue;
                        }
                        self.fetching.remove(&agent);
                    } else if let Some(&wanted) = self.windows.get(&agent) {
                        if wanted < start {
                            self.fetch(&agent, revision, wanted);
                            continue;
                        }
                        self.windows.remove(&agent);
                        self.fetching.remove(&agent);
                    } else {
                        self.fetching.remove(&agent);
                    }
                    self.history.insert(
                        agent,
                        History {
                            revision,
                            start,
                            entries,
                            dirty: true,
                        },
                    );
                    self.changed = true;
                }
                Event::Update(Record::State { sequence, state }) if sequence > self.sequence => {
                    self.sequence = sequence;
                    self.restoring = false;
                    self.stopping = false;
                    self.status = if !state.choices.is_empty() {
                        "waiting"
                    } else if state.agents.iter().any(|a| a.busy) {
                        "working"
                    } else {
                        "idle"
                    }
                    .into();
                    self.state = state;
                    self.changed = true;
                }
                Event::Update(Record::Outcome { id, receipt }) => {
                    self.answering.remove(&id);
                    let draft = self.pending.remove(&id).flatten();
                    if receipt != Receipt::Delivered {
                        self.status = format!("request {id}: {receipt:?}");
                        if let Some((agent, text)) = draft {
                            self.returned
                                .entry(agent)
                                .or_default()
                                .push(Returned::Transport(text, self.status.clone()));
                        }
                        self.changed = true;
                    }
                }
                _ => {}
            }
        }
    }
}

#[derive(Resource, Default)]
struct Workspace {
    tabs: Vec<Tab>,
    active: usize,
    agent: Option<Entity>,
    commands: Vec<Entity>,
    options: HashMap<Uuid, Entity>,
    catalog: Vec<(String, String, bool)>,
    installed: Option<String>,
    awaiting_history: bool,
}

#[derive(Component)]
struct RemoteChoice(Uuid);

impl Workspace {
    fn current(&mut self) -> Option<&mut Tab> {
        self.tabs.get_mut(self.active)
    }

    fn clear(&mut self, world: &mut World) {
        if let Some(agent) = self.agent.take() {
            world.despawn(agent);
        }
        for (_, entity) in self.options.drain() {
            let _ = world.try_despawn(entity);
        }
        self.installed = None;
        world.resource_mut::<ShownAgent>().0 = None;
    }

    fn paint(&mut self, world: &mut World) {
        let Some(tab) = self.tabs.get(self.active) else {
            return;
        };
        if !tab.changed {
            return;
        }
        if self.installed != tab.state.shown {
            let current = capture(world);
            self.clear(world);
            if let Some(tab) = self.current()
                && let Some(next) = tab.state.shown.clone()
                && let Some(old) = tab.focus.replace(next.clone())
                && old != next
            {
                tab.other.insert(old, current);
                tab.position = tab.other.remove(&next).unwrap_or_default();
                restore(world, &tab.position);
            }
        }
        let Some(tab) = self.tabs.get_mut(self.active) else {
            return;
        };
        if tab.refresh_paths || self.agent.is_none() {
            tab.refresh_paths = false;
            world.insert_resource(LocalAttachments(tab.route.remote.is_none()));
            world.insert_resource(
                tab.paths
                    .clone()
                    .map_or_else(PathCompletion::loading, PathCompletion::supplied),
            );
        }
        tab.changed = false;
        let label = tab.label();
        world
            .resource_mut::<AppStatus>()
            .0
            .show(StatusItem::new("session", Side::Left, 0, 255).says(label, Tone::Cyan));
        let Some(agent) = tab
            .state
            .agents
            .iter()
            .find(|a| Some(&a.id) == tab.state.shown.as_ref())
        else {
            return;
        };
        let fresh = self.agent.is_none();
        let entity = *self.agent.get_or_insert_with(|| {
            spawn_root(
                world,
                (AgentId(agent.id.clone()), Name::new(agent.name.clone())),
            )
            .id()
        });
        self.installed = Some(agent.id.clone());
        if fresh {
            world.resource_mut::<ShownAgent>().0 = Some(entity);
            self.awaiting_history = true;
        }
        if let Some(history) = tab.history.get_mut(&agent.id)
            && history.revision == agent.revision
            && (fresh || history.dirty)
        {
            let mut conversation = Conversation::default();
            conversation.restore(.., history.entries.clone(), Author::plugin("session"));
            world.entity_mut(entity).insert(conversation);
            history.dirty = false;
            if self.awaiting_history {
                // A saved page can arrive after the first state. Apply its
                // anchor only once, without undoing edits made while waiting.
                self.awaiting_history = false;
                tab.position.apply_transcript(world);
            }
        }
        if agent.busy {
            let calls = agent
                .calls
                .iter()
                .map(|call| {
                    let state = if call.started {
                        CallState::Running(call.progress.clone())
                    } else {
                        CallState::Waiting
                    };
                    (call.at, (state, call.output.clone()))
                })
                .collect();
            let partial = agent
                .partial
                .as_ref()
                .map(|(text, reasoning, calls)| Partial {
                    text: text.clone(),
                    reasoning: reasoning.clone(),
                    calls: calls.iter().cloned().map(PartialCall::from).collect(),
                });
            world
                .entity_mut(entity)
                .insert(AttachedTurn { calls, partial });
        } else {
            world.entity_mut(entity).remove::<AttachedTurn>();
        }
        for (seq, about, level, text) in &tab.state.notices {
            if *seq > tab.notice && about.as_ref().is_none_or(|id| id == &agent.id) {
                world.write_message(Notice {
                    agent: Some(entity),
                    level: *level,
                    text: text.clone(),
                });
                tab.notice = *seq;
            }
        }
        if self.catalog != tab.state.commands {
            for cmd in self.commands.drain(..) {
                world.despawn(cmd);
            }
            let local: HashSet<String> = world
                .query_filtered::<&Name, With<SlashCommand>>()
                .iter(world)
                .map(ToString::to_string)
                .collect();
            self.catalog = tab.state.commands.clone();
            for (name, help, text) in &self.catalog {
                if !local.contains(name) {
                    self.commands.push(register(world, name, help, *text));
                }
            }
        }
        choices::sync(world, entity, tab, &mut self.options);
        world.write_message(RequestRedraw);
    }
}

// A key binding is not an edit. Refusals must leave the draft alone.
fn bound(entity: Entity, text: &str, workspace: &mut Workspace, commands: &mut Commands) {
    if workspace.agent != Some(entity) || control::local(text, workspace, commands) {
        return;
    }
    if let Some(tab) = workspace.current()
        && let Some(agent) = tab.state.shown.clone()
        && !tab.send(Intent::Command {
            agent,
            line: text.trim_start_matches('/').into(),
        })
    {
        commands.write_message(Notice::warn(entity, "Command not sent: no live connection"));
    }
}

fn register(world: &mut World, name: &str, help: &str, text: bool) -> Entity {
    let line = name.to_owned();
    let (entity, args) = if text {
        let id = world.register_system(
            move |In(input): In<CommandArgs>,
                  mut commands: Commands,
                  mut workspace: ResMut<Workspace>| {
                let mut text = line.clone();
                if !input.args.is_empty() {
                    text.push(' ');
                    text.push_str(&input.args);
                }
                bound(input.agent, &text, &mut workspace, &mut commands);
            },
        );
        (id.entity(), Args::Text)
    } else {
        let id = world.register_system(
            move |In(input): In<NoArgs>,
                  mut commands: Commands,
                  mut workspace: ResMut<Workspace>| {
                bound(input.agent, &line, &mut workspace, &mut commands);
            },
        );
        (id.entity(), Args::None)
    };
    world.entity_mut(entity).insert((
        Name::new(name.to_owned()),
        SlashCommand {
            help: help.into(),
            args,
        },
    ));
    entity
}

fn capture(world: &mut World) -> Position {
    Position::capture(world)
}
fn restore(world: &mut World, pos: &Position) {
    pos.apply(world);
}

fn advance(world: &mut World) {
    let wake = world.resource::<Wake>().clone();
    world.resource_scope(|world, mut workspace: Mut<Workspace>| {
        for tab in &mut workspace.tabs {
            tab.receive(&wake);
        }
        workspace.paint(world);
    });
}

// Resolve the recipient after the whole key burst. A switch can despawn
// the submitting entity before Update, but not its tab or logical agent.
fn return_drafts(
    mut workspace: ResMut<Workspace>,
    mut recalled: MessageWriter<Recalled>,
    mut notices: MessageWriter<Notice>,
) {
    let Some(entity) = workspace.agent else {
        return;
    };
    let Some(tab) = workspace.current() else {
        return;
    };
    let Some(agent) = &tab.state.shown else {
        return;
    };
    for draft in tab.returned.remove(agent).into_iter().flatten() {
        let (text, why) = match draft {
            Returned::Owner(text, why) => (text, why),
            Returned::Transport(text, message) => {
                notices.write(Notice::warn(entity, message));
                (text, None)
            }
        };
        recalled.write(Recalled {
            agent: entity,
            text,
            why,
        });
    }
}

fn submit(event: On<Deliver>, mut commands: Commands, mut workspace: ResMut<Workspace>) {
    if workspace.agent != Some(event.entity) {
        return;
    }
    let msg = &event.message;
    let text = msg.text().to_owned();
    if !msg.literal && control::local(&text, &workspace, &mut commands) {
        return;
    }
    let Some(tab) = workspace.current() else {
        return;
    };
    if let Some(agent) = tab.state.shown.clone()
        && !tab.send(Intent::Submit {
            agent: agent.clone(),
            text: text.clone(),
            mode: msg.mode,
            literal: msg.literal,
        })
    {
        tab.returned
            .entry(agent)
            .or_default()
            .push(Returned::Transport(
                text,
                "Not sent: no live connection".into(),
            ));
    }
}

fn answer(
    event: On<Pick>,
    choices: Query<&RemoteChoice>,
    mut commands: Commands,
    mut workspace: ResMut<Workspace>,
) {
    if let Ok(choice) = choices.get(event.entity)
        && workspace.options.get(&choice.0) == Some(&event.entity)
        && let Some(tab) = workspace.current()
    {
        let answer = event
            .chosen
            .as_ref()
            .map(|c| (c.items.clone(), c.text.clone()));
        // Attached questions have no local effect to settle and remove.
        if tab
            .state
            .choices
            .iter()
            .any(|list| list.token == choice.0 && list.question.is_some())
        {
            commands.entity(event.entity).try_despawn();
        }
        if !tab.send(Intent::Pick {
            token: choice.0,
            answer,
        }) {
            tab.status = "answer not sent".into();
            tab.changed = true;
            workspace.options.remove(&choice.0);
        }
    }
}

fn interrupt(event: On<StopTurn>, mut workspace: ResMut<Workspace>) {
    if workspace.agent != Some(event.event_target()) {
        return;
    }
    if let Some(tab) = workspace.current()
        && let Some(agent) = tab.state.shown.clone()
    {
        tab.send(Intent::Interrupt { agent });
    }
}

/// Run a presentation-only app. `plugins` installs the client's own extensions.
pub fn run(plugins: impl FnOnce(&mut App)) -> AppExit {
    if !rig_mux::wire::compatible() {
        eprintln!("rig: incompatible client protocol");
        return AppExit::from_code(2);
    }
    let mut app = App::new();
    app.add_plugins(HeadlessPlugins);
    configure(&mut app, true);
    app.add_systems(Startup, handoff::start)
        .add_systems(Last, handoff::supervise);
    plugins(&mut app);
    #[cfg(feature = "window")]
    app.add_plugins(rig_tui::WindowPlugin);
    app.run()
}

fn configure(app: &mut App, terminal: bool) {
    app.insert_resource(Invoked {
        terminal,
        ..Default::default()
    })
    .add_plugins((PickPlugin, rig_tui::TuiPlugins))
    .add_message::<Notice>()
    .add_message::<Recalled>()
    .add_message::<EffectRecorded>()
    .init_resource::<Workspace>()
    .add_systems(First, advance)
    .add_systems(Update, return_drafts.before(AgentLoop))
    .add_observer(submit)
    .add_observer(answer)
    .add_observer(interrupt)
    .add_observer(|_: On<Exit>, mut exits: MessageWriter<AppExit>| {
        exits.write(AppExit::Success);
    });
    use rig_tui::coding::CodingTool::{Edit, Read, Shell, Write};
    for tool in [Read, Edit, Write, Shell] {
        tool.install(app);
    }
    app.insert_resource(PathCompletion::loading())
        .insert_resource(LocalAttachments(false));
    choices::install(app);
    control::install(app);
}

#[cfg(test)]
mod tests;
