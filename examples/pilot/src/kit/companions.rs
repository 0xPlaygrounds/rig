//! Small plugins the scenarios need beside the one under test. Each has a
//! name, on what it adds, and is one type with many instances.

use std::collections::HashSet;
use std::time::Duration;

use bevy_time::DelayedCommandsExt;
use rig_harness::prelude::*;

/// What a companion waits with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum What {
    /// Each model request of a turn, about to be sent.
    Requests,
    /// Each call of this tool, about to run.
    Calls(&'static str),
    /// The result of each call of this tool.
    Results(&'static str),
    /// The end of each turn.
    Ends,
    /// Each message to an agent that is not the user's.
    Reports,
}

/// How long it waits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Until {
    /// For so many milliseconds of the app's clock.
    Millis(u64),
    /// Until the user stops the agent.
    Stopped,
    /// For ever, unless its turn ends.
    Never,
}

#[derive(Clone, Debug)]
enum Does {
    Refuses(&'static str, String),
    Asks(&'static str, String),
    Holds(What, Until, usize),
    AddsSection(String, String),
    DropsTool(String),
    Says(String, String),
    Lists(String, String, Vec<String>),
}

/// A plugin called `name` that does one thing.
#[derive(Clone, Debug)]
pub(crate) struct Companion {
    name: &'static str,
    does: Does,
    /// The agent it is about, or every one.
    agent: Option<String>,
}

impl Companion {
    fn new(name: &'static str, does: Does) -> Self {
        let agent = None;
        Self { name, does, agent }
    }

    /// Refuses each call of `tool` whose arguments say `text`.
    pub(crate) fn refuses(name: &'static str, tool: &'static str, text: &str) -> Self {
        Self::new(name, Does::Refuses(tool, text.to_owned()))
    }

    /// Asks `Run <command>?` before each call of `tool` whose arguments say
    /// `text`, with the choices `Yes` and `No`; refuses it when nobody is
    /// there to answer.
    pub(crate) fn asks(name: &'static str, tool: &'static str, text: &str) -> Self {
        Self::new(name, Does::Asks(tool, text.to_owned()))
    }

    /// Keeps `what` waiting `until` then.
    pub(crate) fn holds(name: &'static str, what: What, until: Until) -> Self {
        Self::new(name, Does::Holds(what, until, 0))
    }

    /// Adds the section `title` to every agent's instructions.
    pub(crate) fn adds_section(name: &'static str, title: &str, text: &str) -> Self {
        Self::new(name, Does::AddsSection(title.to_owned(), text.to_owned()))
    }

    /// Leaves `tool` out of each request.
    pub(crate) fn drops_tool(name: &'static str, tool: &str) -> Self {
        Self::new(name, Does::DropsTool(tool.to_owned()))
    }

    /// Has the command `/command`, which tells the user `text`.
    pub(crate) fn says(name: &'static str, command: &str, text: &str) -> Self {
        Self::new(name, Does::Says(command.to_owned(), text.to_owned()))
    }

    /// Has the command `/command`, which opens the list `title` and tells
    /// the user `chosen: <item>`.
    pub(crate) fn lists(name: &'static str, command: &str, title: &str, items: &[&str]) -> Self {
        let items = items.iter().map(|&item| item.to_owned()).collect();
        let does = Does::Lists(command.to_owned(), title.to_owned(), items);
        Self::new(name, does)
    }

    /// The same, for the agent `agent` alone.
    pub(crate) fn only_for(self, agent: &str) -> Self {
        let agent = Some(agent.to_owned());
        Self { agent, ..self }
    }

    /// The same, letting the first `many` pass.
    pub(crate) fn after(mut self, many: usize) -> Self {
        if let Does::Holds(_, _, passes) = &mut self.does {
            *passes = many;
        }
        self
    }

    fn is_for(&self, agent: Option<&Name>) -> bool {
        // The session's first agent has no name of its own.
        let wanted = self.agent.as_deref();
        let wanted = wanted.map(|name| if name == super::MAIN { "agent" } else { name });
        wanted.is_none_or(|wanted| agent.is_some_and(|name| name.as_str() == wanted))
    }
}

/// The companion that spawned this, by its entity.
#[derive(Component)]
struct By(Entity);

/// On a call the user allowed.
#[derive(Component)]
struct Allowed;

fn is_call(request: &ToolRequest, tool: &str, text: &str) -> bool {
    let call = &request.call.function;
    call.name.as_str() == tool && call.raw_arguments().contains(text)
}

impl Plugin for Companion {
    fn is_unique(&self) -> bool {
        false
    }

    fn build(&self, app: &mut App) {
        let source = PluginSource {
            package: "kit".to_owned(),
            source: String::new(),
        };
        let me = app.world_mut().spawn((Name::new(self.name), source)).id();
        let (it, name) = (self.clone(), self.name);
        match self.does.clone() {
            Does::Refuses(tool, text) => {
                let refuse = move |mut calls: Query<
                    (&ToolRequest, &ForAgent, &mut Decision),
                    (ReadyToStart, ToolCalls),
                >,
                                   names: Query<&Name>| {
                    for (request, &ForAgent(agent), mut decision) in &mut calls {
                        if is_call(request, tool, &text) && it.is_for(names.get(agent).ok()) {
                            let why = Outcome::refused(format!("{name} refuses it"));
                            decision.decide(Decider::plugin(name), why);
                        }
                    }
                };
                app.add_systems(AgentPass, refuse.in_set(Stage::Gate));
            }
            Does::Asks(tool, text) => {
                let ask = move |mut calls: Query<
                    (Entity, &ToolRequest, &ForAgent, &mut Decision),
                    (ReadyToStart, ToolCalls, Without<Allowed>),
                >,
                                answerers: Answerers,
                                mut commands: Commands| {
                    for (call, request, &ForAgent(agent), mut decision) in &mut calls {
                        if decision.is_decided() || !is_call(request, tool, &text) {
                            continue;
                        }
                        if !answerers.can_answer(Some(agent)) {
                            let why = Outcome::refused("nobody can answer");
                            decision.decide(Decider::plugin(name), why);
                            continue;
                        }
                        let arguments = &request.call.function.arguments;
                        let what = arguments.values().next().and_then(|it| it.as_str());
                        let what = what.unwrap_or(tool);
                        let ask = Ask::yes_no(format!("Run {what}?"));
                        let hold = (HoldOf(call), ForAgent(agent), ProvidedBy(me), By(me));
                        commands.spawn((ask, hold));
                    }
                };
                let answered = move |asks: Query<
                    (Entity, &Outcome, &HoldOf, &By),
                    (With<Ask>, Added<Outcome>),
                >,
                                     mut calls: Query<&mut Decision, ToolCalls>,
                                     mut commands: Commands| {
                    for (question, outcome, &HoldOf(call), _) in
                        asks.iter().filter(|it| it.3.0 == me)
                    {
                        if Answer::of(outcome).is_some_and(|answer| answer.is("yes")) {
                            commands.entity(call).insert(Allowed);
                        } else if let Ok(mut decision) = calls.get_mut(call) {
                            let why = Outcome::refused("The user said no.");
                            decision.decide(Decider::plugin(name), why);
                        }
                        commands.entity(question).remove::<HoldOf>();
                    }
                };
                app.add_systems(AgentPass, (answered, ask).chain().in_set(Stage::Gate));
            }
            Does::Holds(what, until, passes) => hold(app, &it, me, what, until, passes),
            Does::AddsSection(title, text) => {
                let section = PromptSection::new(PromptSection::ORDER_PROJECT, title, text);
                app.world_mut().spawn((section, ProvidedBy(me)));
            }
            Does::DropsTool(tool) => {
                let drop = move |mut calls: Query<&mut ModelRequest, Added<Admitted>>| {
                    for mut call in &mut calls {
                        call.request_mut()
                            .tools
                            .retain(|it| it.name.as_str() != tool);
                    }
                };
                app.add_systems(AgentPass, drop.in_set(PrepareSystems::Edit));
            }
            Does::Says(command, text) => {
                let say = move |In(args): In<NoArgs>, mut notices: MessageWriter<Notice>| {
                    notices.write(Notice::info(args.agent, text.clone()));
                };
                app.add_command(&command, "A command of the test.", say);
            }
            Does::Lists(command, title, items) => {
                let list = move |In(args): In<NoArgs>, mut commands: Commands| {
                    let mut picker = Picker::new(title.clone()).for_agent(args.agent);
                    for item in &items {
                        picker = picker.item(item.clone(), "");
                    }
                    let items = items.clone();
                    let chosen = move |picked: On<Picked>, mut notices: MessageWriter<Notice>| {
                        let chosen = picked.chosen.as_ref().and_then(|it| it.items.first());
                        if let Some(item) = chosen.and_then(|at| items.get(*at)) {
                            notices.write(Notice::info(None, format!("chosen: {item}")));
                        }
                    };
                    commands.spawn((picker, ProvidedBy(me))).observe(chosen);
                };
                app.add_command(&command, "A list of the test.", list);
            }
        }
    }
}

/// What a companion may keep waiting.
#[derive(bevy_ecs::query::QueryData)]
struct Kept {
    entity: Entity,
    agent: &'static ForAgent,
    tool: Option<&'static ToolRequest>,
    turn_call: Has<TurnCall>,
    message: Option<&'static Incoming>,
    outcome: Has<Outcome>,
    ends: Has<TurnOutcome>,
    started: Has<Started>,
}

/// Keeps each `what` waiting with a hold of the companion's name.
fn hold(app: &mut App, it: &Companion, me: Entity, what: What, until: Until, passes: usize) {
    let (it, name) = (it.clone(), it.name);
    let stage = match what {
        What::Results(_) | What::Ends => Stage::Review,
        _ => Stage::Gate,
    };
    let keep =
        move |things: Query<Kept, (Without<Settled>, Or<(With<Admitted>, With<TurnOf>)>)>,
              names: Query<&Name>,
              mut seen: Local<HashSet<Entity>>,
              mut commands: Commands| {
            for thing in &things {
                let mine = match &what {
                    What::Requests => thing.turn_call && !thing.started && !thing.outcome,
                    What::Calls(tool) => {
                        let is = thing.tool.is_some_and(|call| is_call(call, tool, ""));
                        is && !thing.started && !thing.outcome
                    }
                    What::Results(tool) => {
                        thing.outcome && thing.tool.is_some_and(|call| is_call(call, tool, ""))
                    }
                    What::Ends => thing.ends,
                    What::Reports => {
                        let others = |it: &Incoming| it.author.kind != AuthorKind::User;
                        thing.message.is_some_and(others) && !thing.started && !thing.outcome
                    }
                };
                if !mine || !it.is_for(names.get(thing.agent.0).ok()) {
                    continue;
                }
                // Each once, and the first few not at all.
                if !seen.insert(thing.entity) || seen.len() <= passes {
                    continue;
                }
                let hold = (
                    Name::new(name),
                    HoldOf(thing.entity),
                    ProvidedBy(me),
                    By(me),
                );
                let hold = commands.spawn((hold, Keeper(thing.agent.0))).id();
                if let Until::Millis(millis) = until {
                    let release = move |world: &mut World| {
                        if let Ok(hold) = world.get_entity_mut(hold) {
                            hold.despawn();
                        }
                    };
                    let wait = Duration::from_millis(millis);
                    commands.delayed().duration(wait).queue(release);
                }
            }
        };
    app.add_systems(AgentPass, keep.in_set(stage));
    if until == Until::Stopped {
        let release = move |stop: On<StopReached>,
                            holds: Query<(Entity, &By, &Keeper)>,
                            mut commands: Commands| {
            for (hold, By(by), Keeper(agent)) in &holds {
                if *by == me && *agent == stop.event_target() {
                    commands.entity(hold).try_despawn();
                }
            }
        };
        app.add_observer(release);
    }
}

/// On a companion's hold: the agent whose work it keeps.
#[derive(Component)]
struct Keeper(Entity);
