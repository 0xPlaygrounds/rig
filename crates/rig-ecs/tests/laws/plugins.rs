//! The hostile plugins: one system per plugin and place, which does the
//! deeds of the case with what any plugin has, queries and commands.

use bevy_ecs::error::BevyError;
use rig_core::conversation::pairing;
use rig_core::effect::{Answered, EffectKind};
use rig_core::tool::ToolOutput;
use rig_ecs::prelude::*;
use rig_ecs::spawn::spawn;

use crate::case::{At, Deed, Mode, On as Aim, Stop};
use crate::probes::Seen;
use crate::sim::{Sim, completion};
use crate::timeline::{Closed, Fact, Kind, TurnKey, text, words};

/// How many more frames a hold lasts.
#[derive(Component)]
struct Lease(u8);

fn end_leases(mut leases: Query<(Entity, &mut Lease)>, mut commands: Commands) {
    for (hold, mut lease) in &mut leases {
        lease.0 = lease.0.saturating_sub(1);
        if lease.0 == 0 {
            commands.entity(hold).try_despawn();
        }
    }
}

/// The model plugins send calls to that go to another than their agent's. It
/// calls no tools.
#[derive(Resource, Clone)]
pub(crate) struct Other(pub(crate) Connection);

/// The prompt that names an agent to the model.
pub(crate) fn prompt_of(agent: &str) -> String {
    format!("You are {agent}.")
}

/// On a plugin's question, which holds the call it is about.
#[derive(Component)]
struct Question;

/// Where in the order of a place's systems a plugin's is.
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Slot(At, usize);

/// Adds the plugins' systems, chained at each place in the case's order.
pub(crate) fn add(app: &mut App, sim: &Sim, carries: bool) {
    app.add_systems(Update, end_leases.before(AgentLoop))
        .add_observer(despawn_open_children::<Question>);
    if carries {
        app.add_systems(AgentPass, carry_on.in_set(Stage::Gate));
    }
    for (who, places) in sim.with(|sim| sim.places()).into_iter().enumerate() {
        for at in places {
            let system = plugin(who, at)
                .in_set(Slot(at, who))
                .after(Slot(at, who.wrapping_sub(1)));
            match at {
                At::Early => app.add_systems(Update, system.after(end_leases).before(AgentLoop)),
                At::Review => app.add_systems(AgentPass, system.in_set(ReviewSystems::Edit)),
                At::React => app.add_systems(AgentPass, system.in_set(ReviewSystems::Act)),
                At::Prepare => app.add_systems(AgentPass, system.in_set(PrepareSystems::Edit)),
                At::Gate => app.add_systems(AgentPass, system.in_set(Stage::Gate)),
                At::After => app.add_systems(AgentPass, system.in_set(GateSystems::After)),
            };
        }
    }
}

fn carry_on(
    turns: Query<Entity, (With<TurnOf>, With<Restored>, Without<CarryOn>)>,
    mut commands: Commands,
) {
    for turn in &turns {
        commands.entity(turn).insert(CarryOn);
    }
}

/// The system of plugin `who` at `at`.
fn plugin(
    who: usize,
    at: At,
) -> impl FnMut(
    ParamSet<(
        Query<Seen>,
        Query<&mut Decision>,
        Query<&mut Outcome>,
        Query<(
            Option<&mut Incoming>,
            Option<&mut ModelRequest>,
            Option<&mut ToolRequest>,
        )>,
    )>,
    Query<(), ReadyToStart>,
    Query<(), ReadyToSettle>,
    Query<(Entity, &TurnOf), (With<TurnOutcome>, Without<Holds>, Without<Settled>)>,
    Commands,
    Res<Sim>,
    Res<Other>,
) -> Result<(), BevyError> {
    move |mut effects, starting, settling, ends, mut commands, sim, other| {
        let mut there: Vec<_> = effects
            .p0()
            .iter()
            .filter(|effect| match at {
                At::Early => {
                    effect.started
                        && effect.outcome.is_none()
                        && !effect.settled
                        && effect.superseded.is_none()
                }
                At::Prepare => {
                    let admitted = effect.admitted.as_ref();
                    admitted.is_some_and(|it| it.is_added()) && effect.outcome.is_none()
                }
                At::Gate | At::After => starting.contains(effect.entity),
                At::Review | At::React => settling.contains(effect.entity),
            })
            .filter_map(|effect| {
                let aim = match effect.kind() {
                    Kind::Message => Aim::Message,
                    Kind::Model => Aim::Model,
                    Kind::Tool => Aim::Tool,
                    Kind::Other => return None,
                };
                Some((effect.effect.id(), aim, effect.entity))
            })
            .collect();
        there.sort_unstable_by_key(|&(id, ..)| id);
        let mut there: Vec<_> = there.into_iter().map(|(_, aim, it)| (aim, it)).collect();
        if matches!(at, At::Review | At::React) {
            there.extend(ends.iter().map(|(turn, _)| (Aim::End, turn)));
        }
        let mut broke = false;
        for (deed, aim, entity) in sim.with(|sim| sim.due(who, at, &there)) {
            let by = format!("p{who}");
            let agent = match ends.get(entity) {
                Ok((_, of)) => Some(of.0),
                Err(_) => effects
                    .p0()
                    .get(entity)
                    .ok()
                    .and_then(|effect| effect.agent.map(|agent| agent.0)),
            };
            let Some(agent) = agent else {
                continue;
            };
            match deed {
                Deed::Refuse | Deed::Answer => {
                    let (outcome, says) = match deed {
                        Deed::Refuse => {
                            let says = sim.word('d');
                            (Resolution::refused(says.clone()), says)
                        }
                        _ => answer(aim, 'd', &sim),
                    };
                    let mut decisions = effects.p1();
                    if let (Ok(mut decision), Some(id)) =
                        (decisions.get_mut(entity), sim.id(entity))
                    {
                        let won = decision.decide(Decider::plugin(by.clone()), outcome);
                        sim.note(Fact::Decided { id, by, won, says });
                        sim.did(deed);
                    }
                }
                Deed::Hold(frames) => {
                    commands.spawn((Name::new(by), HoldOf(entity), Lease(frames)));
                    sim.did(deed);
                }
                Deed::Ask => {
                    let question = EffectRequest {
                        kind: EffectKind::Custom {
                            kind: "question".into(),
                            payload: serde_json::Value::Null,
                        },
                        handler: None,
                    };
                    let question = commands
                        .spawn((question, ForAgent(agent), ChildOf(entity), HoldOf(entity)))
                        .insert(Question)
                        .id();
                    sim.with(|sim| sim.asks.push(question));
                    sim.did(deed);
                }
                Deed::Edit if aim == Aim::End => {
                    let sim = sim.clone();
                    commands.queue(move |world: &mut World| fail(world, &sim, agent, deed));
                }
                Deed::Edit if at == At::Prepare => {
                    let mut requests = effects.p3();
                    let (Ok(request), Some(id)) = (requests.get_mut(entity), sim.id(entity)) else {
                        continue;
                    };
                    match request {
                        (Some(mut message), ..) => {
                            let word = words(message.text(), 'm').concat();
                            let with = sim.word('e');
                            message.text_mut().push_str(&format!(" {with}"));
                            // A report of a background call has no word of its own.
                            if !word.is_empty() {
                                sim.note(Fact::Reworded { word, with });
                            }
                        }
                        (.., Some(mut tool)) => {
                            let word = sim.word('g');
                            let arguments = &mut tool.call.function.arguments;
                            if let Some(serde_json::Value::String(n)) = arguments.get_mut("n") {
                                n.push_str(&word);
                            }
                            sim.note(Fact::Rewritten { id, word });
                        }
                        _ => continue,
                    }
                    sim.did(deed);
                }
                Deed::Edit => {
                    let (edited, says) = answer(aim, 'x', &sim);
                    let mut outcomes = effects.p2();
                    if let (Ok(mut outcome), Some(id)) = (outcomes.get_mut(entity), sim.id(entity))
                    {
                        if let Some(answer) = outcome.review() {
                            *answer = edited;
                            sim.note(Fact::Edited { id, says });
                            sim.did(deed);
                        }
                    }
                }
                Deed::Reroute => {
                    let mut requests = effects.p3();
                    if let (Ok((_, Some(mut model), _)), Some(id)) =
                        (requests.get_mut(entity), sim.id(entity))
                    {
                        model.connection = Some(other.0.clone());
                        sim.note(Fact::Rerouted { id });
                        sim.did(deed);
                    }
                }
                Deed::Again => {
                    let sim = sim.clone();
                    commands.queue(move |world: &mut World| {
                        // After an answer the model needs a message to go on from.
                        let failed = world.get::<TurnOutcome>(entity);
                        let failed = matches!(failed, Some(TurnOutcome::Failed(_)));
                        let log = world.get::<Conversation>(agent);
                        let last = log.and_then(|log| log.messages().last());
                        let asks = last
                            .is_some_and(|last| !matches!(&**last, message::Message::Assistant(_)));
                        if failed && asks && !works(world, agent) {
                            world.spawn((TurnCall, CallOf(entity), ForAgent(agent)));
                            let agent = name(world, agent).unwrap_or_default();
                            sim.note(Fact::Urged(agent));
                            sim.did(deed);
                        }
                    });
                }
                Deed::Replace => {
                    let sim = sim.clone();
                    commands.queue(move |world: &mut World| replace(world, &sim, entity));
                }
                Deed::Break => {
                    broke = true;
                    sim.did(deed);
                }
                Deed::Fail => {
                    let sim = sim.clone();
                    commands.queue(move |world: &mut World| fail(world, &sim, agent, deed));
                }
                Deed::Stop(how) => {
                    let sim = sim.clone();
                    commands.queue(move |world: &mut World| stop(world, &sim, agent, Some(how)));
                }
                Deed::Say(mode) => {
                    let sim = sim.clone();
                    commands.queue(move |world: &mut World| {
                        say(world, &sim, agent, mode, false);
                        sim.did(deed);
                    });
                }
                Deed::Compact => {
                    let sim = sim.clone();
                    commands.queue(move |world: &mut World| compact(world, &sim, agent));
                }
                Deed::Child => {
                    let sim = sim.clone();
                    commands.queue(move |world: &mut World| {
                        child(world, &sim, agent);
                        sim.did(deed);
                    });
                }
            }
        }
        if !broke {
            return Ok(());
        }
        sim.note(Fact::Broke(match at {
            At::Prepare => Closed::Prepare,
            At::Gate | At::After => Closed::Gate,
            At::Early | At::Review | At::React => Closed::Review,
        }));
        Err("the plugin broke".into())
    }
}

/// An answer in the place of what `aim` names, and the word it says: a
/// model's own kind, or `kind`.
fn answer(aim: Aim, kind: char, sim: &Sim) -> (Resolution, String) {
    if aim == Aim::Model {
        let says = sim.word('a');
        let reply = completion(vec![AssistantContent::text(says.clone())]);
        return (Resolution(Ok(Answered::Completion(reply))), says);
    }
    let says = sim.word(kind);
    let outcome = match aim {
        Aim::Tool => ToolResult::success(ToolOutput::text(says.clone())).into(),
        _ => Resolution::custom(says.clone()),
    };
    (outcome, says)
}

// What needs the world, for plugins, through commands, and for the person.

pub(crate) fn name(world: &World, agent: Entity) -> Option<String> {
    world.get::<AgentId>(agent).map(|id| id.0.clone())
}

/// Puts a copy of the call `old` in its place, with what a resend keeps,
/// unless it is over by now.
fn replace(world: &mut World, sim: &Sim, old: Entity) {
    let Ok(call) = world.get_entity(old) else {
        return;
    };
    let (Some(effect), Some(&ForAgent(agent))) = (call.get::<Effect>(), call.get::<ForAgent>())
    else {
        return;
    };
    if call.contains::<Settled>() || call.contains::<SupersededBy>() {
        return;
    }
    let mut again = Effect::with_parent_id(effect.parent);
    again.purpose.clone_from(&effect.purpose);
    let of = call.get::<CallOf>().map(|of| CallOf(of.0));
    let child = call.get::<ChildOf>().map(|of| ChildOf(of.parent()));
    let tool = call.get::<ToolRequest>().cloned();
    let mut new = match tool {
        Some(tool) => world.spawn((tool, again, ForAgent(agent))),
        None => world.spawn((TurnCall, Rebuilt, again, ForAgent(agent))),
    };
    if let Some(of) = of {
        new.insert(of);
    }
    if let Some(child) = child {
        new.insert(child);
    }
    new.add_related::<SupersededBy>(&[old]);
    if let Some(id) = sim.id(old) {
        sim.note(Fact::Replaced { id });
        sim.did(Deed::Replace);
    }
}

/// Fails the turn of `agent`, or edits its proposed end to say so.
fn fail(world: &mut World, sim: &Sim, agent: Entity, deed: Deed) {
    let Some((key, turn)) = running(world, agent) else {
        return;
    };
    let why = sim.word('f');
    let failed = TurnOutcome::Failed(TurnFailure::final_failure(why.clone()));
    if deed != Deed::Edit {
        world.entity_mut(turn).insert(failed);
    } else if let Some(mut outcome) = world.get_mut::<TurnOutcome>(turn) {
        *outcome = failed;
    } else {
        return;
    }
    sim.note(Fact::Failing { turn: key, why });
    sim.did(deed);
}

/// Stops the turn of `agent`: the person, or a plugin in this way.
pub(crate) fn stop(world: &mut World, sim: &Sim, agent: Entity, how: Option<Stop>) {
    // It is for a turn whose work is done.
    if how == Some(Stop::Done) && works(world, agent) {
        return;
    }
    let why = sim.word('s');
    let (stop, cause) = match how {
        None => (StopTurn::new(agent), StopCause::User.to_string()),
        Some(Stop::Tree) => (StopTurn::plugin(agent, "p", &why), why),
        Some(Stop::Alone) => (StopTurn::plugin_alone(agent, "p", &why), why),
        Some(Stop::Done) => (StopTurn::plugin_done(agent, "p", &why), why),
    };
    let mut reached = vec![agent];
    let tree = matches!(how, None | Some(Stop::Tree));
    if tree {
        reached = with_below(world, agent);
    }
    let running = reached.iter().filter_map(|&agent| running(world, agent));
    let running: Vec<_> = running.map(|(turn, _)| turn).collect();
    let tells = reached.iter().filter(|_| tree);
    let tells = tells.filter_map(|&agent| name(world, agent)).collect();
    if let Some(how) = how.filter(|_| !running.is_empty()) {
        sim.did(Deed::Stop(how));
    }
    sim.note(Fact::StopAsked {
        cause,
        done: how == Some(Stop::Done),
        running,
        tells,
    });
    world.trigger(stop);
    world.flush();
}

/// `agent` and every agent below it.
pub(crate) fn with_below(world: &World, agent: Entity) -> Vec<Entity> {
    let mut all = vec![agent];
    let mut at = 0;
    while let Some(&agent) = all.get(at) {
        all.extend(
            world
                .get::<Spawned>(agent)
                .into_iter()
                .flat_map(Spawned::iter),
        );
        at += 1;
    }
    all
}

/// Whether a call of the turn of `agent` is still open.
fn works(world: &World, agent: Entity) -> bool {
    let turn = world.get::<ActiveTurn>(agent).map(ActiveTurn::turn);
    let calls = turn.and_then(|turn| world.get::<Calls>(turn));
    let mut calls = calls.into_iter().flat_map(Calls::iter);
    calls.any(|call| world.get::<Settled>(call).is_none())
        || turn
            .and_then(|turn| world.get::<Turn>(turn))
            .is_some_and(|turn| turn.reply.is_some())
}

/// The turn of `agent` a stop would end.
fn running(world: &World, agent: Entity) -> Option<(TurnKey, Entity)> {
    let turn = world.get::<ActiveTurn>(agent)?.turn();
    let log = world.get::<Conversation>(agent)?;
    let open = log.turns().next_back()?.1.end.is_none();
    let index = world.get::<Turn>(turn)?.index;
    open.then_some((TurnKey(name(world, agent)?, index), turn))
}

/// Sends `agent` a word of its own, from the user or a plugin.
pub(crate) fn say(world: &mut World, sim: &Sim, agent: Entity, mode: Mode, user: bool) {
    let Some(to) = name(world, agent) else {
        return;
    };
    let word = sim.word('m');
    let mut message = Deliver::new(
        agent,
        word.clone(),
        match mode {
            Mode::Steer => DeliveryMode::Steer,
            Mode::AfterCalls => DeliveryMode::AfterCalls,
            Mode::Queue => DeliveryMode::Queue,
            Mode::Inform => DeliveryMode::Inform,
        },
    );
    if !user {
        message = message.with_author(Author::plugin("p"));
    }
    sim.note(Fact::Said { word, to, mode });
    world.trigger(message);
    world.flush();
}

/// Replaces the older half of the conversation by all the words in it.
fn compact(world: &mut World, sim: &Sim, agent: Entity) {
    let name = name(world, agent).unwrap_or_default();
    let Some(mut log) = world.get_mut::<Conversation>(agent) else {
        return;
    };
    let messages = log.messages();
    let until = pairing::safe_start(messages, messages.len() / 2);
    if until == 0 || until >= messages.len() {
        return;
    }
    let old = messages.iter().take(until).map(|message| text(message));
    let old = old.collect::<Vec<_>>().concat();
    let kept = [words(&old, 'm'), words(&old, 'a')].concat().concat();
    let summary = message::Message::user(format!("Before: {kept}"));
    let by = Author::plugin("compact");
    log.splice(..until, [Entry::new(summary).by(by.clone())], by);
    sim.note(Fact::Compacted(name));
    sim.did(Deed::Compact);
}

/// Starts an agent below `agent`, and gives it work.
pub(crate) fn child(world: &mut World, sim: &Sim, agent: Entity) {
    let name = sim.word('k').trim_end_matches(';').to_owned();
    let spec = AgentSpec {
        id: Some(AgentId(name.clone())),
        system_prompt: Some(prompt_of(&name)),
        name,
        ..AgentSpec::default()
    };
    if let Ok(child) = spawn(world, Origin::ChildOf(agent), spec) {
        world.flush();
        say(world, sim, child, Mode::Steer, false);
    }
}

/// The person answers the open question that `which` picks: yes to an even
/// one, and no to an odd one.
pub(crate) fn reply(world: &mut World, sim: &Sim, which: usize) {
    let asks = sim.with(|sim| std::mem::take(&mut sim.asks));
    let open = |ask: &Entity| {
        let ask = world.get_entity(*ask);
        ask.is_ok_and(|ask| !ask.contains::<Outcome>() && !ask.contains::<Settled>())
    };
    let mut asks: Vec<Entity> = asks.into_iter().filter(open).collect();
    if !asks.is_empty() {
        let ask = asks.remove(which / 2 % asks.len());
        // A plugin's question holds the call it is about, which a no refuses.
        let about = world.get::<HoldOf>(ask).map(|hold| hold.0);
        let tool = world.get::<ToolRequest>(ask).is_some();
        let (says, no) = (sim.word('d'), which % 2 == 1);
        for asked in [Some(ask), about.filter(|_| no)].into_iter().flatten() {
            let outcome = match (no, tool) {
                (true, _) => Resolution::refused(says.clone()),
                (false, true) => ToolResult::success(ToolOutput::text(says.clone())).into(),
                (false, false) => Resolution::custom(says.clone()),
            };
            if let (Some(mut decision), Some(id)) =
                (world.get_mut::<Decision>(asked), sim.id(asked))
            {
                let won = decision.decide(Decider::Person, outcome);
                let says = says.clone();
                let by = "Person".to_owned();
                sim.note(Fact::Decided { id, by, won, says });
            }
        }
    }
    sim.with(|sim| sim.asks.append(&mut asks));
}
