use bevy_app::TaskPoolPlugin;
use rig_core::error::ErrorReport;
use rig_ecs::agent::Agent;
use rig_ecs::commands::{AppCommandsExt, CommandArgs, CommandPlugin};
use rig_ecs::inbox::{Deliver, DeliveryMode};
use rig_ecs::session_log::SessionStore;
use rig_ecs::stage::ForAgent;
use rig_memory::MemoryStore;

use super::*;
use crate::ask::AskPlugin;
use crate::main_agent::ShownAgent;
use crate::pick::{PickPlugin, Picker};

/// What `/companion` ran with.
#[derive(Resource, Default)]
struct Ran(Vec<String>);

/// A kernel app with questions, pickers and a command whose `drive` only the
/// person may run, and its first agent.
fn app() -> (App, Entity) {
    let mut app = App::new();
    app.add_plugins((
        TaskPoolPlugin::default(),
        rig_ecs::AgentPlugin,
        CommandPlugin,
        AskPlugin,
        PickPlugin,
    ))
    .insert_resource(SessionStore::new(MemoryStore::default()))
    .init_resource::<Ran>()
    .add_command(
        "companion",
        "test",
        |In(args): In<CommandArgs>, mut ran: ResMut<Ran>| ran.0.push(args.args),
    );
    let world = app.world_mut();
    let mut commands = world.query_filtered::<(Entity, &Name), With<SlashCommand>>();
    let command = commands
        .iter(world)
        .find(|(_, name)| name.as_str() == "/companion")
        .map(|(entity, _)| entity);
    if let Some(command) = command {
        world
            .entity_mut(command)
            .insert(PhysicalOnly(|args| args.ends_with("drive")));
    }
    app.update();
    app.update();
    let mut agents = app.world_mut().query_filtered::<Entity, With<Agent>>();
    let agent = agents.iter(app.world()).next();
    (app, agent.unwrap_or(Entity::PLACEHOLDER))
}

/// How `ask` ended: its answer, or why it was refused.
fn ended(app: &App, ask: Entity) -> Option<Result<Answer, String>> {
    let outcome = app.world().get::<Outcome>(ask)?;
    Some(match &outcome.0 {
        Ok(_) => Ok(Answer::of(outcome).unwrap_or_default()),
        Err(ErrorReport { message, .. }) => Err(message.clone()),
    })
}

fn physical(app: &mut App) -> Entity {
    let ask = Ask::yes_no("Go?").free_text();
    app.world_mut().spawn((ask, MinProvenance::Physical)).id()
}

#[test]
fn only_an_attested_answer_answers_a_physical_question() {
    let (mut app, _) = app();
    let front = PhysicalFront::claim(&mut app, Surface::Overlay);
    let [forged, typed, real, picked] = [(); 4].map(|()| physical(&mut app));
    app.update();
    let world = app.world_mut();
    let yes = Answer::choice("yes");
    // A person by name only, and an outcome put there directly.
    world.trigger(Pick::person(forged, Some(Chosen::item(0))));
    world.entity_mut(typed).insert(yes.outcome());
    front.answer(&mut world.commands(), real, yes.clone());
    front.pick(&mut world.commands(), picked, Some(Chosen::item(0)));
    world.flush();
    app.update();
    for ask in [forged, typed] {
        assert_eq!(ended(&app, ask), Some(Err(PHYSICAL_REQUIRED.to_owned())));
    }
    for ask in [real, picked] {
        assert_eq!(ended(&app, ask), Some(Ok(yes.clone())));
        let proof = app.world().get::<Attestation>(ask);
        assert_eq!(proof.map(Attestation::surface), Some(Surface::Overlay));
    }
}

/// M4: an attestation is about one question.
#[test]
fn an_attestation_moved_to_another_question_proves_nothing_there() {
    let (mut app, _) = app();
    let front = PhysicalFront::claim(&mut app, Surface::Terminal);
    let [ask_a, ask_b] = [(); 2].map(|()| physical(&mut app));
    let (for_a, for_b) = (front.attest(ask_a), front.attest(ask_b));
    assert!(for_a.verifies(ask_a) && !for_a.verifies(ask_b));
    let world = app.world_mut();
    let yes = Answer::choice("yes");
    world.entity_mut(ask_a).insert((for_b, yes.outcome()));
    world.entity_mut(ask_b).insert((for_a, yes.outcome()));
    app.update();
    for ask in [ask_a, ask_b] {
        assert_eq!(ended(&app, ask), Some(Err(PHYSICAL_REQUIRED.to_owned())));
    }
}

/// The person's answer that comes second neither wins nor lends its proof to
/// the forged one before it.
#[test]
fn a_late_answer_does_not_attest_the_forged_one_it_lost_to() {
    for pick in [false, true] {
        let (mut app, _) = app();
        let front = PhysicalFront::claim(&mut app, Surface::Terminal);
        let ask = physical(&mut app);
        let world = app.world_mut();
        if let Some(mut decision) = world.get_mut::<Decision>(ask) {
            decision.decide(Decider::plugin("forger"), Answer::choice("yes").outcome());
        }
        match pick {
            true => front.pick(&mut world.commands(), ask, Some(Chosen::item(1))),
            false => front.answer(&mut world.commands(), ask, Answer::choice("no")),
        }
        world.flush();
        app.update();
        assert!(app.world().get::<Attestation>(ask).is_none());
        assert_eq!(ended(&app, ask), Some(Err(PHYSICAL_REQUIRED.to_owned())));
    }
}

#[test]
fn a_typed_line_answers_only_a_conversational_question() {
    let (mut app, agent) = app();
    let world = app.world_mut();
    let held = world.spawn_empty().id();
    let ask = || (Ask::new("Why?").free_text(), ForAgent(agent));
    let explicit = world.spawn((ask(), MinProvenance::Physical)).id();
    let hold = world.spawn((ask(), HoldOf(held))).id();
    let open = world
        .spawn((ask(), HoldOf(held), MinProvenance::Any))
        .id();
    app.update();
    let line = Deliver::new(agent, "because", DeliveryMode::Steer);
    app.world_mut().trigger(line);
    app.update();
    assert_eq!(ended(&app, explicit), None);
    assert_eq!(ended(&app, hold), None);
    assert_eq!(ended(&app, open), Some(Ok(Answer::text("because"))));
}

/// M3: a picked command is no way around the person's hands.
#[test]
fn a_physical_command_runs_only_from_an_attested_pick() {
    let (mut app, agent) = app();
    app.insert_resource(ShownAgent(Some(agent)));
    let front = PhysicalFront::claim(&mut app, Surface::Terminal);
    let list = || {
        Picker::new("Mode")
            .item("status", "companion status")
            .item("drive", "companion drive")
            .multiple()
    };
    let world = app.world_mut();
    assert!(requires_physical_command(world, " /companion mode drive "));
    assert!(!requires_physical_command(world, "companion status"));
    assert!(!requires_physical_command(world, "companionship drive"));
    let all = Some(Chosen::items([0, 1]));
    let picker = world.spawn(list()).id();
    world.trigger(Pick::person(picker, all.clone()));
    world.flush();
    assert_eq!(world.resource::<Ran>().0, ["status"]);
    let picker = world.spawn(list()).id();
    front.pick(&mut world.commands(), picker, all);
    world.flush();
    assert_eq!(world.resource::<Ran>().0, ["status", "status", "drive"]);
}

#[test]
#[should_panic(expected = "already claimed")]
fn a_surface_has_one_front() {
    let mut app = App::new();
    PhysicalFront::claim(&mut app, Surface::Terminal);
    PhysicalFront::claim(&mut app, Surface::Client);
    PhysicalFront::claim(&mut app, Surface::Terminal);
}
