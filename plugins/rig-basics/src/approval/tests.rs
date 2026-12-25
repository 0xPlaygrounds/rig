use bevy_app::TaskPoolPlugin;
use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use rig_core::effect::EffectKind;
use rig_ecs::agent::Agent;
use rig_ecs::session_log::SessionStore;
use rig_ecs::stage::{
    AgentPass, EffectRequest, ForAgent, Outcome, PluginEffects, ReadyToStart, Stage, Started,
};
use rig_memory::MemoryStore;

use super::{ALLOW, ApprovalPlugin, Approved, NeedsApproval};
use crate::test_support::need;
use rig_harness::ask::{
    Answer, Answerer, Ask, AskPlugin, MinProvenance, PHYSICAL_REQUIRED, PhysicalFront, Surface,
};

/// A Gate system of the plugin `by`, which wants every plugin effect
/// approved.
fn wants(by: &'static str) -> impl FnMut(Query<Entity, (ReadyToStart, PluginEffects)>, Commands) {
    move |effects, mut commands| {
        for effect in &effects {
            commands
                .entity(effect)
                .queue(NeedsApproval::add(by, format!("{by} wants it.")));
        }
    }
}

/// A kernel app with questions, approval and two plugins that want every
/// plugin effect approved, a front that answers when `answering`, and a
/// `deploy` effect of its first agent.
fn start(answering: bool) -> (App, Entity) {
    let mut app = App::new();
    app.add_plugins((
        TaskPoolPlugin::default(),
        rig_ecs::AgentPlugin,
        AskPlugin,
        ApprovalPlugin,
    ))
    .insert_resource(SessionStore::new(MemoryStore::default()))
    .add_systems(
        AgentPass,
        (wants("guard"), wants("audit")).in_set(Stage::Gate),
    );
    if answering {
        app.world_mut().spawn(Answerer::default());
    }
    app.update();
    let mut agents = app.world_mut().query_filtered::<Entity, With<Agent>>();
    let agent = agents
        .iter(app.world())
        .next()
        .unwrap_or(Entity::PLACEHOLDER);
    let request = EffectRequest {
        kind: EffectKind::Custom {
            kind: "deploy".into(),
            payload: serde_json::Value::Null,
        },
        handler: None,
    };
    let effect = app.world_mut().spawn((request, ForAgent(agent))).id();
    app.update();
    (app, effect)
}

/// The open questions.
fn asks(app: &mut App) -> Vec<(Entity, Ask)> {
    let mut asks = app
        .world_mut()
        .query_filtered::<(Entity, &Ask), Without<Outcome>>();
    asks.iter(app.world())
        .map(|(entity, ask)| (entity, ask.clone()))
        .collect()
}

/// The refusal an effect was answered with, if it was.
fn refusal(app: &App, effect: Entity) -> Option<String> {
    let outcome = app.world().get::<Outcome>(effect)?;
    outcome
        .0
        .as_ref()
        .err()
        .map(|report| report.message.clone())
}

#[test]
fn two_plugins_reasons_make_one_question_and_allowing_it_with_a_note_starts_the_effect() {
    let (mut app, effect) = start(true);
    let open = asks(&mut app);
    assert_eq!(open.len(), 1, "one question: {open:?}");
    let (question, ask) = need!(open.first());
    assert_eq!(ask.title, "Allow `deploy`?");
    assert!(
        ask.body.contains("guard wants it.\naudit wants it."),
        "{}",
        ask.body
    );
    assert!(!app.world().entity(effect).contains::<Started>(), "held");
    // A note on the choice still allows it.
    let allow = Answer::choice(ALLOW).with_text("just this once");
    let front = PhysicalFront::claim(&mut app, Surface::Terminal);
    front.answer(&mut app.world_mut().commands(), *question, allow);
    app.world_mut().flush();
    app.update();
    let world = app.world();
    let approved = world.get::<Approved>(effect);
    assert!(approved.is_some_and(Approved::is_physical));
    assert!(world.entity(effect).contains::<Started>());
    assert!(asks(&mut app).is_empty(), "not asked again");
}

#[test]
fn a_typed_line_denies_with_its_reason_and_with_nobody_to_ask_it_is_refused_at_once() {
    let (mut app, effect) = start(true);
    let open = asks(&mut app);
    let (question, _) = need!(open.first(), "a question");
    let typed = Answer::text("not on a Friday");
    let front = PhysicalFront::claim(&mut app, Surface::Terminal);
    front.answer(&mut app.world_mut().commands(), *question, typed);
    app.world_mut().flush();
    app.update();
    assert_eq!(
        refusal(&app, effect).as_deref(),
        Some("The user denied this: not on a Friday")
    );

    let (mut app, effect) = start(false);
    assert!(asks(&mut app).is_empty());
    assert_eq!(
        refusal(&app, effect).as_deref(),
        Some("Needs the user's approval, and nobody can answer: guard wants it. audit wants it.")
    );
}

/// M1 and M4 at the approval: an unattested Allow, or one attested for
/// another question, refuses the effect.
#[test]
fn allowing_without_the_persons_hands_refuses_the_effect() {
    for swapped in [false, true] {
        let (mut app, effect) = start(true);
        let open = asks(&mut app);
        let (question, _) = need!(open.first(), "a question");
        let world = app.world_mut();
        assert_eq!(
            world.get::<MinProvenance>(*question),
            Some(&MinProvenance::Physical)
        );
        if swapped {
            let other = world.spawn(Ask::yes_no("Another?")).id();
            let front = PhysicalFront::claim(&mut app, Surface::Terminal);
            let proof = front.attest(other);
            app.world_mut().entity_mut(*question).insert(proof);
        }
        let allow = Answer::choice(ALLOW).outcome();
        app.world_mut().entity_mut(*question).insert(allow);
        app.update();
        assert!(!app.world().entity(effect).contains::<Approved>());
        assert_eq!(refusal(&app, effect).as_deref(), Some(PHYSICAL_REQUIRED));
    }
}

/// A conversational reason takes any answer, until a physical one joins it.
#[test]
fn the_strictest_reason_says_who_may_approve() {
    let mut world = World::new();
    let effect = world.spawn_empty().id();
    let needs = |world: &World| {
        world
            .get::<NeedsApproval>(effect)
            .map(NeedsApproval::min_provenance)
    };
    let mut commands = world.commands();
    commands
        .entity(effect)
        .queue(NeedsApproval::add_conversational("chat", "It asks."));
    world.flush();
    assert_eq!(needs(&world), Some(MinProvenance::Any));
    let mut commands = world.commands();
    commands
        .entity(effect)
        .queue(NeedsApproval::add("guard", "It asks."))
        .queue(NeedsApproval::add_conversational("late", "It asks."));
    world.flush();
    assert_eq!(needs(&world), Some(MinProvenance::Physical));
}
