//! The desktop operator by voice, and what only the person's own hands may do.

use super::*;
use rig_harness::desktop::DesktopOperator;
use rig_harness::rig_ecs::spawn::{AgentSpec, Origin};

#[derive(Resource, Default)]
struct Tasks(Vec<String>);

/// The microphone may have heard the room, so a yes by voice, by a typed key or by a command that
/// gives leave never lets a guarded call go. A no does.
#[test]
fn a_guarded_question_takes_no_yes_by_voice() {
    let (mut app, _wakes) = session(&MemoryStore::default(), true);
    let world = app.world_mut();
    let call = world.spawn_empty().id();
    let ask = Ask::new("Allow `shell`?")
        .choice("deny", "Deny")
        .choice("allow", "Allow");
    let ask = world.spawn((ask.free_text(), HoldOf(call))).id();
    app.update();
    let world = app.world_mut();
    let open = |world: &World| !world.get::<Decision>(ask).is_some_and(Decision::is_decided);

    for (tool, arguments) in [
        ("answer_question", json!({"choice": "Allow"})),
        (
            "answer_question",
            json!({"choice": "allow", "text": "they said yes"}),
        ),
        ("type_text", json!({"text": "allow", "submit": true})),
        ("press_keys", json!({"keys": ["down", "enter"]})),
        ("run_command", json!({"line": "companion drive"})),
        ("run_command", json!({"line": "/companion mode background"})),
        ("run_command", json!({"line": "grant shell for 10m"})),
        ("run_command", json!({"line": "mcp approve files"})),
    ] {
        let told = tools::call(world, tool, &arguments);
        assert!(told.contains("own hands"), "{tool} {arguments}: {told}");
        assert!(open(world), "{tool} {arguments}");
    }
    let told = tools::call(world, "answer_question", &json!({"choice": "Deny"}));
    assert!(told.contains("Answered."), "{told}");
    assert!(!open(world));
}

/// The tool is there only beside a plugin that has a desktop, passes the task on as it was said,
/// and the person hears how it went though the operator has no number.
#[test]
fn a_desktop_task_goes_to_the_operator_and_its_end_is_told() -> Result<(), String> {
    let (mut app, wakes) = session(&MemoryStore::default(), true);
    let offered = |app: &mut App| {
        let tools = tools::offered(app.world_mut());
        tools.iter().any(|tool| tool.name.as_str() == "desktop")
    };
    assert!(!offered(&mut app));
    app.init_resource::<Tasks>().add_command(
        rig_harness::desktop::OPERATE,
        "for the test",
        |In(args): In<CommandArgs>, mut tasks: ResMut<Tasks>| tasks.0.push(args.args),
    );
    app.update();
    assert!(offered(&mut app));
    let world = app.world_mut();
    tools::call(world, "desktop", &json!({"task": "click merge"}));
    assert_eq!(world.resource::<Tasks>().0, ["click merge"]);

    let main = roster::resolve(world, None)?;
    let spec = AgentSpec {
        name: "desktop".into(),
        ..AgentSpec::default()
    };
    let operator = spawn(world, Origin::ChildOf(main), spec).map_err(|why| why.to_string())?;
    world.entity_mut(operator).insert(DesktopOperator);
    world.trigger(Deliver::new(operator, "click merge", DeliveryMode::Steer));
    let told = |world: &World| {
        let log = world.resource::<VoiceLog>();
        log.entries().iter().any(|entry| {
            entry
                .text
                .contains("The desktop operator finished its turn")
        })
    };
    run_until(&mut app, &wakes, told);
    Ok(())
}

/// The shortcut outside the terminal opens and closes the microphone, and others are told whether
/// it is open and how loud the person is.
#[test]
fn the_microphone_is_opened_from_outside_and_its_state_is_told() {
    let (mut app, _wakes) = session(&MemoryStore::default(), true);
    app.init_resource::<VoiceWanted>()
        .init_resource::<Voice>()
        .add_message::<VoiceAsk>()
        .add_systems(Update, (asked, state).chain());
    for open in [true, false] {
        app.world_mut().write_message(VoiceAsk::Toggle);
        app.update();
        assert_eq!(app.world().resource::<VoiceWanted>().open, open);
    }
    app.world_mut().resource_mut::<Voice>().level = 3;
    app.update();
    let heard = Voice {
        open: true,
        level: 3,
    };
    assert_eq!(*app.world().resource::<Voice>(), heard);
    app.world_mut().resource_mut::<Live>().phase = Phase::Off;
    app.update();
    assert_eq!(*app.world().resource::<Voice>(), Voice::default());
}
