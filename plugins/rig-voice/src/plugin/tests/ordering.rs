//! Provider calls may arrive together. The second must see the effect of
//! the first, not just a claim that the first was queued.
use super::*;
use rig_tui::{Editor, MainEditor};

#[test]
fn a_voice_burst_targets_the_screen_at_each_call() -> Result<(), String> {
    let (mut app, wakes) = app_on(&MemoryStore::default());
    let model = Model::from_stream_turns([reply("received")]);
    let (handle, events, answers) = Handle::channels();
    app.insert_resource(scripted_models([("test/model", &model)]))
        .insert_resource(Invoked::default())
        .add_plugins((
            AgentPlugin,
            SessionLogPlugin,
            CurrentAgentPlugin,
            CommandPlugin,
            AskPlugin,
            rig_harness::pick::PickPlugin,
            rig_tui::TuiPlugin,
            rig_tui::status::StatusLinePlugin,
        ))
        .init_resource::<rig_tui::AgentPositions>()
        .init_resource::<Guard>()
        .init_resource::<VoiceLog>()
        .insert_resource(Live {
            session: Some((Provider::OpenAi, Mutex::new(handle))),
            phase: Phase::Listening,
            ..Default::default()
        })
        .add_systems(
            Update,
            pump.after(CurrentAgentSystems)
                .before(rig_tui::ChoiceSystems),
        );
    #[derive(Resource, Default)]
    struct Quits(usize);
    app.add_plugins(VoicePlugin)
        .init_resource::<Quits>()
        .add_command("quit", "test", |_: In<NoArgs>, mut quits: ResMut<Quits>| {
            quits.0 += 1
        });
    let first = spawn_root(app.world_mut(), ModelChoice("test/model".into())).id();
    app.finish();
    rig_tui::add_view(&mut app);
    app.update();
    let second = create(app.world_mut(), "other", 2)?;
    for (id, name, args) in [
        (7, "type_text", json!({"text":"one", "submit":true})),
        (8, "switch_agent", json!({"agent":2})),
        (9, "press_keys", json!({"keys":["b"]})),
        (10, "look", json!({})),
        (11, "switch_agent", json!({"agent":99})),
    ] {
        events
            .send(Up::Call {
                id,
                name: name.into(),
                arguments: args.to_string(),
            })
            .map_err(|error| error.to_string())?;
    }
    app.update();
    let results: Vec<_> = answers
        .try_iter()
        .filter_map(|event| match event {
            Down::Result { id, output } => Some((id, output)),
            _ => None,
        })
        .collect();
    assert_eq!(
        results.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
        [7, 8, 9, 10, 11]
    );
    assert!(results[3].1.contains("input holds: b"), "{results:?}");
    assert!(results[4].1.contains("Unknown or closed"));
    run_until(&mut app, &wakes, |w| {
        tools::conversation(w, first).len() >= 2 || !tools::conversation(w, second).is_empty()
    });
    let world = app.world_mut();
    assert_eq!(roster::selected(world), Some(second));
    assert_eq!(tools::conversation(world, first)[0].1, "one");
    assert!(tools::conversation(world, second).is_empty());
    let mut editors = world.query_filtered::<&Editor, With<MainEditor>>();
    assert_eq!(editors.single(world).map(Editor::text).ok(), Some("b"));
    crate::multiplexer::select(world, 1);
    let reply = tools::call(world, "type_text", &json!({"text":"/quit", "submit":true}));
    assert!(reply.contains("spoken yes"), "{reply}");
    app.update();
    assert_eq!(app.world().resource::<Quits>().0, 0);
    // The same check applies when the command spans calls, including a key
    // sequence. The actual keyboard should not acquire the voice guard.
    let w = app.world_mut();
    tools::call(w, "type_text", &json!({"text":"/qui"}));
    let refused = tools::call(w, "press_keys", &json!({"keys":["t", "enter"]}));
    assert!(refused.contains("spoken yes"), "{refused}");
    app.update();
    assert_eq!(app.world().resource::<Quits>().0, 0);
    app.world_mut()
        .trigger(Deliver::new(first, "/quit", DeliveryMode::Steer));
    app.update();
    assert_eq!(app.world().resource::<Quits>().0, 1);
    Ok(())
}
