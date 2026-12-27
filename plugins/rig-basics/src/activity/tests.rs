use super::*;

#[cfg(feature = "tui")]
fn partial(text: &str) -> Partial {
    Partial {
        text: text.to_owned(),
        ..Partial::default()
    }
}

#[cfg(feature = "tui")]
#[test]
fn the_status_line_shows_how_long_a_step_has_lasted() {
    let mut app = App::new();
    // Bevy's real clock, stepped by hand.
    app.add_plugins(ActivityPlugin)
        .init_resource::<Time<Real>>()
        .register_required_components::<Agent, rig_tui::StatusItems>();
    let world = app.world_mut();
    let agent = spawn_root(world, ()).id();
    let turn = world.spawn(TurnOf(agent)).id();
    let call = world.spawn((Partial::default(), CallOf(turn))).id();
    let shown = |app: &mut App, after: u64| {
        let world = app.world_mut();
        let mut time = world.resource_mut::<Time<Real>>();
        time.update_with_duration(Duration::from_secs(after));
        app.update();
        let items = app.world().get::<rig_tui::StatusItems>(agent);
        let item = items.and_then(|items| items.iter().find(|item| item.name == "status"));
        // Without the working animation, no bars before it.
        item.map(|item| item.text.clone())
    };
    // A short step shows no clock, so it does not flicker.
    assert_eq!(shown(&mut app, 0).as_deref(), Some("thinking…"));
    assert_eq!(shown(&mut app, 4).as_deref(), Some("thinking…"));
    assert_eq!(shown(&mut app, 1).as_deref(), Some("thinking… 5s"));
    assert_eq!(shown(&mut app, 7).as_deref(), Some("thinking… 12s"));
    assert_eq!(shown(&mut app, 65).as_deref(), Some("thinking… 1m17s"));

    // The clock counts from when the status changed.
    app.world_mut().entity_mut(call).insert(partial("Hello"));
    assert_eq!(shown(&mut app, 0).as_deref(), Some("writing…"));
    assert_eq!(shown(&mut app, 8).as_deref(), Some("writing… 8s"));
    assert_eq!(shown(&mut app, 235).as_deref(), Some("writing… 4m03s"));
    assert_eq!(shown(&mut app, 3357).as_deref(), Some("writing… 1h00m"));

    app.world_mut().entity_mut(turn).despawn();
    assert_eq!(shown(&mut app, 60).as_deref(), Some("idle"));
}

/// Without the working animation the activity keeps nothing awake, even
/// when the terminal view is the run's front.
#[cfg(feature = "tui")]
#[test]
fn the_activity_alone_animates_nothing() {
    let mut app = App::new();
    let invoked = Invoked {
        terminal: true,
        ..Invoked::default()
    };
    app.insert_resource(rig_harness::settings::Settings::default())
        .insert_resource(invoked)
        .add_front(Front::new(rig_tui::FRONT).on_terminal())
        .add_plugins(ActivityPlugin)
        .init_resource::<rig_harness::main_agent::ShownAgent>();
    app.finish();
    let world = app.world_mut();
    let agent = spawn_root(world, ()).id();
    world
        .resource_mut::<rig_harness::main_agent::ShownAgent>()
        .0 = Some(agent);
    world.spawn(TurnOf(agent));
    app.update();
    let world = app.world_mut();
    assert_eq!(world.query::<&KeepAwake>().iter(world).count(), 0);
}

/// `[activity]` is the working animation's: without it, no plugin reads
/// the table, which the user is told.
#[test]
fn without_the_animation_no_plugin_reads_its_table() {
    let mut app = App::new();
    let settings = rig_harness::settings::Settings::from_toml("[activity]\nanimate = false\n");
    app.insert_resource(settings).add_plugins(ActivityPlugin);
    let settings = app.world().resource::<rig_harness::settings::Settings>();
    let unread: Vec<String> = settings
        .unread()
        .into_iter()
        .map(|notice| notice.text)
        .collect();
    assert!(
        unread.len() == 1 && unread.iter().all(|notice| notice.contains("[activity]")),
        "{unread:?}"
    );
}
