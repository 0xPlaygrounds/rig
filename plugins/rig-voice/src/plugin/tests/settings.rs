//! A setting that cannot be used is refused and named, never replaced by
//! another one.
use super::*;
use rig_tui::{CommandPrefix, KeyHint, KeyPress};

/// An app with the terminal view, `settings` as `[voice]` and `prefix` as
/// `multiplexer.prefix`, and every notice its start wrote.
fn started(settings: VoiceSettings, prefix: Option<&str>) -> (App, String) {
    let (mut app, _wakes) = app_on(&MemoryStore::default());
    let model = Model::from_stream_turns([reply("ok")]);
    app.insert_resource(scripted_models([("test/model", &model)]))
        .insert_resource(Invoked {
            terminal: true,
            ..Invoked::default()
        })
        .add_plugins((
            AgentPlugin,
            SessionLogPlugin,
            CurrentAgentPlugin,
            CommandPlugin,
            AskPlugin,
            rig_harness::pick::PickPlugin,
            rig_tui::TuiPlugin,
            rig_tui::status::StatusLinePlugin,
            VoicePlugin,
        ))
        .insert_resource(settings);
    let keys = json!({ "prefix": prefix });
    let keys: crate::multiplexer::Keys = serde_json::from_value(keys).expect("key settings");
    app.insert_resource(keys);
    app.finish();
    let said = notices(&mut app);
    (app, said)
}

fn notices(app: &mut App) -> String {
    let mut notices = app.world_mut().resource_mut::<Messages<Notice>>();
    let said: Vec<_> = notices
        .drain()
        .map(|notice| format!("{notice:?}"))
        .collect();
    said.join("\n")
}

fn hints(app: &mut App) -> Vec<&'static str> {
    let world = app.world_mut();
    let mut hints = world.query::<&KeyHint>();
    hints.iter(world).map(|hint| hint.text).collect()
}

#[test]
fn an_unknown_provider_opens_nothing_and_is_named() {
    // A script, so an opened session dials nobody.
    let script = |provider: Option<&str>| VoiceSettings {
        provider: provider.map(str::to_owned),
        script: Some("missing.jsonl".into()),
        ..VoiceSettings::default()
    };
    let (mut app, _) = started(script(Some("gemni")), None);
    app.world_mut().resource_mut::<VoiceWanted>().open = true;
    reconcile(app.world_mut());
    assert!(app.world().resource::<Live>().session.is_none());
    assert!(!app.world().resource::<VoiceWanted>().open);
    let said = notices(&mut app);
    assert!(said.contains("`gemni`"), "{said}");

    for (named, provider) in [(None, Provider::OpenAi), (Some("google"), Provider::Gemini)] {
        let (mut app, _) = started(script(named), None);
        app.world_mut().resource_mut::<VoiceWanted>().open = true;
        reconcile(app.world_mut());
        let live = app.world().resource::<Live>();
        let opened = live.session.as_ref().map(|(provider, _)| *provider);
        assert!(opened == Some(provider), "{named:?}");
    }
}

#[test]
fn the_hint_names_the_key_that_is_bound_and_a_wrong_key_is_refused() {
    let key = |key: Option<&str>| VoiceSettings {
        key: key.map(str::to_owned),
        ..VoiceSettings::default()
    };
    let (mut app, said) = started(key(None), None);
    assert!(hints(&mut app).contains(&"Ctrl+T voice"));
    assert!(!said.contains("voice.key"), "{said}");

    let (mut app, _) = started(key(Some("f5")), None);
    let shown = hints(&mut app);
    assert!(shown.contains(&"f5 voice"), "{shown:?}");
    assert!(!shown.contains(&"Ctrl+T voice"), "{shown:?}");

    let (mut app, said) = started(key(Some("bogus")), None);
    assert!(
        said.contains("voice.key") && said.contains("bogus"),
        "{said}"
    );
    assert!(!hints(&mut app).iter().any(|hint| hint.ends_with(" voice")));
}

#[test]
fn the_command_prefix_is_one_key_and_a_sequence_is_refused() {
    let prefix = |app: &App| app.world().resource::<CommandPrefix>().0;
    let (app, _) = started(VoiceSettings::default(), Some("shift+tab"));
    assert_eq!(prefix(&app), "shift+tab".parse::<KeyPress>().ok());

    let (app, said) = started(VoiceSettings::default(), Some("ctrl+x ctrl+e"));
    assert_eq!(prefix(&app), None);
    assert!(said.contains("multiplexer.prefix"), "{said}");
}

/// The microphone is open while it was opened or the key is held, and a key
/// never opens it for good.
#[test]
fn a_held_key_opens_the_microphone_only_while_it_is_held() {
    let settings = VoiceSettings {
        script: Some("missing.jsonl".into()),
        ..VoiceSettings::default()
    };
    let (mut app, _) = started(settings, None);
    let world = app.world_mut();
    let hold = |world: &mut World, held: bool| {
        let until = held.then(|| Instant::now() + Duration::from_secs(60));
        world.resource_mut::<PushToTalk>().until = until;
        let mut live = world.resource_mut::<Live>();
        if live.session.is_some() {
            live.phase = Phase::Listening;
        }
        reconcile(world);
        world.run_system_cached(hold_mic).expect("hold_mic runs");
    };
    let state = |world: &World| {
        let live = world.resource::<Live>();
        let open = world.resource::<VoiceWanted>().open;
        (live.session.is_some(), live.hears(), open)
    };
    hold(world, true);
    hold(world, true);
    assert_eq!(state(world), (true, true, false));
    hold(world, false);
    assert_eq!(state(world), (true, false, false), "it may still answer, deaf");
    // Opened for good meanwhile, then closed.
    world.resource_mut::<VoiceWanted>().open = true;
    reconcile(world);
    assert_eq!(state(world), (true, true, true));
    world.resource_mut::<VoiceWanted>().open = false;
    reconcile(world);
    assert!(world.resource::<Live>().session.is_none());
    // A key whose time passed holds nothing.
    world.resource_mut::<PushToTalk>().until = Some(Instant::now());
    reconcile(world);
    assert!(world.resource::<Live>().session.is_none());
}
