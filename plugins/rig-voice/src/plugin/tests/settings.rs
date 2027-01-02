//! A setting that cannot be used is refused and named, never replaced by
//! another one.
use super::*;
use rig_harness_test_support::scratch_home;

/// An app with the terminal view and `settings` as `[voice]`, and every
/// notice its start wrote.
fn started(settings: VoiceSettings) -> (App, String) {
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

#[test]
fn an_unknown_provider_opens_nothing_and_is_named() {
    // A clip that is not there, so an opened session ends before it dials.
    let clip = |provider: Option<&str>| VoiceSettings {
        provider: provider.map(str::to_owned),
        clip: Some("missing.wav".into()),
        ..VoiceSettings::default()
    };
    let home = scratch_home("voice-providers");
    let keys = home.root().join("auth/keys");
    std::fs::create_dir_all(&keys).expect("a home");
    for provider in ["openai", "gemini"] {
        let file = keys.join(format!("{provider}.json"));
        std::fs::write(file, r#"{"key":"none"}"#).expect("a key");
    }
    let boss = |app: &mut App| {
        let world = app.world_mut();
        spawn_root(world, AgentId("orchestrator".into()));
        // As the next frame does, which here would take the terminal.
        world.run_schedule(First);
        let picked = world.resource::<Companion>().clone();
        world.resource_mut::<Pipeline>().picked = picked;
    };
    let (mut app, _) = started(clip(Some("gemni")));
    boss(&mut app);
    app.world_mut().resource_mut::<VoiceWanted>().open = true;
    reconcile(app.world_mut());
    assert!(app.world().resource::<Live>().session.is_none());
    assert!(!app.world().resource::<VoiceWanted>().open);
    let said = notices(&mut app);
    assert!(said.contains("`gemni`"), "{said}");

    for (named, provider) in [(None, Provider::OpenAi), (Some("google"), Provider::Gemini)] {
        let (mut app, _) = started(clip(named));
        app.insert_resource(RigHome(home.clone()));
        app.world_mut().resource_mut::<VoiceWanted>().open = true;
        reconcile(app.world_mut());
        // There is nobody to call without an agent.
        assert!(app.world().resource::<Live>().session.is_none());
        let said = notices(&mut app);
        assert!(said.contains("no agent to talk to"), "{said}");

        boss(&mut app);
        app.world_mut().resource_mut::<VoiceWanted>().open = true;
        reconcile(app.world_mut());
        let live = app.world().resource::<Live>();
        let opened = live.session.as_ref().map(|(provider, _)| *provider);
        assert!(opened == Some(provider), "{named:?}");
    }
}

#[test]
fn voice_settings_reach_the_call_without_changing_the_defaults() {
    let settings = Settings::from_toml(
        r#"[voice]
provider = "gemini"
openai_model = "one"
gemini_model = "two"
xai_model = "three"
turn_detection = { type = "server_vad", threshold = 0.75 }
voice = "Kore"
barge_in = true
echo_cancel = true
gate = 215
instructions = "Speak slowly."
mute = true
clip = "test.wav"
wire = "private"
debug = false
record = true
talk = "toggle"
"#,
    );
    let result = settings.get::<VoiceSettings>("voice");
    let Ok(voice) = result else {
        panic!("{result:?}");
    };
    let voice = VoiceTuning::default().over(voice);
    assert_eq!(voice.provider.as_deref(), Some("gemini"));
    assert_eq!(voice.openai_model.as_deref(), Some("one"));
    assert_eq!(voice.gemini_model.as_deref(), Some("two"));
    assert_eq!(voice.xai_model.as_deref(), Some("three"));
    assert_eq!(
        json!(voice.turn_detection),
        json!({ "type": "server_vad", "threshold": 0.75 })
    );
    assert_eq!(voice.voice.as_deref(), Some("Kore"));
    assert!(voice.barge_in && voice.echo_cancel && voice.mute && voice.record);
    assert_eq!(voice.gate, Some(215));
    assert_eq!(voice.instructions.as_deref(), Some("Speak slowly."));
    assert_eq!(voice.clip, Some("test.wav".into()));
    assert_eq!(voice.wire, Some("private".into()));
    assert_eq!(voice.debug, Some(false));
    assert_eq!(voice.talk, Talk::Toggle);
    let defaults = VoiceSettings::default();
    assert_eq!(defaults.talk, Talk::Hold);
    assert!(!defaults.record && !defaults.barge_in && !defaults.echo_cancel);
}

#[test]
fn voice_commands_choose_the_provider_and_override_the_gate_for_this_session() {
    use rig_harness::rig_ecs::commands::run_chosen;

    let (mut app, _) = started(VoiceSettings {
        gate: Some(200),
        ..VoiceSettings::default()
    });
    let world = app.world_mut();
    let agent = spawn_root(world, AgentId("main".into())).id();
    // Dispatch directly, without a frame that would open a device or dial a provider.
    run_chosen(agent, "voice pipeline").apply(world);
    let wanted = world.resource::<VoiceWanted>();
    assert_eq!(wanted.provider.as_deref(), Some("pipeline"));
    assert!(world.resource::<Pipeline>().is_wanted(wanted));
    run_chosen(agent, "voice off").apply(world);
    let wanted = world.resource::<VoiceWanted>();
    assert!(!world.resource::<Pipeline>().is_wanted(wanted));
    run_chosen(agent, "voice-config gate 100").apply(world);
    assert_eq!(world.resource::<VoiceTuning>().gate, Some(100));
    run_chosen(agent, "voice-config gate default").apply(world);
    assert_eq!(world.resource::<VoiceTuning>().gate, None);
    assert_eq!(world.resource::<VoiceSettings>().gate, Some(200));
}
