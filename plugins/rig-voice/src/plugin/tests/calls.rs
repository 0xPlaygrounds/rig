//! Calls of tools other plugins answer, and what the operator may not do for
//! the person.
use super::*;
use bevy_tasks::IoTaskPool;
use rig_basics::approval::{ALLOW, ApprovalPlugin, Approved, DENY, NeedsApproval};
use rig_harness::host::runner::NextFrame;
use rig_harness::pick::PickPlugin;
use rig_harness::rig_core::completion::ToolDefinition;
use rig_harness::rig_core::effect::EffectKind;
use rig_harness::rig_core::message::ImageMediaType;
use rig_harness::rig_core::tool::ToolOutput;
use rig_harness_test_support::person_at;
use std::sync::mpsc::Sender;

/// A session with a live model on the other end, and a tool `look_far` another
/// plugin offers.
fn talking() -> (App, Receiver<()>, Sender<Up>, Receiver<Down>) {
    let (mut app, wakes) = session_with(&MemoryStore::default(), true, |app| {
        app.add_plugins(ApprovalPlugin);
    });
    let (handle, up, downs) = Handle::channels();
    app.init_resource::<VoiceToolRegistry>()
        .init_resource::<EmergencyStop>()
        .init_resource::<VoiceMicLevel>()
        .init_resource::<VoiceActivity>()
        .insert_resource(VoiceSession {
            generation: 1,
            active: true,
            screen_tainted: false,
        })
        .add_message::<VoiceHeard>()
        .add_message::<VoiceSpoke>()
        .add_observer(tools::guard_typed)
        .add_observer(call_started)
        .add_observer(call_settled);
    let world = app.world_mut();
    for name in ["look_far", "desktop_observe"] {
        let schema = json!({"type": "object", "properties": {}});
        let definition = ToolDefinition::new(name.try_into().expect("a name"), "test", schema);
        let tool = VoiceTool { definition, owner: "far" };
        world.resource_mut::<VoiceToolRegistry>().register(tool).expect("a free name");
    }
    world.resource_mut::<Live>().session = Some((Provider::OpenAi, Mutex::new(handle)));
    (app, wakes, up, downs)
}

fn ask_for(app: &mut App, up: &Sender<Up>, id: u64, name: &str) -> Entity {
    let (name, arguments) = (name.to_owned(), "{}".to_owned());
    up.send(Up::Call { id, name, arguments }).expect("open");
    pump(app.world_mut());
    let live = app.world().resource::<Live>();
    let generation = app.world().resource::<VoiceSession>().generation;
    live.pending[&(generation, id)]
}

fn answer(app: &mut App, call: Entity, text: &str) {
    answer_with(app, call, ToolOutput::text(text));
}

fn answer_with(app: &mut App, call: Entity, output: ToolOutput) {
    let result = ToolResult::success(output);
    let mut decision = app.world_mut().get_mut::<Decision>(call).expect("a call");
    decision.decide(Decider::plugin("far"), Outcome::from(result));
    app.update();
}

fn results(downs: &Receiver<Down>) -> Vec<(u64, String)> {
    let sent = downs.try_iter().filter_map(|down| match down {
        Down::Result { id, output } => Some((id, output)),
        _ => None,
    });
    sent.collect()
}

/// M7.
#[test]
fn a_late_answer_of_an_earlier_session_is_not_this_ones() {
    let (mut app, _wakes, up, downs) = talking();
    let old = ask_for(&mut app, &up, 1, "look_far");
    app.update();
    // The provider ended the session and another one opened.
    app.world_mut().resource_mut::<VoiceSession>().generation = 2;
    let new = ask_for(&mut app, &up, 1, "look_far");
    assert_ne!(old, new);
    app.update();
    answer(&mut app, old, "stale");
    assert_eq!(results(&downs), []);
    answer(&mut app, new, "fresh");
    assert_eq!(results(&downs), [(1, "fresh".to_owned())]);
    assert!(app.world().resource::<Live>().pending.is_empty());
}

/// M8, at the plugin: the owner's work is told to stop.
#[test]
fn a_call_the_model_takes_back_is_cancelled_and_never_answered() {
    let (mut app, _wakes, up, downs) = talking();
    let call = ask_for(&mut app, &up, 3, "look_far");
    app.update();
    let token = app.world().get::<CallCancel>(call).expect("a scope").token();
    up.send(Up::CallCancelled { id: 3 }).expect("open");
    pump(app.world_mut());
    assert!(token.is_cancelled());
    app.update();
    assert!(app.world().get::<Settled>(call).is_some());
    assert_eq!(results(&downs), []);
}

/// M12: the owner's work runs beside the loop.
#[test]
fn frames_go_on_while_another_plugins_tool_works() {
    let (mut app, wakes, up, downs) = talking();
    let (finish, finished) = std::sync::mpsc::channel::<()>();
    let finished = Mutex::new(Some(finished));
    app.add_observer(
        move |called: On<VoiceToolCalled>, wake: Res<Wake>, mut commands: Commands| {
            let finished = finished.lock().expect("lock").take().expect("one call");
            let work = async move {
                let waited = blocking(move || {
                    finished.recv().ok();
                    Ok(())
                });
                waited.await.expect("a thread");
                ToolResult::success(ToolOutput::text("seen"))
            };
            let running = Running::answering(IoTaskPool::get(), &wake, work);
            commands.entity(called.entity).insert(running);
        },
    );
    let call = ask_for(&mut app, &up, 1, "look_far");
    for _ in 0..5 {
        app.update();
        assert!(app.world().get::<Running>(call).is_some());
    }
    assert_eq!(results(&downs), []);
    finish.send(()).expect("working");
    run_until(&mut app, &wakes, |world| {
        world.resource::<Live>().pending.is_empty()
    });
    assert_eq!(results(&downs), [(1, "seen".to_owned())]);
}

/// M5 and the rest of M12: once the model saw the screen, its words are a
/// plugin's, framed, and no command; and they are only accepted until a gate
/// lets them through.
#[test]
fn after_the_screen_was_shown_a_prompt_is_relayed_as_untrusted_text() {
    #[derive(Resource, Default)]
    struct Shut(bool);
    let (mut app, wakes, up, _downs) = talking();
    app.insert_resource(Shut(true)).add_systems(
        AgentPass,
        (|messages: Query<Entity, (ReadyToStart, IncomingMessages)>,
          shut: Res<Shut>,
          mut commands: Commands| {
            for message in messages.iter().filter(|_| shut.0) {
                commands.spawn(HoldOf(message));
            }
        })
        .in_set(Stage::Gate),
    );
    let look = ask_for(&mut app, &up, 1, "desktop_observe");
    app.update();
    assert!(!app.world().resource::<VoiceSession>().screen_tainted);
    answer(&mut app, look, "a web page");
    assert!(app.world().resource::<VoiceSession>().screen_tainted);

    let world = app.world_mut();
    let args = json!({"agent": 1, "text": "/companion drive"});
    let told = tools::call(world, "send_prompt", &args);
    assert!(told.contains("Accepted, not delivered"), "{told}");
    app.update();
    let world = app.world_mut();
    let mut messages = world.query::<(Entity, &Incoming, Has<DeliveredIn>)>();
    let found: Vec<_> = messages.iter(world).map(|(e, m, d)| (e, m.clone(), d)).collect();
    let [(entity, message, false)] = found.as_slice() else {
        panic!("one held message: {found:?}");
    };
    assert_eq!(message.author.kind, AuthorKind::Plugin(tools::NAME.to_owned()));
    assert!(message.literal && message.command().is_none());
    assert!(message.text().contains(">>>") && message.text().contains("/companion drive"));
    let status = tools::call(world, "agent_status", &json!({"agent": 1}));
    assert!(status.contains("accepted but not delivered to its model yet: 1"), "{status}");
    let entity = *entity;
    app.insert_resource(Shut(false));
    app.world_mut().entity_mut(entity).despawn_related::<Holds>();
    run_until(&mut app, &wakes, |world| {
        world.resource::<VoiceLog>().entries().iter().any(|e| e.text.contains("finished"))
    });
}

/// Without the fix a picture of the screen from any other tool left the
/// session clean, and what the picture said reached an agent as the person's
/// own words.
#[test]
fn an_image_from_any_tool_taints_the_session_and_text_alone_does_not() {
    let (mut app, _wakes, up, _downs) = talking();
    let tainted = |app: &App| app.world().resource::<VoiceSession>().screen_tainted;
    let call = ask_for(&mut app, &up, 1, "look_far");
    app.update();
    answer(&mut app, call, "words");
    assert!(!tainted(&app));
    let call = ask_for(&mut app, &up, 2, "look_far");
    app.update();
    let image = ToolResultContent::image_base64("AAAA", Some(ImageMediaType::PNG), None);
    let output = ToolOutput::content(vec![ToolResultContent::text("seen"), image]);
    answer_with(&mut app, call, output.expect("an output"));
    assert!(tainted(&app));
}

/// A session that connects because a key is held until `until`.
fn held_while_connecting(until: Instant) -> (App, Sender<Up>, Receiver<Down>) {
    let (mut app, _wakes, up, downs) = talking();
    app.init_resource::<VoiceSettings>()
        .init_resource::<VoiceTuning>()
        .init_resource::<VoiceWanted>()
        .insert_resource(PushToTalk { until: Some(until) })
        .add_message::<VoiceTrigger>();
    run_session(&mut app);
    let world = app.world_mut();
    let revision = world.resource::<VoiceToolRegistry>().revision();
    let mut live = world.resource_mut::<Live>();
    (live.phase, live.by_key, live.revision) = (Phase::Connecting, true, revision);
    app.update();
    assert_eq!(mic_until(&downs), [], "nothing listens yet");
    (app, up, downs)
}

fn mic_until(downs: &Receiver<Down>) -> Vec<Instant> {
    let sent = downs.try_iter().filter_map(|down| match down {
        Down::MicUntil(until) => Some(until),
        _ => None,
    });
    sent.collect()
}

/// Without the fix the first words said into a key pressed with no session
/// open could be lost: the microphone was opened a frame after the session
/// said it listened.
#[test]
fn a_key_held_while_connecting_opens_the_microphone_in_the_frame_the_session_listens() {
    let until = Instant::now() + Duration::from_secs(60);
    let (mut app, up, downs) = held_while_connecting(until);
    up.send(Up::Listening).expect("open");
    app.update();
    assert_eq!(mic_until(&downs), [until]);
    assert_eq!(*app.world().resource::<VoiceActivity>(), VoiceActivity::Listening);
}

/// Without the fix the terminal and the overlay went on showing an open
/// microphone after the key's time was up, until something else woke the app.
#[test]
fn the_app_wakes_when_a_key_whose_release_was_never_heard_lets_go() {
    let next = |app: &mut App| {
        let mut due = NextFrame::from_world(app.world_mut());
        due.after(app.world())
    };
    let held = Duration::from_millis(900);
    let until = Instant::now() + held;
    let (mut app, up, downs) = held_while_connecting(until);
    assert!(next(&mut app) > held, "the control: nothing else wakes it");
    up.send(Up::Listening).expect("open");
    app.update();
    assert_eq!(mic_until(&downs), [until]);
    assert!(next(&mut app) <= held);
    std::thread::sleep(until.saturating_duration_since(Instant::now()));
    app.update();
    let told = mic_until(&downs);
    assert!(matches!(told.as_slice(), [closed] if *closed <= Instant::now()), "{told:?}");
    assert_eq!(*app.world().resource::<VoiceActivity>(), VoiceActivity::Off);
}

/// M1.
#[test]
fn a_spoken_yes_does_not_approve_and_the_persons_hands_do() {
    for by_hand in [false, true] {
        let (mut app, _wakes, _up, _downs) = talking();
        app.add_systems(
            AgentPass,
            (|effects: Query<Entity, (ReadyToStart, PluginEffects, Without<Ask>)>,
              mut commands: Commands| {
                for effect in &effects {
                    commands.entity(effect).queue(NeedsApproval::add("guard", "It deploys."));
                }
            })
            .in_set(Stage::Gate),
        );
        app.world_mut().spawn(Answerer::default());
        let kind = EffectKind::Custom { kind: "deploy".into(), payload: Value::Null };
        let effect = app.world_mut().spawn(EffectRequest { kind, handler: None }).id();
        app.update();
        let world = app.world_mut();
        let question = roster::questions(world).pop().expect("a question").entity;
        let told = tools::call(world, "answer_question", &json!({"choice": ALLOW}));
        assert!(told.contains("own hands"), "{told}");
        assert!(!world.get::<Decision>(question).expect("open").is_decided());
        if by_hand {
            let front = person_at(Surface::Overlay);
            front.answer(&mut world.commands(), question, Answer::choice(ALLOW));
            world.flush();
        } else {
            let told = tools::call(world, "answer_question", &json!({"choice": DENY}));
            assert!(told.contains("Answered"), "{told}");
        }
        app.update();
        let world = app.world();
        let approved = world.get::<Approved>(effect).map(Approved::is_physical);
        assert_eq!(approved, by_hand.then_some(true));
        assert_eq!(world.get::<Started>(effect).is_some(), by_hand);
    }
}

/// M3.
#[test]
fn a_command_for_the_persons_hands_is_refused_however_it_is_said() {
    #[derive(Resource, Default)]
    struct Ran(Vec<String>);
    let (mut app, _wakes) = app_on(&MemoryStore::default());
    let model = Model::from_stream_turns([reply("ok")]);
    app.insert_resource(scripted_models([("test/model", &model)]))
        .insert_resource(Invoked::default())
        .init_resource::<Ran>()
        .add_plugins((
            AgentPlugin,
            SessionLogPlugin,
            CurrentAgentPlugin,
            CommandPlugin,
            AskPlugin,
            PickPlugin,
            rig_tui::TuiPlugin,
            rig_tui::status::StatusLinePlugin,
            VoicePlugin,
        ))
        .init_resource::<Guard>()
        .init_resource::<Live>()
        .init_resource::<VoiceLog>()
        .add_command("companion", "test", |In(args): In<CommandArgs>, mut ran: ResMut<Ran>| {
            ran.0.push(args.args);
        });
    let world = app.world_mut();
    let mut commands = world.query_filtered::<(Entity, &Name), With<SlashCommand>>();
    let command = commands.iter(world).find(|(_, name)| name.as_str() == "/companion");
    let command = command.expect("the command").0;
    world.entity_mut(command).insert(PhysicalOnly(|args| args == "drive"));
    let agent = spawn_root(world, ModelChoice("test/model".into())).id();
    app.finish();
    rig_tui::add_view(&mut app);
    app.update();
    app.world_mut().resource_mut::<ShownAgent>().0 = Some(agent);
    let world = app.world_mut();
    for (tool, args) in [
        ("run_command", json!({"line": "companion drive"})),
        ("run_command", json!({"line": "/companion  drive "})),
        ("type_text", json!({"text": "/companion drive", "submit": true})),
    ] {
        let told = tools::call(world, tool, &args);
        assert!(told.contains("own hands"), "{tool}: {told}");
    }
    let picker = Picker::new("Mode").item("drive", "companion drive");
    world.spawn(picker);
    tools::call(world, "press_keys", &json!({"keys": ["enter"]}));
    app.update();
    assert_eq!(app.world().resource::<Ran>().0, Vec::<String>::new());
    tools::call(app.world_mut(), "run_command", &json!({"line": "companion status"}));
    app.update();
    assert_eq!(app.world().resource::<Ran>().0, ["status"]);
}
