use std::sync::mpsc::Receiver;

use rig_core::Model;
use rig_core::test_utils::{MockRuntime, MockScript, SequencedHttpClient};
use rig_ecs::AgentPlugin;
use rig_ecs::commands::RunCommand;
use rig_ecs::inbox::{Deliver, DeliveryMode};
use rig_ecs::model::ModelChoice;
use rig_ecs::prelude::{AgentId, Conversation, MessageId, TurnOutcome};
use rig_ecs::session_log::SessionLogPlugin;
use rig_harness::prelude::{MainAgentQuery, ShownAgent, main_agent};
use rig_harness::settings::Settings;
use rig_harness_test_support::{
    Ended, MemoryStore, app_on, log_ended, press, reply, run_until, scripted_models, tui_view,
};
use rig_tui::{
    Editor, MainEditor, MainPane, ShowAgent, TranscriptItem, TranscriptView, TuiTestScreen,
};

use super::*;
use crate::test_support::{
    need, need_ok, reasoned_items, request_bodies, responses_connection, streamed_responses,
};
use rig_ecs::spawn::spawn_root;

/// Sends `text` to `agent` and runs frames until its turn, the `n`th of
/// the app, ended.
fn ask(app: &mut App, wakes: &Receiver<()>, (agent, text): (Entity, &str), n: usize) {
    app.world_mut()
        .trigger(Deliver::new(agent, text, DeliveryMode::Queue));
    run_until(app, wakes, |world| world.resource::<Ended>().0.len() >= n);
    let ended = app.world().resource::<Ended>().0.last().cloned();
    assert!(matches!(ended, Some(TurnOutcome::Answered(_))), "{ended:?}");
}

/// The agent the user looks at.
fn shown(app: &App) -> Option<Entity> {
    app.world().resource::<ShownAgent>().0
}

/// An app on `store` with the forks plugin, keeping how turns end.
fn on(store: &MemoryStore, model: &Model<MockScript, MockRuntime>) -> (App, Receiver<()>) {
    let (mut app, wakes) = app_on(store);
    app.insert_resource(Settings::default())
        .insert_resource(scripted_models([("test/model", model)]))
        .add_plugins((AgentPlugin, SessionLogPlugin))
        .init_resource::<Ended>()
        .add_observer(log_ended);
    (app, wakes)
}

fn selected(app: &mut App) -> Option<TranscriptItem> {
    let world = app.world_mut();
    world
        .query_filtered::<&TranscriptView, With<MainPane>>()
        .single(world)
        .ok()?
        .selected
        .clone()
}

#[test]
fn without_forks_alt_up_selects_and_enter_still_sends_the_draft() {
    let model = Model::from_stream_turns([reply("One."), reply("Two."), reply("Three.")]);
    let (mut app, wakes) = on(&MemoryStore::default(), &model);
    app.insert_resource(TuiTestScreen::new(100, 30));
    tui_view(&mut app);
    let agent = spawn_root(
        app.world_mut(),
        (AgentId("main".into()), ModelChoice("test/model".into())),
    )
    .id();
    app.finish();
    app.cleanup();
    app.update();
    app.world_mut().trigger(ShowAgent { entity: agent });
    ask(&mut app, &wakes, (agent, "first question"), 1);
    ask(&mut app, &wakes, (agent, "second question"), 2);
    app.update();
    let message = |app: &App, at| {
        app.world()
            .get::<Conversation>(agent)
            .and_then(|c| c.id(at))
            .map(TranscriptItem::Message)
    };
    press(&mut app, "alt+up");
    assert_eq!(selected(&mut app), message(&app, 3));
    press(&mut app, "alt+up");
    assert_eq!(selected(&mut app), message(&app, 2));
    press(&mut app, "alt+down");
    assert_eq!(selected(&mut app), message(&app, 3));
    press(&mut app, "esc");
    assert_eq!(selected(&mut app), None);
    press(&mut app, "x alt+up alt+up enter");
    run_until(&mut app, &wakes, |world| {
        world.resource::<Ended>().0.len() >= 3
    });
    assert_eq!(shown(&app), Some(agent));
    assert_eq!(
        app.world()
            .get::<Conversation>(agent)
            .map(|c| c.messages().len()),
        Some(6)
    );
}

/// Enter on an earlier message of the user's forks the shown agent just
/// before it, shows the fork with the message back in the input, and a
/// resumed session shows the fork again and sends to it, though the
/// source's id sorts first.
#[test]
fn rewind_forks_before_a_message_shows_the_fork_and_a_resume_continues_it() {
    let model = Model::from_stream_turns([reply("One."), reply("Two.")]);
    let store = MemoryStore::default();
    let (mut app, wakes) = on(&store, &model);
    app.insert_resource(TuiTestScreen::new(100, 30));
    tui_view(&mut app);
    app.add_plugins(ForksPlugin);
    let first = AgentId("00000000-0000-4000-8000-000000000000".to_owned());
    let agent = spawn_root(
        app.world_mut(),
        (first, ModelChoice("test/model".to_owned())),
    )
    .id();
    app.finish();
    app.cleanup();
    app.update();
    app.world_mut().trigger(ShowAgent { entity: agent });
    ask(&mut app, &wakes, (agent, "first question"), 1);
    ask(&mut app, &wakes, (agent, "second question"), 2);
    app.update();
    press(&mut app, "alt+up alt+up");
    let second = app.world().get::<Conversation>(agent).and_then(|c| c.id(2));
    assert_eq!(selected(&mut app), second.map(TranscriptItem::Message));
    press(&mut app, "enter");
    app.update();

    let fork = need!(
        shown(&app).filter(|fork| *fork != agent),
        "the fork is shown"
    );
    let texts = |entity: Entity| -> Vec<String> {
        let conversation = app.world().get::<Conversation>(entity);
        let messages = conversation
            .map(|c| c.messages().to_vec())
            .unwrap_or_default();
        let text = |message: &rig_core::completion::Message| {
            let json = serde_json::to_value(message).unwrap_or_default();
            json.pointer("/content/0/text")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default()
                .to_owned()
        };
        messages.iter().map(|message| text(message)).collect()
    };
    assert_eq!(texts(fork), ["first question", "One."]);
    assert_eq!(texts(agent).len(), 4, "the source is left as it was");
    let world = app.world_mut();
    let mut input = world.query_filtered::<&Editor, With<MainEditor>>();
    let typed = input
        .single(world)
        .ok()
        .map(|input| input.text().to_owned());
    assert_eq!(typed.as_deref(), Some("second question"));
    let fork_id = app.world().get::<AgentId>(fork).cloned();
    app.update();
    drop(app);

    // The session resumed shows the agent shown when it stopped, and talks
    // to it.
    let (mut again, _wakes) = on(&store, &model);
    again.add_plugins(ForksPlugin);
    again.finish();
    again.update();
    let id = |agent: Option<Entity>| agent.and_then(|agent| again.world().get::<AgentId>(agent));
    assert_eq!(id(shown(&again)), fork_id.as_ref());
    let main = again
        .world_mut()
        .run_system_cached(|agents: MainAgentQuery| main_agent(&agents))
        .ok()
        .flatten();
    let id = |agent: Option<Entity>| agent.and_then(|agent| again.world().get::<AgentId>(agent));
    assert_eq!(id(main), fork_id.as_ref());
    drop(again);

    // A program without the app reads the same main agent.
    let saved = rig_harness::rig_memory::Session::read(&store).ok();
    let main = saved.as_ref().and_then(|saved| saved.main_agent());
    assert_eq!(
        main.map(|agent| agent.id.as_str()),
        fork_id.as_ref().map(|id| id.0.as_str())
    );
}

/// A fork that failed leaves nothing pending: a later rewind through the
/// same message shows its fork with its own message back in the input.
#[test]
fn a_failed_fork_leaves_nothing_pending_for_a_later_rewind() {
    let model = Model::from_stream_turns([reply("One."), reply("Two.")]);
    let (mut app, wakes) = on(&MemoryStore::default(), &model);
    app.insert_resource(TuiTestScreen::new(100, 30));
    tui_view(&mut app);
    app.add_plugins(ForksPlugin);
    let model = ModelChoice("test/model".to_owned());
    let agent = spawn_root(app.world_mut(), model).id();
    app.finish();
    app.cleanup();
    app.update();
    app.world_mut().trigger(ShowAgent { entity: agent });
    ask(&mut app, &wakes, (agent, "first question"), 1);
    // The agent has no message m2 yet, so this fork fails.
    app.world_mut()
        .trigger(RunCommand::new(agent, "fork m2".to_owned()));
    app.update();
    assert_eq!(shown(&app), Some(agent), "the fork through m2 failed");
    ask(&mut app, &wakes, (agent, "second question"), 2);
    let second = app.world().get::<Conversation>(agent).and_then(|c| c.id(2));
    assert_eq!(second.map(|id| id.to_string()).as_deref(), Some("m2"));
    let world = app.world_mut();
    let mut main = world.query_filtered::<&mut TranscriptView, With<MainPane>>();
    if let Ok(mut view) = main.single_mut(world) {
        view.selected = second.map(TranscriptItem::Message);
    }
    press(&mut app, "enter");
    app.update();

    assert_ne!(shown(&app), Some(agent), "the rewind's fork is shown");
    let world = app.world_mut();
    let mut input = world.query_filtered::<&Editor, With<MainEditor>>();
    let typed = input
        .single(world)
        .ok()
        .map(|input| input.text().to_owned());
    // The refused `/fork m2` came back to the input too.
    let back = typed
        .as_deref()
        .is_some_and(|typed| typed.contains("second question"));
    assert!(back, "the rewound message is back in the input: {typed:?}");
}

/// Whether `next` is `previous` with items appended to its last field: its
/// bytes up to that field's closing bracket, then more.
fn extends(previous: &str, next: &str) -> bool {
    previous.strip_suffix("]}").is_some_and(|open| {
        next.strip_prefix(open)
            .is_some_and(|more| more.starts_with(','))
    })
}

/// A fork's first request starts with the bytes of its source's last one,
/// through the real OpenAI and ChatGPT Responses wires: same system prompt,
/// tools, options and prompt-cache key, the same items, reasoning
/// ciphertext included, so it reads what the source's requests cached.
#[test]
fn a_forks_first_request_starts_with_the_bytes_of_its_sources_last() {
    use rig_core::providers::{chatgpt, openai};
    for (dialect, model) in [
        (&openai::wire::OPENAI, "gpt-5.4"),
        (&chatgpt::DIALECT, "gpt-6.1-sol"),
    ] {
        let name = dialect.name;
        let http = SequencedHttpClient::new([
            streamed_responses(reasoned_items(1, "One."), Some(900)),
            streamed_responses(reasoned_items(2, "Two."), Some(900)),
            streamed_responses(reasoned_items(3, "Three."), Some(900)),
        ]);
        let unused = Model::from_stream_turns([reply("unused")]);
        let (mut app, wakes) = on(&MemoryStore::default(), &unused);
        app.add_plugins(ForksPlugin);
        let connection = need!(responses_connection((dialect, model), None, &http));
        let agent = spawn_root(app.world_mut(), connection).id();
        app.finish();
        app.update();
        ask(&mut app, &wakes, (agent, "first question"), 1);
        ask(&mut app, &wakes, (agent, "second question"), 2);
        app.world_mut().spawn(ForkAgent::new(agent, None)).observe(
            |made: On<Add<ForkResult>>, results: Query<&ForkResult>, mut commands: Commands| {
                if let Ok(ForkResult(Ok(fork))) = results.get(made.entity) {
                    show(*fork, &mut commands);
                }
            },
        );
        app.update();
        let fork = need!(
            shown(&app).filter(|fork| *fork != agent),
            "{name}: the fork is shown"
        );
        ask(&mut app, &wakes, (fork, "third question"), 3);
        let bodies = request_bodies(&http);
        let [first, second, forked] = bodies.as_slice() else {
            assert_eq!(bodies.len(), 3, "{name}: {bodies:#?}");
            return;
        };
        assert!(extends(first, second), "{name}:\n{first}\n{second}");
        assert!(extends(second, forked), "{name}:\n{second}\n{forked}");
        assert!(
            forked.contains(r#""encrypted_content":"ciphertext-2""#),
            "{name}: {forked}"
        );
        let key = app.world().get::<AgentId>(agent).map(|id| id.0.clone());
        let key = key.map(|key| format!(r#""prompt_cache_key":"{key}""#));
        assert!(
            key.is_some_and(|key| forked.contains(&key)),
            "{name}: the source's cache key: {forked}"
        );
    }
}

fn choose(app: &mut App, title: &str, item: impl Fn(&str) -> bool) {
    use rig_harness::pick::{Chosen, Pick};
    let world = app.world_mut();
    let mut pickers = world.query::<(Entity, &Picker)>();
    let selected = pickers.iter(world).find_map(|(entity, picker)| {
        (picker.title == title)
            .then(|| {
                picker
                    .items
                    .iter()
                    .position(|row| item(&row.label))
                    .map(|index| (entity, index))
            })
            .flatten()
    });
    assert!(selected.is_some(), "no matching item in {title}");
    if let Some((picker, item)) = selected {
        world.trigger(Pick::person(picker, Some(Chosen::item(item))));
    }
    app.update();
}

#[test]
fn tree_branches_through_a_reply_switches_without_forking_and_restores_bookmarks() {
    use rig_core::message::Message;
    use rig_harness::pick::{PickPlugin, ShowsPickers};
    let model = Model::from_stream_turns([reply("Unused")]);
    let store = MemoryStore::default();
    let (mut app, _) = on(&store, &model);
    app.add_plugins((PickPlugin, ForksPlugin));
    app.world_mut().spawn(ShowsPickers);
    let root = spawn_root(app.world_mut(), AgentId("root".to_owned())).id();
    app.finish();
    app.update();
    if let Some(mut c) = app.world_mut().get_mut::<Conversation>(root) {
        for m in [
            Message::user("first"),
            Message::assistant("first reply"),
            Message::user("second"),
            Message::assistant("second reply"),
        ] {
            c.push(m);
        }
    }
    app.update();
    let run = |app: &mut App, agent, text: &str| {
        app.world_mut()
            .trigger(RunCommand::new(agent, text.to_owned()));
        app.update();
    };
    run(&mut app, root, "tree label m1 decision");
    run(&mut app, root, "tree labeled");
    choose(&mut app, "Session branches", |row| {
        row.contains("[decision]")
    });
    let child = shown(&app);
    assert_ne!(child, Some(root));
    let Some(child) = child else { return };
    assert_eq!(
        app.world()
            .get::<Conversation>(child)
            .map(|c| c.messages().len()),
        Some(2)
    );
    run(&mut app, child, "tree");
    choose(&mut app, "Session branches", |row| {
        row.contains("branch tip · root")
    });
    assert_eq!(shown(&app), Some(root));
    let world = app.world_mut();
    assert_eq!(
        world
            .query_filtered::<Entity, With<Agent>>()
            .iter(world)
            .count(),
        2
    );
    drop(app);

    let (mut restored, _) = on(&store, &model);
    restored.add_plugins(ForksPlugin);
    restored.finish();
    restored.update();
    let world = restored.world_mut();
    assert!(world.query::<&ForkBase>().iter(world).next().is_some());
    assert!(
        world
            .query::<&BranchLabels>()
            .iter(world)
            .any(|labels| labels.0.iter().any(|l| l.text == "decision"))
    );
}

#[test]
fn extraction_reopens_its_compacted_image_history_without_the_source_directory() {
    fn check() -> Result<(Session, Vec<Entry>), Box<dyn std::error::Error>> {
        use rig_core::message::{DocumentSourceKind, Image, Message, UserContent};
        use rig_harness_test_support::{app_in, scratch_home};
        let home = scratch_home("branch-extraction");
        let (id, paths) = home.new_session()?;
        let (mut app, _) = app_in(&home, &id);
        app.add_plugins((AgentPlugin, SessionLogPlugin, ForksPlugin));
        let root = spawn_root(app.world_mut(), SystemPrompt("portable prompt".to_owned())).id();
        app.finish();
        app.update();
        let mut c = app
            .world_mut()
            .get_mut::<Conversation>(root)
            .ok_or_else(|| io::Error::other("missing agent"))?;
        c.push(Message::User {
            content: vec![UserContent::Image(Image {
                data: DocumentSourceKind::Base64("AQIDBA==".to_owned()),
                ..Default::default()
            })],
        });
        c.push(Message::assistant("image discussed"));
        let prefix = c.messages().to_vec();
        rig_memory::apply_summary(&mut c, &prefix, "We saw an image.")
            .ok_or_else(|| io::Error::other("no summary"))?;
        c.halt(Halt::Kept);
        app.update();
        let extracted = extract(app.world_mut(), root, None)?;
        drop(app);
        std::fs::remove_dir_all(paths.path())?;
        let destination = StoreOpener::default().open(&home.session(&extracted))?;
        let session = Session::read(&*destination)?;
        let main = session
            .main_agent()
            .ok_or_else(|| io::Error::other("no destination agent"))?;
        let entries = summarized_in_log(&*destination, &main.id)?
            .into_values()
            .flatten()
            .collect();
        std::fs::remove_dir_all(home.sessions())?;
        Ok((session, entries))
    }
    let checked = check();
    assert!(checked.is_ok(), "{checked:?}");
    if let Ok((session, entries)) = checked {
        assert_eq!(session.agents.len(), 1);
        assert!(
            session
                .agents
                .iter()
                .all(|agent| agent.parent.is_none() && agent.saved.len() == 1)
        );
        assert_eq!(entries.len(), 2);
        assert!(
            entries
                .iter()
                .flat_map(|entry| entry.message.images())
                .any(|image| image.data
                    == rig_core::message::DocumentSourceKind::Base64("AQIDBA==".to_owned()))
        );
    }
}

#[test]
fn r1_sessionless_front_refuses_fork_even_with_session_resources() {
    use rig_harness::host::cli::{AppCliExt, Cli, Front};

    let home = rig_harness_test_support::scratch_home("branch-sessionless");
    let (id, _) = need_ok!(home.new_session());
    let (mut app, _) = rig_harness_test_support::app_in(&home, &id);
    app.add_plugins((AgentPlugin, SessionLogPlugin, ForksPlugin));
    app.add_front(Front::new("branch-test").headless().sessionless());
    assert!(app.runs_front("branch-test"));
    assert!(app.world().resource::<Cli>().sessionless());
    app.finish();
    assert!(app.world().contains_resource::<SessionPaths>());
    assert!(app.world().contains_resource::<SessionStore>());
    let agent = spawn_root(app.world_mut(), ()).id();
    app.update();
    let world = app.world_mut();
    let mut recalls = world.resource::<Messages<Recalled>>().get_cursor_current();
    world.trigger(RunCommand::new(agent, "fork at"));
    world.flush();
    let refused = recalls
        .read(world.resource::<Messages<Recalled>>())
        .filter_map(|recall| recall.why.as_deref())
        .any(|why| why.contains("this run does not keep a session"));
    let picker = world.query::<&SessionPicker>().iter(world).next().is_some();
    drop(app);
    assert!(std::fs::remove_dir_all(home.root()).is_ok());
    assert!(refused);
    assert!(!picker);
}

#[test]
fn detached_call_blocks_session_switch_extraction_and_rewind() {
    use rig_harness_test_support::{app_in, calls, scratch_home};

    let home = scratch_home("branch-detached");
    let (id, _) = need_ok!(home.new_session());
    let (mut app, wakes) = app_in(&home, &id);
    let model = Model::from_stream_turns([
        calls("c1", "wait", serde_json::json!({})),
        reply("Waiting."),
    ]);
    app.insert_resource(scripted_models([("test/model", &model)]))
        .add_plugins((
            AgentPlugin,
            SessionLogPlugin,
            crate::sessions::SessionsPlugin,
            ForksPlugin,
        ))
        .init_resource::<Ended>()
        .add_observer(log_ended)
        .add_plugins(NudgePlugin {
            after: std::time::Duration::ZERO,
        })
        .add_open_tool(
            "wait",
            "Wait.",
            ToolOptions::default(),
            |called: On<ToolCalled<serde_json::Value>>, mut commands: Commands| {
                commands.entity(called.call).insert(Waiting);
            },
        );
    let agent = spawn_root(app.world_mut(), ModelChoice("test/model".into())).id();
    app.finish();
    app.update();
    ask(&mut app, &wakes, (agent, "Wait."), 1);
    app.update();
    let world = app.world_mut();
    assert!(world.query::<&TurnOf>().iter(world).next().is_none());
    assert_eq!(
        need_ok!(world.query::<&Detached>().single(world)).agent(),
        agent
    );
    let other = spawn_root(world, AgentId("other".into())).id();
    for (who, command) in [(other, "new"), (other, "resume previous"), (agent, "fork")] {
        let mut recalls = world.resource::<Messages<Recalled>>().get_cursor_current();
        world.trigger(RunCommand::new(who, command));
        world.flush();
        let refused = recalls
            .read(world.resource::<Messages<Recalled>>())
            .filter_map(|recall| recall.why.as_deref())
            .any(|why| why.contains("background"));
        assert!(refused, "{command}");
    }
    let first = need!(world.get::<Conversation>(agent).and_then(|c| c.id(0)));
    let mut notices = world.resource::<Messages<Notice>>().get_cursor_current();
    rewind_at(world, agent, first, None);
    assert!(
        notices
            .read(world.resource::<Messages<Notice>>())
            .any(|n| n.text.contains("background"))
    );
    drop(app);
    assert!(std::fs::remove_dir_all(home.root()).is_ok());
}

fn extraction_fixture(name: &str) -> io::Result<(Home, App, Entity)> {
    let home = rig_harness_test_support::scratch_home(name);
    let (id, _) = home.new_session()?;
    let (mut app, _) = rig_harness_test_support::app_in(&home, &id);
    app.add_plugins((AgentPlugin, SessionLogPlugin, ForksPlugin));
    let agent = spawn_root(app.world_mut(), AgentId("source".into())).id();
    app.finish();
    app.update();
    if let Some(mut c) = app.world_mut().get_mut::<Conversation>(agent) {
        for n in 0..3 {
            c.push(rig_core::message::Message::user(format!("question {n}")));
            c.push(rig_core::message::Message::assistant(format!("answer {n}")));
        }
    }
    app.update();
    Ok((home, app, agent))
}

#[test]
fn r1_failed_extraction_removes_the_destination_directory() {
    let (home, mut app, agent) = need_ok!(extraction_fixture("branch-extract-failure"));
    let directories = || std::fs::read_dir(home.sessions()).map(Iterator::count).ok();
    let before = directories();
    let world = app.world_mut();
    let mut recalls = world.resource::<Messages<Recalled>>().get_cursor_current();
    world.trigger(RunCommand::new(agent, "fork m99"));
    world.flush();
    let failed = recalls
        .read(world.resource::<Messages<Recalled>>())
        .filter_map(|recall| recall.why.as_deref())
        .any(|why| why.contains("Could not extract session"));
    let after = directories();
    drop(app);
    assert!(std::fs::remove_dir_all(home.root()).is_ok());
    assert!(failed);
    assert!(before.is_some());
    assert_eq!(after, before);
}

#[test]
fn named_fork_extracts_to_the_resting_point_before_the_named_prompt() {
    let (home, mut app, agent) = need_ok!(extraction_fixture("branch-extract-named"));
    let world = app.world_mut();
    let mut notices = world.resource::<Messages<Notice>>().get_cursor_current();
    world.trigger(RunCommand::new(agent, "fork m4"));
    world.flush();
    let id = notices
        .read(world.resource::<Messages<Notice>>())
        .find_map(|notice| {
            notice
                .text
                .strip_prefix("Created session ")?
                .split_once('.')?
                .0
                .parse()
                .ok()
        });
    let id = need!(id, "no successful extraction notice");
    let session = StoreOpener::default()
        .open(&home.session(&id))
        .and_then(|store| Session::read(&*store));
    assert_eq!(shown(&app), Some(agent));
    let source = app
        .world()
        .get::<Conversation>(agent)
        .map(|c| c.messages().to_vec())
        .unwrap_or_default();
    drop(app);
    assert!(std::fs::remove_dir_all(home.root()).is_ok());
    assert_eq!(source.len(), 6);
    assert_eq!(
        session
            .ok()
            .as_ref()
            .and_then(Session::main_agent)
            .map(|a| a.conversation.messages()),
        source.get(..4)
    );
}

#[test]
fn r1_stale_checkout_retires_the_fork_completed_after_the_view_changed() {
    let model = Model::from_stream_turns([reply("Unused")]);
    let (mut app, _) = on(&MemoryStore::default(), &model);
    app.add_plugins(ForksPlugin);
    let root = spawn_root(app.world_mut(), ()).id();
    let other = spawn_root(app.world_mut(), ()).id();
    #[derive(Resource, Default)]
    struct Made(Option<Entity>);
    app.init_resource::<Made>().add_observer(
        move |made: On<rig_ecs::fork::AgentForked>,
              mut shown: ResMut<ShownAgent>,
              mut recorded: ResMut<Made>| {
            recorded.0 = Some(made.fork);
            shown.0 = Some(other);
        },
    );
    app.update();
    let world = app.world_mut();
    world.resource_mut::<ShownAgent>().0 = Some(root);
    if let Some(mut c) = world.get_mut::<Conversation>(root) {
        c.push(rig_core::message::Message::assistant(
            "source has a stored turn",
        ));
    }
    assert!(saved(world, root).is_ok());
    let v = need!(version(world, root));
    execute(
        world,
        Plan {
            old: root,
            action: Selection::NotAtBoundary {
                fallback_target: tree::Cut {
                    source: root,
                    lineage: v.0,
                    seq: 0,
                },
                notice: "test checkpoint",
            },
            versions: (v, v),
            abandoned: Vec::new(),
            window: None,
        },
    );
    assert!(world.query::<&Plan>().iter(world).next().is_some());
    app.update();
    assert_eq!(shown(&app), Some(other));
    let world = app.world();
    let made = world.resource::<Made>().0;
    assert!(made.is_some(), "the checkpoint should have succeeded");
    assert!(
        made.is_some_and(|entity| world.get_entity(entity).is_err()),
        "the stale fork should retire"
    );
}

#[test]
fn r1_label_accepts_spaces_and_tabs_before_a_message_id() {
    let model = Model::from_stream_turns([reply("Unused")]);
    let (mut app, _) = on(&MemoryStore::default(), &model);
    app.add_plugins(ForksPlugin);
    let root = spawn_root(app.world_mut(), ()).id();
    app.update();
    let world = app.world_mut();
    if let Some(mut c) = world.get_mut::<Conversation>(root) {
        for n in 0..6 {
            c.push(rig_core::message::Message::assistant(format!("entry {n}")));
        }
    }
    for (separator, note) in [("  ", "spaces"), ("\t", "tab")] {
        world.trigger(RunCommand::new(
            root,
            format!("tree label{separator}m4 {note}"),
        ));
        world.flush();
        let labels = world
            .get::<BranchLabels>(root)
            .map(|labels| labels.0.as_slice());
        assert_eq!(labels.map(<[Label]>::len), Some(1));
        assert_eq!(
            labels
                .and_then(|labels| labels.first())
                .map(|l| (l.id.to_string(), l.text.as_str())),
            Some(("m4".into(), note))
        );
    }
}

#[test]
fn leaving_a_ghost_branch_retires_only_the_untouched_unreferenced_fork() {
    use rig_core::message::Message;
    use rig_ecs::fork::Ancestor;

    let model = Model::from_stream_turns([reply("Unused")]);
    let (mut app, _) = on(&MemoryStore::default(), &model);
    app.add_plugins(ForksPlugin);
    let world = app.world_mut();
    let root = spawn_root(world, AgentId("root".into())).id();
    let from = |agent: &str| {
        ForkedFrom(vec![Ancestor {
            agent: agent.into(),
            since: MessageId::default(),
        }])
    };
    let [empty, nonempty, labeled, referenced] = ["empty", "nonempty", "labeled", "referenced"]
        .map(|id| spawn_root(world, (AgentId(id.into()), from("root"))).id());
    spawn_root(world, from("referenced"));
    if let Some(mut c) = world.get_mut::<Conversation>(nonempty) {
        c.push(Message::assistant("keep this"));
    }
    world
        .commands()
        .entity(labeled)
        .insert(BranchLabels(vec![Label {
            id: MessageId::default(),
            seq: 0,
            lineage: Lineage::default(),
            text: "keep this too".into(),
        }]));
    world.flush();
    for old in [empty, nonempty, labeled, referenced] {
        world.resource_mut::<ShownAgent>().0 = Some(old);
        let versions = need!(
            version(world, old).zip(version(world, root)),
            "missing branch conversation"
        );
        execute(
            world,
            Plan {
                old,
                action: Selection::SwitchToExistingTip(root),
                versions,
                abandoned: Vec::new(),
                window: None,
            },
        );
        world.flush();
        assert_eq!(world.resource::<ShownAgent>().0, Some(root));
        assert_eq!(world.get_entity(old).is_err(), old == empty);
    }
}

/// Holds the call `held` before it starts, as an approval nobody gave.
fn hold_named(
    calls: Query<(Entity, &ToolRequest), (ReadyToStart, ToolCalls)>,
    mut commands: Commands,
) {
    for (call, request) in &calls {
        if request.call.id.to_string() == "held" {
            commands.spawn(HoldOf(call));
        }
    }
}

/// A rewind to the message sent after a stopped turn forks with that turn
/// whole: the call that ran answered as it did, and the one a hold kept from
/// starting answered as stopped.
#[test]
fn a_rewind_past_a_stopped_turn_keeps_each_of_its_calls_answered() {
    use rig_core::message::{Message, UserContent};
    use rig_harness_test_support::calls;

    let model = Model::from_stream_turns([
        calls("c1", "note", serde_json::json!({})),
        calls("held", "note", serde_json::json!({})),
        reply("ok"),
    ]);
    let (mut app, wakes) = on(&MemoryStore::default(), &model);
    app.add_plugins(ForksPlugin)
        .add_open_tool(
            "note",
            "Note.",
            ToolOptions::default(),
            |called: On<ToolCalled<serde_json::Value>>, mut commands: Commands| {
                let noted = Outcome::answered(ToolResult::success("noted".into()));
                commands.entity(called.call).insert_if_new(noted);
            },
        )
        .add_systems(AgentPass, hold_named.in_set(Stage::Gate));
    let agent = spawn_root(app.world_mut(), ModelChoice("test/model".into())).id();
    app.finish();
    app.update();
    app.insert_resource(ShownAgent(Some(agent)));
    let both = Deliver::new(agent, "note it twice", DeliveryMode::Queue);
    app.world_mut().trigger(both);
    run_until(&mut app, &wakes, |world| {
        let holds = world.try_query::<&HoldOf>();
        holds.is_some_and(|mut holds| holds.iter(world).next().is_some())
    });
    app.world_mut().trigger(StopTurn::new(agent));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<Ended>().0.is_empty()
    });
    ask(&mut app, &wakes, (agent, "go on"), 2);
    app.update();

    let world = app.world_mut();
    let conversation = need!(world.get::<Conversation>(agent));
    let last = conversation.entries().rfind(|entry| entry.is_users_own());
    let last = need!(last.map(|entry| entry.id));
    rewind_at(world, agent, last, None);
    run_until(&mut app, &wakes, |world| {
        world.resource::<ShownAgent>().0 != Some(agent)
    });
    let fork = need!(shown(&app).and_then(|fork| app.world().get::<Conversation>(fork)));
    let mut answers = Vec::new();
    for message in fork.messages() {
        if let Message::User { content } = &**message {
            let results = content.iter().filter_map(UserContent::as_tool_result);
            answers.extend(results.map(|result| format!("{:?}", result.content)));
        }
    }
    let kept = matches!(answers.as_slice(), [noted, stopped]
        if noted.contains("noted") && !stopped.contains("noted"));
    assert!(kept, "{answers:?}");
    // The message, and each call with its answer: nothing sent later.
    assert_eq!(fork.messages().len(), 5, "{:?}", fork.messages());
}
