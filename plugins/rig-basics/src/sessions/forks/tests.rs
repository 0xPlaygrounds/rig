use std::sync::mpsc::Receiver;

use rig_core::test_utils::{MockCompletionModel, MockHttpResponse, SequencedHttpClient};
use rig_ecs::AgentPlugin;
use rig_ecs::inbox::{Deliver, DeliveryMode};
use rig_ecs::model::{Connection, ModelChoice};
use rig_ecs::prelude::{AgentId, Conversation, MessageId, TurnOutcome};
use rig_ecs::session_log::SessionLogPlugin;
use rig_harness::commands::RunCommand;
use rig_harness::prelude::{MainAgentQuery, ShownAgent, main_agent};
use rig_harness::settings::Settings;
use rig_harness_test_support::{
    Ended, MemoryStore, app_on, log_ended, press, reply, run_until, scripted_models, tui_view,
};
use rig_tui::{
    Editor, MainEditor, MainPane, ShowAgent, TranscriptItem, TranscriptView, TuiTestScreen,
};

use super::*;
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
fn on(store: &MemoryStore, model: &MockCompletionModel) -> (App, Receiver<()>) {
    let (mut app, wakes) = app_on(store);
    app.insert_resource(Settings::default())
        .insert_resource(scripted_models([("test/model", model)]))
        .add_plugins((AgentPlugin, SessionLogPlugin))
        .init_resource::<Ended>()
        .add_observer(log_ended);
    (app, wakes)
}

/// Enter on an earlier message of the user's forks the shown agent just
/// before it, shows the fork with the message back in the input, and a
/// resumed session shows the fork again and sends to it, though the
/// source's id sorts first.
#[test]
fn rewind_forks_before_a_message_shows_the_fork_and_a_resume_continues_it() {
    let model = MockCompletionModel::from_stream_turns([reply("One."), reply("Two.")]);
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
    let second: Option<MessageId> = app.world().get::<Conversation>(agent).and_then(|c| c.id(2));
    let world = app.world_mut();
    let mut main = world.query_filtered::<&mut TranscriptView, With<MainPane>>();
    if let Ok(mut view) = main.single_mut(world) {
        view.selected = second.map(TranscriptItem::Message);
    }
    press(&mut app, "enter");
    app.update();

    let fork = shown(&app).filter(|fork| *fork != agent);
    assert!(fork.is_some(), "the fork is shown");
    let Some(fork) = fork else { return };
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
    let model = MockCompletionModel::from_stream_turns([reply("One."), reply("Two.")]);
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

/// A Responses reply streamed with `items` as its output.
fn streamed(items: Vec<serde_json::Value>) -> MockHttpResponse {
    let mut body = String::new();
    for (index, item) in items.iter().enumerate() {
        let event = serde_json::json!({
            "type": "response.output_item.done", "output_index": index, "item": item,
        });
        body.push_str(&format!(
            "event: response.output_item.done\ndata: {event}\n\n"
        ));
    }
    let usage = serde_json::json!({
        "input_tokens": 900, "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": 5, "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 905,
    });
    let done = serde_json::json!({"type": "response.completed", "response": {
        "id": "resp_1", "object": "response", "status": "completed", "model": "gpt-5.4",
        "output": items, "usage": usage,
    }});
    body.push_str(&format!("event: response.completed\ndata: {done}\n\n"));
    MockHttpResponse::success_typed(body, "text/event-stream")
}

/// A reply's reasoning item `n`, with its ciphertext, and its text.
fn reasoned(n: usize, text: &str) -> Vec<serde_json::Value> {
    vec![
        serde_json::json!({
            "type": "reasoning", "id": format!("rs_{n}"), "summary": [], "content": [],
            "encrypted_content": format!("ciphertext-{n}"),
        }),
        serde_json::json!({
            "type": "message", "id": format!("msg_{n}"), "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        }),
    ]
}

/// The catalog's `model` through the real Responses wire of `dialect`
/// over `http`, a scripted transport.
fn responses(
    (dialect, model): (&rig_core::providers::openai::wire::Dialect, &str),
    http: &SequencedHttpClient,
) -> Option<Connection> {
    let served = rig_core::providers::openai::OpenAIConfig::with_key(dialect, "key")
        .connect(http.clone())
        .completion(model);
    let spec = rig_core::catalog::Catalog::builtin()
        .resolve(&format!("{}/{model}", dialect.name))
        .ok()?
        .shared();
    let handler = rig_core::serve::adapters::ModelAdapter::<rig_core::operation::Completion>::new(
        spec.reference(),
        served,
    );
    Some(Connection {
        spec,
        handler: rig_ecs::effects::Handler(rig_core::serve::ErasedHandler::new(handler)),
    })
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
            streamed(reasoned(1, "One.")),
            streamed(reasoned(2, "Two.")),
            streamed(reasoned(3, "Three.")),
        ]);
        let unused = MockCompletionModel::from_stream_turns([reply("unused")]);
        let (mut app, wakes) = on(&MemoryStore::default(), &unused);
        app.add_plugins(ForksPlugin);
        let Some(connection) = responses((dialect, model), &http) else {
            return;
        };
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
        let fork = shown(&app).filter(|fork| *fork != agent);
        assert!(fork.is_some(), "{name}: the fork is shown");
        let Some(fork) = fork else { return };
        ask(&mut app, &wakes, (fork, "third question"), 3);
        let bodies: Vec<String> = http
            .requests()
            .iter()
            .map(|request| String::from_utf8_lossy(&request.body).into_owned())
            .collect();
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
    let model = MockCompletionModel::from_stream_turns([reply("Unused")]);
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
        rig_memory::apply_summary(
            &mut c,
            &prefix,
            &rig_memory::SummaryState {
                summary: "We saw an image.".to_owned(),
                ..Default::default()
            },
        )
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
    let created = home.new_session();
    assert!(created.is_ok(), "{created:?}");
    let Ok((id, _)) = created else { return };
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
    let fixture = extraction_fixture("branch-extract-failure");
    assert!(fixture.is_ok());
    let Ok((home, mut app, agent)) = fixture else {
        return;
    };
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
    let fixture = extraction_fixture("branch-extract-named");
    assert!(fixture.is_ok());
    let Ok((home, mut app, agent)) = fixture else {
        return;
    };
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
    assert!(id.is_some(), "no successful extraction notice");
    let Some(id) = id else { return };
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
    let model = MockCompletionModel::from_stream_turns([reply("Unused")]);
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
    let v = version(world, root);
    assert!(v.is_some());
    let Some(v) = v else { return };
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
    let model = MockCompletionModel::from_stream_turns([reply("Unused")]);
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

    let model = MockCompletionModel::from_stream_turns([reply("Unused")]);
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
        let versions = version(world, old).zip(version(world, root));
        assert!(versions.is_some(), "missing branch conversation");
        let Some(versions) = versions else { return };
        execute(
            world,
            Plan {
                old,
                action: Selection::SwitchToExistingTip(root),
                versions,
                abandoned: Vec::new(),
            },
        );
        world.flush();
        assert_eq!(world.resource::<ShownAgent>().0, Some(root));
        assert_eq!(world.get_entity(old).is_err(), old == empty);
    }
}
