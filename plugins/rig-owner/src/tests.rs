//! Clients on the owner's real socket, with scripted models behind it.

#![allow(clippy::expect_used, reason = "test fixtures")]

use std::collections::HashMap;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

use rig_core::message::Message as Said;
use rig_core::test_utils::{MockCompletionModel, MockError, MockStreamEvent};
use rig_harness::ask::AskPlugin;
use rig_harness::harness_protocol::Invocation;
use rig_harness::pick::PickPlugin;
use rig_harness::prelude::*;
use rig_harness::rig_ecs::commands::CommandPlugin;
use rig_harness::run::RunPlugin;
use rig_harness_test_support::{
    MemoryStore, app_on, calls, connect, first_agent, reply, scratch_dir, scripted_models,
};

use crate::OwnerPlugin;
use crate::plugin::{FRONT, SocketPath};
use crate::wire::{
    Block, CLIENT_LINE_LIMIT, CallStatus, ClientLine, ErrorCode, Mode, OWNER_LINE_LIMIT, Op,
    Outcome as Told, OwnerLine, Role, State, Status, Versioned,
};

/// How long a test waits for what must come.
const DEADLINE: Duration = Duration::from_secs(20);

/// An owner, its agent and the model that answers it.
struct Owner {
    app: App,
    wakes: Receiver<()>,
    path: PathBuf,
    agent: Entity,
    id: String,
    model: MockCompletionModel,
    _runtime: tokio::runtime::Runtime,
}

/// The text each `note` command ran with, and for whom.
#[derive(Resource, Default)]
struct Noted(Vec<(Entity, String)>);

/// Holds the turns' model calls while it exists.
#[derive(Resource)]
struct Hold;

fn hold(
    calls: Query<Entity, (ReadyToStart, With<TurnCall>, Without<Holds>)>,
    mut commands: Commands,
) {
    for call in &calls {
        commands.spawn((HoldOf(call), Name::new("test hold")));
    }
}

/// A directory only this user can enter.
fn private(name: &str) -> PathBuf {
    let dir = scratch_dir(name);
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).expect("a private directory");
    dir
}

fn owner(name: &str, turns: Vec<Vec<MockStreamEvent>>) -> Owner {
    let path = private(name).join("o.sock");
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .expect("a runtime");
    let (mut app, wakes) = app_on(&MemoryStore::default());
    app.insert_resource(TokioRuntime(runtime.handle().clone()))
        .insert_resource(SocketPath(path.clone()))
        .insert_resource(Invoked {
            args: Invocation {
                flags: vec![(FRONT.to_owned(), None)],
                ..Invocation::default()
            },
            terminal: false,
        })
        .insert_resource(scripted_models([]))
        .init_resource::<Noted>()
        .add_plugins((
            AgentPlugin,
            CommandPlugin,
            AskPlugin,
            PickPlugin,
            RunPlugin,
            OwnerPlugin,
        ))
        .add_command(
            "note",
            "Notes its text",
            |In(args): In<CommandArgs>, mut noted: ResMut<Noted>| {
                noted.0.push((args.agent, args.args));
            },
        )
        .add_command(
            "choose",
            "Opens a picker",
            |_: In<NoArgs>, mut commands: Commands| {
                commands.spawn(Picker::new("Size").item("S", "note s").item("L", "note l"));
            },
        )
        .add_systems(
            AgentPass,
            hold.in_set(Stage::Gate).run_if(resource_exists::<Hold>),
        );
    app.finish();
    app.cleanup();
    app.update();
    app.update();
    let agent = first_agent(app.world_mut()).expect("an agent");
    let model = MockCompletionModel::from_stream_turns(turns);
    let connection = connect(&model).expect("a connection");
    app.world_mut().entity_mut(agent).insert(connection);
    let id = app.world().get::<AgentId>(agent).expect("an id").0.clone();
    Owner {
        app,
        wakes,
        path,
        agent,
        id,
        model,
        _runtime: runtime,
    }
}

/// A client's connection, and what it was last told.
struct Client {
    stream: UnixStream,
    lines: Receiver<OwnerLine>,
    incarnation: String,
    state: Option<State>,
    outcomes: HashMap<String, Told>,
    errors: Vec<(Option<String>, ErrorCode)>,
}

impl Client {
    fn send(&mut self, line: ClientLine) {
        let mut text = serde_json::to_string(&Versioned::new(line)).expect("a line");
        text.push('\n');
        self.stream.write_all(text.as_bytes()).expect("sent");
    }

    fn request(&mut self, id: &str, op: Op) {
        let incarnation = self.incarnation.clone();
        let id = id.to_owned();
        self.send(ClientLine::Request {
            id,
            incarnation,
            op,
        });
    }

    fn read(&mut self) {
        while let Ok(line) = self.lines.try_recv() {
            match line {
                OwnerLine::Welcome { incarnation, .. } => self.incarnation = incarnation,
                OwnerLine::State { state, .. } => self.state = Some(state),
                OwnerLine::Outcome(told) => {
                    self.outcomes.insert(told.id.clone(), told);
                }
                OwnerLine::Error { id, code, .. } => self.errors.push((id, code)),
            }
        }
    }

    fn status(&self, id: &str) -> Option<Status> {
        Some(self.outcomes.get(id)?.status)
    }
}

impl Owner {
    /// Runs frames until `done` holds of what `client` was told.
    #[track_caller]
    fn until(&mut self, client: &mut Client, done: impl Fn(&Client) -> bool) {
        let started = Instant::now();
        loop {
            client.read();
            if done(client) {
                return;
            }
            assert!(
                started.elapsed() < DEADLINE,
                "never told; outcomes {:?}, errors {:?}, state {:.3000}",
                client.outcomes,
                client.errors,
                format!("{:?}", client.state)
            );
            self.app.update();
            self.wakes.recv_timeout(Duration::from_millis(10)).ok();
        }
    }

    fn connect(&self) -> Client {
        let stream = UnixStream::connect(&self.path).expect("a connection");
        let (sender, lines) = channel();
        let reader = BufReader::new(stream.try_clone().expect("a reader"));
        std::thread::spawn(move || {
            for line in reader.lines().map_while(Result::ok) {
                assert!(line.len() <= OWNER_LINE_LIMIT);
                let line: Versioned<OwnerLine> = serde_json::from_str(&line).expect("a line");
                if sender.send(line.line).is_err() {
                    return;
                }
            }
        });
        Client {
            stream,
            lines,
            incarnation: String::new(),
            state: None,
            outcomes: HashMap::new(),
            errors: Vec::new(),
        }
    }

    #[track_caller]
    fn attach(&mut self, name: &str) -> Client {
        let mut client = self.connect();
        let name = name.to_owned();
        client.send(ClientLine::Hello { client: name });
        self.until(&mut client, |client| client.state.is_some());
        client
    }

    fn say(&self, text: &str, literal: bool) -> Op {
        Op::Message {
            agent: self.id.clone(),
            text: text.to_owned(),
            literal,
            mode: Mode::Steer,
        }
    }

    fn command(&self, line: &str) -> Op {
        Op::Command {
            agent: self.id.clone(),
            line: line.to_owned(),
        }
    }

    fn noted(&self) -> Vec<&str> {
        let noted = &self.app.world().resource::<Noted>().0;
        noted.iter().map(|(_, text)| text.as_str()).collect()
    }
}

/// The first agent's blocks of the items by `role`.
fn blocks(client: &Client, role: Role) -> Vec<Block> {
    let agents = client.state.iter().flat_map(|state| state.agents.first());
    let items = agents.flat_map(|agent| &agent.items);
    items
        .filter(|item| item.role == role)
        .flat_map(|item| item.blocks.clone())
        .collect()
}

fn text(text: &str) -> Block {
    Block::Text {
        text: text.to_owned(),
    }
}

#[test]
fn a_literal_message_is_delivered_once_word_for_word_and_runs_no_command() {
    let mut owner = owner("ro-literal", vec![reply("Noted."), reply("Never asked.")]);
    let mut client = owner.attach("a");
    let op = owner.say("/note leave escape mode", true);
    client.request("1", op.clone());
    client.request("1", op);
    client.request("1", owner.say("something else", true));
    owner.until(&mut client, |client| {
        client.status("1") == Some(Status::Completed)
            && !client.errors.is_empty()
            && blocks(client, Role::Assistant) == [text("Noted.")]
    });
    assert_eq!(client.errors, [(Some("1".into()), ErrorCode::Conflict)]);
    assert_eq!(
        blocks(&client, Role::User),
        [text("/note leave escape mode")]
    );
    assert!(owner.noted().is_empty());
    assert_eq!(owner.model.request_count(), 1);
    let told = client.outcomes.get("1").expect("an outcome");
    assert!(told.turn.is_some() && told.item.is_some(), "{told:?}");
}

#[test]
fn a_command_tells_how_it_went_and_a_typed_line_is_one_too() {
    let mut owner = owner("ro-command", vec![]);
    let mut client = owner.attach("a");
    client.request("good", owner.command("note one"));
    client.request("typed", owner.say("/note two", false));
    client.request("bad", owner.command("nosuch"));
    let nobody = Op::Command {
        agent: "nobody".into(),
        line: "note three".into(),
    };
    client.request("nobody", nobody);
    owner.until(&mut client, |client| {
        let told = client.outcomes.values();
        client.outcomes.len() == 4 && told.into_iter().all(|told| told.status.is_final())
    });
    assert_eq!(client.status("good"), Some(Status::Completed));
    assert_eq!(client.status("typed"), Some(Status::Completed));
    assert_eq!(client.status("bad"), Some(Status::Refused));
    assert_eq!(client.status("nobody"), Some(Status::Refused));
    let why = client.outcomes.get("bad").and_then(|it| it.detail.clone());
    assert!(why.is_some_and(|why| why.contains("/nosuch")));
    assert_eq!(owner.noted(), ["one", "two"]);
    let commands = client.state.map(|state| state.commands).unwrap_or_default();
    assert!(commands.iter().any(|command| command.name == "note"));
}

#[test]
fn a_client_that_leaves_mid_turn_finds_the_reply_in_flight_and_its_outcome() {
    let mut owner = owner("ro-reattach", vec![reply("All of it.")]);
    owner.app.insert_resource(Hold);
    let mut client = owner.attach("a");
    client.request("1", owner.say("go", true));
    owner.until(&mut client, |client| {
        client.status("1") == Some(Status::Delivered)
    });
    drop(client);
    let world = owner.app.world_mut();
    let mut turn_calls = world.query_filtered::<Entity, With<TurnCall>>();
    let call = turn_calls.single(world).expect("a model call");
    world.entity_mut(call).insert(Partial {
        text: "Half".into(),
        ..Partial::default()
    });
    let mut again = owner.attach("a");
    let mut other = owner.attach("b");
    let streams = |client: &Client| {
        let agent = client.state.as_ref().and_then(|it| it.agents.first());
        let live = agent.and_then(|agent| agent.live.as_ref());
        live.is_some_and(|live| live.blocks == [text("Half")])
    };
    owner.until(&mut again, streams);
    owner.until(&mut other, streams);
    owner.until(&mut again, |client| {
        client.status("1") == Some(Status::Delivered)
    });
    assert!(other.outcomes.is_empty(), "another client's request");
    let world = owner.app.world_mut();
    world.remove_resource::<Hold>();
    world
        .entity_mut(call)
        .remove::<Partial>()
        .despawn_related::<Holds>();
    owner.until(&mut again, |client| {
        client.status("1") == Some(Status::Completed)
            && blocks(client, Role::Assistant) == [text("All of it.")]
    });
}

#[test]
fn a_pick_is_for_the_agent_that_asked_and_the_revision_seen() {
    let mut owner = owner("ro-pick", vec![]);
    let mut client = owner.attach("a");
    client.request("open", owner.command("choose"));
    owner.until(&mut client, |client| {
        let pickers = client.state.as_ref().map(|state| state.pickers.len());
        pickers == Some(1) && client.status("open") == Some(Status::Completed)
    });
    let opened = client.outcomes.get("open").map(|told| told.pickers.clone());
    let state = client.state.clone().unwrap_or_default();
    let picker = state.pickers.first().expect("a picker").clone();
    assert_eq!(opened, Some(vec![picker.id.clone()]));
    // The list changes, and someone looks at another agent.
    let world = owner.app.world_mut();
    let other = spawn_root(world, ()).id();
    world.insert_resource(ShownAgent(Some(other)));
    let mut pickers = world.query::<&mut Picker>();
    for mut picker in pickers.iter_mut(world) {
        picker.items.reverse();
    }
    let pick = |revision| Op::Pick {
        picker: picker.id.clone(),
        revision,
        items: vec![0],
        text: None,
    };
    client.request("stale", pick(picker.revision));
    owner.until(&mut client, |client| {
        client.status("stale") == Some(Status::Refused)
    });
    assert!(owner.noted().is_empty());
    owner.until(&mut client, |client| {
        let mut pickers = client.state.iter().flat_map(|state| &state.pickers);
        pickers.any(|now| now.revision > picker.revision)
    });
    let now = client.state.clone().unwrap_or_default().pickers;
    let now = now.first().expect("a picker").revision;
    client.request("pick", pick(now));
    owner.until(&mut client, |client| {
        let pickers = client.state.as_ref().map(|state| state.pickers.len());
        pickers == Some(0) && client.status("pick") == Some(Status::Completed)
    });
    let noted = &owner.app.world().resource::<Noted>().0;
    assert_eq!(noted, &[(owner.agent, "l".to_owned())]);
}

#[test]
fn a_stop_ends_only_the_turn_it_names() {
    let mut owner = owner("ro-stop", vec![reply("Never.")]);
    owner.app.insert_resource(Hold);
    let mut client = owner.attach("a");
    client.request("ask", owner.say("go", true));
    owner.until(&mut client, |client| {
        client.status("ask") == Some(Status::Delivered)
    });
    let turn = client.outcomes.get("ask").and_then(|it| it.turn.clone());
    let agent = owner.id.clone();
    let stop = |turn: Option<String>| Op::Stop {
        agent: agent.clone(),
        turn,
    };
    client.request("wrong", stop(Some("t999".into())));
    owner.until(&mut client, |client| {
        client.status("wrong") == Some(Status::Refused)
    });
    assert_eq!(client.status("ask"), Some(Status::Delivered));
    client.request("right", stop(turn.clone()));
    owner.until(&mut client, |client| {
        client.status("right") == Some(Status::Completed)
            && client.status("ask") == Some(Status::Stopped)
    });
    client.request("late", stop(turn));
    owner.until(&mut client, |client| {
        client.status("late") == Some(Status::Refused)
    });
}

#[test]
fn a_failed_turn_fails_its_request_and_the_words_come_back() {
    let failure = MockStreamEvent::Error(MockError::request("broken"));
    let mut owner = owner("ro-failed", vec![vec![failure]]);
    let mut client = owner.attach("a");
    client.request("1", owner.say("precious words", true));
    owner.until(&mut client, |client| {
        let mut notices = client.state.iter().flat_map(|state| &state.notices);
        client.status("1") == Some(Status::Failed)
            && notices.any(|notice| notice.returned && notice.text == "precious words")
    });
}

#[test]
fn lines_for_another_owner_or_version_do_nothing() {
    let mut owner = owner("ro-lines", vec![]);
    let mut client = owner.attach("a");
    let op = owner.command("note never");
    client.send(ClientLine::Request {
        id: "old".into(),
        incarnation: "another".into(),
        op: op.clone(),
    });
    client.send(ClientLine::Status { id: "old".into() });
    client
        .stream
        .write_all(b"{\"v\":2}\nnot json\n")
        .expect("sent");
    owner.until(&mut client, |client| client.errors.len() == 3);
    let huge = vec![b'x'; CLIENT_LINE_LIMIT + 1];
    client.stream.write_all(&huge).expect("sent");
    owner.until(&mut client, |client| client.errors.len() == 4);
    assert_eq!(
        client.errors,
        [
            (Some("old".into()), ErrorCode::StaleIncarnation),
            (None, ErrorCode::Version),
            (None, ErrorCode::Invalid),
            (None, ErrorCode::Invalid),
        ]
    );
    assert_eq!(client.status("old"), Some(Status::Unknown));
    let mut rude = owner.connect();
    rude.send(ClientLine::Request {
        id: "1".into(),
        incarnation: client.incarnation.clone(),
        op,
    });
    owner.until(&mut rude, |rude| !rude.errors.is_empty());
    assert!(owner.noted().is_empty());
}

#[test]
fn a_client_that_never_reads_holds_up_nobody() {
    let mut owner = owner("ro-slow", vec![]);
    let mut slow = UnixStream::connect(&owner.path).expect("a connection");
    slow.write_all(b"{\"v\":1,\"type\":\"hello\",\"client\":\"slow\"}\n")
        .expect("sent");
    let mut client = owner.attach("a");
    let long = "x".repeat(4000);
    for round in 0..40 {
        let said = format!("{round} {long}");
        let world = owner.app.world_mut();
        world.write_message(Notice::info(None, said.clone()));
        owner.until(&mut client, |client| {
            let last = client.state.as_ref().and_then(|it| it.notices.last());
            last.is_some_and(|notice| notice.text == said)
        });
    }
}

#[test]
fn a_transcript_shows_calls_with_results_and_not_what_only_the_model_reads() {
    let turns = vec![
        calls("c1", "nosuch", serde_json::json!({ "path": "a" })),
        reply("Done."),
    ];
    let mut owner = owner("ro-visible", turns);
    let world = owner.app.world_mut();
    let mut agent = world.entity_mut(owner.agent);
    agent.insert(SystemPrompt("SECRET PROMPT".into()));
    let mut conversation = agent.get_mut::<Conversation>().expect("a conversation");
    conversation.push(Said::user(
        "<unattached path=\"x\">\nSECRET NOTE</unattached>",
    ));
    conversation.push(Said::assistant("Earlier."));
    let mut client = owner.attach("a");
    client.request("1", owner.say("go", true));
    owner.until(&mut client, |client| {
        blocks(client, Role::Assistant).contains(&text("Done."))
    });
    let replies = blocks(&client, Role::Assistant);
    assert!(
        replies.iter().any(|block| matches!(
            block,
            Block::ToolCall { name, status: CallStatus::Failed, output: Some(_), .. }
                if name == "nosuch"
        )),
        "{replies:?}"
    );
    assert_eq!(blocks(&client, Role::User), [text("go")]);
    let all = serde_json::to_string(&client.state).expect("a state");
    assert!(!all.contains("SECRET"), "{all}");
}

#[test]
fn a_long_session_fits_a_line_and_says_what_is_missing() {
    let mut owner = owner("ro-long", vec![]);
    let world = owner.app.world_mut();
    // Control characters take six bytes each on the wire.
    let long = "\u{1}é".repeat(40_000);
    let mut agents = vec![owner.agent];
    agents.extend((0..40).map(|_| spawn_root(world, ()).id()));
    for agent in agents {
        let mut agent = world.entity_mut(agent);
        let mut conversation = agent.get_mut::<Conversation>().expect("a conversation");
        for _ in 0..6 {
            conversation.push(Said::user(long.clone()));
            conversation.push(Said::assistant("ok"));
        }
    }
    let mut client = owner.attach("a");
    owner.until(&mut client, |client| {
        let state = client.state.as_ref();
        state.is_some_and(|state| state.agents_omitted > 0)
    });
    let state = client.state.unwrap_or_default();
    assert_eq!(state.agents.len() + state.agents_omitted, 41);
    for agent in &state.agents {
        assert_eq!(agent.earlier + agent.items.len(), 12, "{}", agent.id);
        let whole = [text("ok")];
        let mut items = agent.items.iter();
        assert!(items.all(|item| item.truncated || item.blocks == whole));
    }
}

#[test]
fn an_idle_owner_stops_waking_itself() {
    let mut owner = owner("ro-idle", vec![]);
    let mut client = owner.attach("a");
    client.request("1", owner.command("note x"));
    owner.until(&mut client, |client| {
        client.status("1") == Some(Status::Completed)
    });
    let started = Instant::now();
    while owner.wakes.recv_timeout(Duration::from_millis(300)).is_ok() {
        owner.app.update();
        assert!(started.elapsed() < DEADLINE, "it wakes for ever");
    }
}

#[test]
fn a_socket_is_private_and_has_one_owner() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("a runtime");
    let _entered = runtime.enter();
    let bind = |path: &Path| crate::server::bind(path);
    let dir = private("ro-bind");
    let path = dir.join("o.sock");
    let first = bind(&path).expect("bound");
    let mode = fs::metadata(&path).expect("a socket").permissions().mode();
    assert_eq!(mode & 0o077, 0);
    assert!(bind(&path).is_err(), "another owner listens");
    drop(first);
    assert!(!path.exists());
    // A killed owner leaves its socket behind.
    drop(std::os::unix::net::UnixListener::bind(&path).expect("bound"));
    assert!(path.exists());
    drop(bind(&path).expect("a dead owner's socket is replaced"));
    fs::write(&path, "kept").expect("written");
    assert!(bind(&path).is_err());
    assert_eq!(fs::read_to_string(&path).ok().as_deref(), Some("kept"));
    fs::remove_file(&path).expect("removed");
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o750)).expect("opened");
    assert!(bind(&path).is_err(), "others can enter the directory");
}
