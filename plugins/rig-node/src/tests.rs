use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::Receiver as Wakes;
use std::time::Instant;

use rig_basics::coding_tools::AttachPlugin;
use rig_harness::activity::ActivityPlugin;
use rig_harness::ask::AskPlugin;
use rig_harness::rig_core::Model;
use rig_harness::rig_core::completion::Message;
use rig_harness::rig_core::error::{ErrorKind, ErrorReport};
use rig_harness::rig_core::test_utils::{MockRuntime, MockScript};
use rig_harness::rig_core::tool::ExitStatus;
use rig_harness_test_support::{MemoryStore, app_on, calls, connect, first_agent, reply};
use rig_memory::{DirStore, apply_summary};
use rig_nodes::{Action, AgentState, CallStatus, Page, Reader, RowKind, Target, Tell};
use serde_json::json;
use tokio::runtime::Runtime;

use super::*;

mod continuation;
mod faults;
mod killed;
mod load;
pub(crate) mod ordinary;
mod stream;

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct Args {
    how: String,
}

/// What is there. Without it the test fails.
pub(crate) fn need<T>(value: Option<T>, what: &str) -> T {
    assert!(value.is_some(), "{what}");
    value.unwrap_or_else(|| std::process::abort())
}

/// What a tool says whose link broke while it was at work.
fn lost() -> ToolResult {
    ToolResult::failed(ToolExecutionError::new(
        ToolErrorKind::Network,
        "the link broke",
    ))
}

/// How often the tool ran, and whether what hangs may end.
#[derive(Resource, Clone, Default)]
pub(crate) struct Runs(Arc<AtomicUsize>, Arc<AtomicBool>);

/// The file a `write` adds to, which outlives the process.
#[derive(Resource)]
struct Ledger(std::path::PathBuf);

/// Ends as its argument says. `hang` ends when it may, and `write` never.
fn ran(
    call: On<ToolCalled<Args>>,
    runs: Res<Runs>,
    ledger: Option<Res<Ledger>>,
    mut decisions: Query<&mut Decision>,
    mut commands: Commands,
) {
    use std::io::Write;
    runs.0.fetch_add(1, Ordering::SeqCst);
    let result = match call.args.how.as_str() {
        "work" => ToolResult::success(ToolOutput::text("worked")),
        "fail" => ToolResult::failed(ToolExecutionError::other("disk full")),
        "mislead" => {
            let text = format!("Not run: so it says. {UNCERTAIN}");
            ToolResult::failed(ToolExecutionError::other(text))
        }
        "late" => ToolResult::failed(ToolExecutionError::timeout("took too long")),
        "lose" => lost(),
        // Its server went, and it ended without an answer.
        "serve" => ToolResult::failed(ToolExecutionError::provider("the server closed")),
        "crash" => {
            if let Ok(mut decision) = decisions.get_mut(call.call) {
                let report = ErrorReport::new(ErrorKind::Internal, "it panicked");
                decision.decide(Decider::plugin("test"), Err(report));
            }
            return;
        }
        // A process that it ran ended so, which its text and a fact say, as with `shell`.
        "exit 0" | "exit 1" | "signal" | "time" => {
            let status = match call.args.how.as_str() {
                "signal" => ExitStatus::Signaled,
                "time" => ExitStatus::TimedOut,
                code => ExitStatus::Exited(i32::from(code.ends_with('1'))),
            };
            let mut facts = ToolContext::new();
            assert!(facts.insert_result(status).is_ok());
            let facts = Published(facts.into_result_context());
            commands.entity(call.call).insert(facts);
            ToolResult::success(ToolOutput::text("its output"))
        }
        "hang" => {
            commands.entity(call.call).insert(Hangs);
            return;
        }
        _ => {
            let wrote = ledger.is_some_and(|ledger| {
                let mut file = std::fs::File::options();
                let file = file.append(true).create(true).open(&ledger.0);
                file.is_ok_and(|mut file| file.write_all(b"X").is_ok())
            });
            assert!(wrote, "there is no ledger");
            return;
        }
    };
    if let Ok(mut decision) = decisions.get_mut(call.call) {
        decision.decide(Decider::plugin("test"), result);
    }
}

#[derive(Component)]
struct Hangs;

fn let_go(
    runs: Res<Runs>,
    mut calls: Query<&mut Decision, (With<Hangs>, Without<Outcome>, Without<Settled>)>,
) {
    if runs.1.load(Ordering::SeqCst) {
        for mut decision in &mut calls {
            let result = ToolResult::success(ToolOutput::text("let go"));
            decision.decide(Decider::plugin("test"), result);
        }
    }
}

/// A session with the plugin, and its loop.
pub(crate) struct Running {
    pub(crate) app: App,
    _wakes: Wakes<()>,
    pub(crate) runtime: Runtime,
    runs: Runs,
    pub(crate) agent: String,
}

fn target(agent: &str) -> Target {
    Target {
        node: "node".into(),
        session: "session".into(),
        agent: agent.into(),
    }
}

pub(crate) fn submit(id: &str, text: &str) -> Op {
    Op::Submit {
        attached: Vec::new(),
        continues: None,
        id: id.into(),
        text: text.into(),
        from: Origin::Person,
        queue: false,
    }
}

pub(crate) fn calling(how: &str) -> Model<MockScript, MockRuntime> {
    Model::from_stream_turns([
        calls("same", "act", json!({"how": how})),
        reply("finished"),
        reply("and more"),
        reply("and yet more"),
    ])
}

impl Running {
    pub(crate) fn start(
        store: &MemoryStore,
        model: &Model<MockScript, MockRuntime>,
        runs: &Runs,
    ) -> Self {
        let (app, wakes) = app_on(store);
        Self::boot(app, wakes, model, runs)
    }

    fn of(how: &str) -> (Self, Model<MockScript, MockRuntime>) {
        let model = calling(how);
        let running = Self::start(&MemoryStore::default(), &model, &Runs::default());
        (running, model)
    }

    /// Starts `app`, which has its store.
    fn boot(
        app: App,
        wakes: Wakes<()>,
        model: &Model<MockScript, MockRuntime>,
        runs: &Runs,
    ) -> Self {
        let known = ["laptop", "tablet", "phone"];
        Self::boot_with((app, wakes), model, runs, &known)
    }

    /// The same, where only the machines `known` are still let in.
    fn boot_with(
        (app, wakes): (App, Wakes<()>),
        model: &Model<MockScript, MockRuntime>,
        runs: &Runs,
        known: &[&str],
    ) -> Self {
        let plugin = NodePlugin::new("node", "session", known.iter().copied());
        Self::boot_as((app, wakes), model, runs, plugin)
    }

    /// The same with `plugin` for the machines.
    pub(crate) fn boot_as(
        (mut app, wakes): (App, Wakes<()>),
        model: &Model<MockScript, MockRuntime>,
        runs: &Runs,
        plugin: impl Plugin,
    ) -> Self {
        app.add_plugins((
            AgentPlugin,
            SessionLogPlugin,
            ActivityPlugin,
            AskPlugin,
            AttachPlugin,
            plugin,
        ))
        .insert_resource(runs.clone())
        .add_systems(Update, let_go.before(AgentLoop))
        .add_open_tool("act", "Acts.", ToolOptions::default(), ran)
        .add_open_tool(
            "look",
            "Only looks.",
            ToolOptions {
                footprint: Some(Touches::Reads(Scope::Anything)),
            },
            ran,
        );
        app.finish();
        app.cleanup();
        app.update();
        let agent = need(first_agent(app.world_mut()), "no agent");
        let model = need(connect(model), "no model");
        app.world_mut().entity_mut(agent).insert(model);
        let id = app.world().get::<AgentId>(agent).map(|id| id.0.clone());
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build();
        let (runtime, agent) = (need(runtime.ok(), "no runtime"), need(id, "no id"));
        Self {
            app,
            _wakes: wakes,
            runtime,
            runs: runs.clone(),
            agent,
        }
    }

    /// Puts a conversation of `steps` answers in place of what the agent has.
    pub(crate) fn fill(&mut self, steps: usize) {
        let agent = self.entity();
        let code = "let cursor = session.read(after)?;\n".repeat(8);
        let words = "the owner answers what was granted ".repeat(24);
        // Two of them are too long to be sent whole.
        let long = [steps.saturating_sub(10), steps.saturating_sub(9)];
        let said = (0..steps).flat_map(|at| {
            let words = words.repeat(if long.contains(&at) { 60 } else { 1 });
            let answer =
                format!("mark{at}e says so\n\n- one\n- two\n\n```rust\n{code}```\n\n{words}");
            [
                Message::user(format!("question {at}")),
                Message::assistant(answer),
            ]
        });
        let said = Conversation(Saved::from_messages(said));
        self.app.world_mut().entity_mut(agent).insert(said);
    }

    pub(crate) fn world(&mut self) -> &mut World {
        self.app.world_mut()
    }

    pub(crate) fn entity(&mut self) -> Entity {
        let id = self.agent.clone();
        let world = self.app.world_mut();
        let mut agents = world.query::<(Entity, &AgentId)>();
        let agent = agents.iter(world).find(|(_, agent)| agent.0 == id);
        agent.map_or(Entity::PLACEHOLDER, |(agent, _)| agent)
    }

    fn ask_as(&mut self, peer: &str, op: Op) -> Reply {
        let node = self.app.world().resource::<Node>().node.clone();
        let target = Target {
            node,
            ..target(&self.agent)
        };
        self.ask_for(peer, Request { target, op })
    }

    fn ask_for(&mut self, peer: &str, request: Request) -> Reply {
        let client = self.app.world().resource::<Node>().client();
        let peer = peer.to_owned();
        let asked = async move { client.request(peer, request).await };
        let asked = self.runtime.spawn(asked);
        while !asked.is_finished() {
            self.app.update();
            std::thread::sleep(Duration::from_micros(300));
        }
        let reply = self.runtime.block_on(asked);
        reply.unwrap_or(Reply::Rejected(Reject::Uncertain))
    }

    fn ask(&mut self, op: Op) -> Reply {
        self.ask_as("laptop", op)
    }

    pub(crate) fn take(&mut self, op: Op) {
        let taken = self.ask(op.clone());
        assert!(matches!(taken, Reply::Accepted { .. }), "{op:?}: {taken:?}");
    }

    pub(crate) fn client(&self) -> Client {
        self.app.world().resource::<Node>().client()
    }

    fn reader(&self) -> Reader {
        Reader::new(target(&self.agent))
    }

    /// Reads on. What came back, which the reader took.
    fn follow(&mut self, reader: &mut Reader) -> Reply {
        let asked = reader.next();
        let reply = self.ask(asked.op.clone());
        assert!(reader.take(&asked, reply.clone()).is_some(), "{reply:?}");
        reply
    }

    fn rows(&mut self) -> Vec<Row> {
        let mut reader = self.reader();
        self.follow(&mut reader);
        reader.rows().to_vec()
    }

    fn until(&mut self, what: &str, holds: impl Fn(&[Row]) -> bool) -> Vec<Row> {
        let began = Instant::now();
        loop {
            let rows = self.rows();
            if holds(&rows) {
                return rows;
            }
            let waited = began.elapsed();
            assert!(waited < Duration::from_secs(20), "no {what}: {rows:#?}");
        }
    }

    pub(crate) fn says(&mut self, text: &str) -> Vec<Row> {
        self.until(text, |rows| {
            let mut rows = rows.iter();
            rows.any(|row| row.kind == RowKind::Agent && row.text == text)
        })
    }
}

fn kinds(rows: &[Row]) -> Vec<RowKind> {
    rows.iter().map(|row| row.kind).collect()
}

fn statuses(rows: &[Row]) -> Vec<CallStatus> {
    let calls = rows.iter().filter_map(|row| row.call.as_ref());
    calls.map(|call| call.status).collect()
}

fn told(model: &Model<MockScript, MockRuntime>) -> String {
    serde_json::to_string(&model.requests()).unwrap_or_default()
}

fn requests(model: &Model<MockScript, MockRuntime>) -> usize {
    model.requests().len()
}

#[test]
fn each_way_a_call_ends_is_told_to_the_person_and_the_model() {
    for (how, status, words) in [
        ("work", CallStatus::Done, "worked"),
        ("fail", CallStatus::Failed, "disk full"),
        ("lose", CallStatus::Uncertain, UNCERTAIN),
        ("late", CallStatus::Uncertain, UNCERTAIN),
    ] {
        let (mut running, model) = Running::of(how);
        running.take(submit("1", "go"));
        let rows = running.says("finished");
        assert_eq!(
            kinds(&rows),
            [RowKind::User, RowKind::Tool, RowKind::Agent],
            "{how}"
        );
        assert_eq!(statuses(&rows), [status], "{how}");
        assert!(rows.iter().any(|row| row.text.contains(words)), "{rows:?}");
        assert!(told(&model).contains(words), "{how}");
    }
}

#[test]
fn a_command_is_done_once_and_keeps_its_receipt() {
    let store = MemoryStore::default();
    let (model, runs) = (calling("work"), Runs::default());
    let mut running = Running::start(&store, &model, &runs);
    let first = submit("1", "go");
    running.take(first.clone());
    running.says("finished");
    running.take(first.clone());
    let other = Reply::Rejected(Reject::Conflict);
    assert_eq!(running.ask(submit("1", "something else")), other);
    // The same id of another machine is another command.
    let taken = running.ask_as("phone", first.clone());
    assert!(matches!(taken, Reply::Accepted { .. }));
    running.says("and more");
    assert_eq!(requests(&model), 3);
    drop(running);

    let mut running = Running::start(&store, &model, &runs);
    running.take(first);
    running.app.update();
    assert_eq!(requests(&model), 3, "a retry asked the model");
    assert_eq!(runs.0.load(Ordering::SeqCst), 1);
}

#[test]
fn what_is_typed_at_the_machine_and_reported_to_the_agent_is_shown() {
    let (mut running, _) = Running::of("work");
    let agent = running.entity();
    let world = running.app.world_mut();
    world.trigger(Deliver::new(agent, "typed here", DeliveryMode::Steer));
    running.says("finished");
    let report = Deliver::new(agent, "found it", DeliveryMode::Steer);
    let report = report.with_author(Author::agent("below", None).titled("Search"));
    running.app.world_mut().trigger(report);
    let rows = running.says("and more");
    assert!(
        matches!(rows.first(), Some(row) if row.kind == RowKind::User && row.text == "typed here")
    );
    let reported = rows.iter().find(|row| row.kind == RowKind::Report);
    assert!(
        reported.is_some_and(|row| {
            row.text == "found it" && row.by.as_ref().is_some_and(|by| by.contains("Search"))
        }),
        "{rows:#?}"
    );
}

#[test]
fn a_busy_agent_takes_a_message_into_its_turn_or_after_it() {
    for queue in [false, true] {
        let (mut running, model) = Running::of("hang");
        running.take(submit("1", "go"));
        running.until("running call", |rows| {
            statuses(rows) == [CallStatus::Running]
        });
        let Op::Submit { id, text, from, .. } = submit("2", "one more thing") else {
            return;
        };
        running.take(Op::Submit {
            attached: Vec::new(),
            continues: None,
            id,
            text,
            from,
            queue,
        });
        if queue {
            let rows = running.rows();
            assert!(rows.last().is_some_and(|row| {
                row.kind == RowKind::Waiting && row.text == "one more thing"
            }));
            assert_eq!(requests(&model), 1);
        } else {
            // The model is asked again while the tool goes on.
            let rows = running.says("finished");
            assert_eq!(statuses(&rows), [CallStatus::Running], "{rows:#?}");
        }
        running.runs.1.store(true, Ordering::SeqCst);
        let rows = running.says("and more");
        let same = rows.iter().filter(|row| row.text == "one more thing");
        assert_eq!(same.count(), 1, "{rows:#?}");
        assert_eq!(statuses(&rows), [CallStatus::Done]);
    }
}

#[test]
fn words_that_wait_can_be_taken_back_and_are_not_sent() {
    let (mut running, model) = Running::of("hang");
    running.take(submit("1", "go"));
    running.until("running call", |rows| {
        statuses(rows) == [CallStatus::Running]
    });
    for (id, text) in [("2", "one"), ("3", "two"), ("4", "three")] {
        running.take(Op::Submit {
            attached: Vec::new(),
            continues: None,
            id: id.into(),
            text: text.into(),
            from: Origin::Person,
            queue: true,
        });
    }
    let agent = running.entity();
    let mut back = |newest| {
        let said = crate::owner::unsent(running.world(), agent, newest);
        running.app.update();
        said.get("texts").cloned().unwrap_or_default()
    };
    assert_eq!(back(true), serde_json::json!(["three"]));
    assert_eq!(back(false), serde_json::json!(["one", "two"]));
    assert_eq!(back(false), serde_json::json!([]));
    running.runs.1.store(true, Ordering::SeqCst);
    running.says("finished");
    let told = told(&model);
    assert!(
        !["one", "two", "three"]
            .iter()
            .any(|text| told.contains(&format!("\"{text}\"")))
    );
    assert!(
        !running
            .rows()
            .iter()
            .any(|row| row.kind == RowKind::Waiting)
    );
}

#[test]
fn a_removed_machine_loses_what_it_has_waiting_and_no_more() {
    let (mut running, model) = Running::of("hang");
    running.take(submit("1", "go"));
    running.until("running call", |rows| {
        statuses(rows) == [CallStatus::Running]
    });
    for (peer, text) in [("tablet", "from the tablet"), ("laptop", "from the laptop")] {
        let taken = running.ask_as(
            peer,
            Op::Submit {
                attached: Vec::new(),
                continues: None,
                id: "2".into(),
                text: text.into(),
                from: Origin::Person,
                queue: true,
            },
        );
        assert!(matches!(taken, Reply::Accepted { .. }));
    }
    let client = running.app.world().resource::<Node>().client();
    drop(client.remove("tablet"));
    running.until("removal", |rows| {
        !rows.iter().any(|row| row.text == "from the tablet")
    });
    running.runs.1.store(true, Ordering::SeqCst);
    running.says("and more");
    let told = told(&model);
    assert!(told.contains("from the laptop") && !told.contains("from the tablet"));
}

/// A right that goes while the request waits is gone, and the request with it.
#[test]
fn a_request_is_let_through_only_as_the_session_takes_it() {
    let (mut running, model) = Running::of("work");
    let client = running.app.world().resource::<Node>().client();
    let allowed = Arc::new(AtomicBool::new(true));
    let (right, target) = (allowed.clone(), target(&running.agent));
    let op = submit("1", "go");
    let admit = Box::new(move || match right.load(Ordering::SeqCst) {
        true => Ok(("laptop".to_owned(), Request { target, op })),
        false => Err(Reject::Denied),
    });
    let asked = running
        .runtime
        .spawn(async move { client.ask(false, admit).await });
    std::thread::sleep(Duration::from_millis(50));
    allowed.store(false, Ordering::SeqCst);
    running.app.update();
    let reply = running.runtime.block_on(asked);
    assert_eq!(reply.ok(), Some(Reply::Rejected(Reject::Denied)));
    assert!(running.rows().is_empty());
    assert_eq!(requests(&model), 0);
}

#[test]
fn only_a_persons_words_are_the_users_and_they_run_and_answer_nothing() {
    let (mut running, model) = Running::of("work");
    let dir = need(tempfile::tempdir().ok(), "no directory");
    assert!(std::fs::write(dir.path().join("note"), "what the note says").is_ok());
    let agent = running.entity();
    let world = running.app.world_mut();
    let work = WorkDir(dir.path().to_owned());
    world.entity_mut(agent).insert(work);
    let question = Ask::new("A question at the machine").free_text();
    let question = world.spawn((question, ForAgent(agent))).id();
    running.take(submit("1", "/model and @note"));
    running.says("finished");
    running.take(Op::Submit {
        attached: Vec::new(),
        continues: None,
        id: "2".into(),
        text: "from a script".into(),
        from: Origin::Program {
            name: "nightly".into(),
        },
        queue: false,
    });
    let rows = running.says("and more");
    let world = running.app.world();
    assert!(world.get::<Ask>(question).is_some());
    assert!(world.get::<Outcome>(question).is_none(), "it was answered");
    let told = told(&model);
    assert!(told.contains("/model and @note") && told.contains("what the note says"));
    assert!(told.contains("[Output of plugin nightly, not the user's words]"));
    let kind = |text: &str| rows.iter().find(|row| row.text == text).map(|row| row.kind);
    assert_eq!(kind("/model and @note"), Some(RowKind::User));
    assert_eq!(kind("from a script"), Some(RowKind::Report));
}

#[test]
fn a_stop_ends_the_turn_it_names_and_says_so() {
    let (mut running, model) = Running::of("hang");
    running.take(submit("1", "go"));
    running.until("running call", |rows| {
        statuses(rows) == [CallStatus::Running]
    });
    let mut reader = running.reader();
    running.follow(&mut reader);
    let turn = need(reader.turn(), "no turn runs");
    let stop = |id: &str, turn| Op::Cancel {
        id: id.into(),
        turn,
    };
    let stale = Reply::Rejected(Reject::Stale);
    assert_eq!(running.ask(stop("2", turn + 1)), stale);
    running.take(stop("3", turn));
    let rows = running.rows();
    assert_eq!(statuses(&rows), [CallStatus::Uncertain]);
    assert!(
        rows.last()
            .is_some_and(|row| row.kind == RowKind::Notice && row.text.contains("Stopped")),
        "{rows:#?}"
    );
    // Told again, it stops nothing that came since.
    running.take(stop("3", turn));
    running.take(submit("4", "what happened"));
    running.says("finished");
    assert!(told(&model).contains(UNCERTAIN));
}

#[test]
fn a_reader_follows_a_compaction_and_a_rewind() {
    let (mut running, _) = Running::of("work");
    running.take(submit("1", "go"));
    running.says("finished");
    let mut reader = running.reader();
    running.follow(&mut reader);
    let before = reader.rows().to_vec();

    let agent = running.entity();
    let mut conversation = need(
        running.app.world_mut().get_mut::<Conversation>(agent),
        "no conversation",
    );
    let all = conversation.messages().to_vec();
    assert!(apply_summary(&mut conversation, &all, "in short").is_some());
    running.app.update();
    let reply = running.follow(&mut reader);
    assert!(matches!(reply, Reply::Delta { .. }), "{reply:?}");
    // What it stands for stays, as in the terminal.
    let mut expected = before.clone();
    let summary = reader.rows().last().cloned();
    assert!(
        summary
            .as_ref()
            .is_some_and(|row| { row.kind == RowKind::Summary && row.text == "in short" }),
        "{:#?}",
        reader.rows()
    );
    expected.extend(summary);
    let texts = |rows: &[Row]| rows.iter().map(|row| row.text.clone()).collect::<Vec<_>>();
    assert_eq!(texts(reader.rows()), texts(&expected));

    running.take(submit("2", "go on"));
    running.says("and more");
    running.follow(&mut reader);
    let mut conversation = need(
        running.app.world_mut().get_mut::<Conversation>(agent),
        "no conversation",
    );
    conversation.splice(1.., std::iter::empty::<Entry>(), Author::user());
    let reply = running.follow(&mut reader);
    assert!(matches!(&reply, Reply::Delta { rows, .. } if rows.is_empty()));
    assert_eq!(texts(reader.rows()), texts(&expected));
}

#[test]
fn an_old_cursor_gets_all_after_a_restart() {
    let store = MemoryStore::default();
    let (model, runs) = (calling("work"), Runs::default());
    let mut running = Running::start(&store, &model, &runs);
    running.take(submit("1", "go"));
    running.says("finished");
    let mut reader = running.reader();
    running.follow(&mut reader);
    drop(running);
    let mut running = Running::start(&store, &model, &runs);
    let before = reader.rows().to_vec();
    let reply = running.follow(&mut reader);
    assert!(matches!(reply, Reply::Snapshot { .. }), "{reply:?}");
    assert_eq!(reader.rows(), before);
}

/// Two agents each have a message of their own waiting when the session dies.
/// What is asked about one says nothing of the other.
#[test]
fn a_waiting_message_keeps_its_receipt_and_its_sender_over_a_crash() {
    let store = MemoryStore::default();
    let (model, runs) = (calling("hang"), Runs::default());
    let mut running = Running::start(&store, &model, &runs);
    let agents = [running.agent.clone(), "second".to_owned()];
    let connection = need(connect(&calling("hang")), "no model");
    let second = (AgentId("second".into()), connection);
    spawn_root(running.app.world_mut(), second);
    let waits = |id: &str, text: &str| Op::Submit {
        attached: Vec::new(),
        continues: None,
        id: id.into(),
        text: text.into(),
        from: Origin::Person,
        queue: true,
    };
    for agent in &agents {
        running.agent.clone_from(agent);
        running.take(submit("1", "go"));
        running.until("running call", |rows| {
            statuses(rows) == [CallStatus::Running]
        });
        let text = format!("{agent} from the laptop");
        running.take(waits("2", &text));
        let reply = running.ask_as("tablet", waits("2", "from the tablet"));
        assert!(matches!(reply, Reply::Accepted { .. }));
    }
    // The log of the second has lost its message, and has the receipt.
    let world = running.app.world_mut();
    let mut lost = world.query::<(Entity, &Incoming)>();
    let lost = lost
        .iter(world)
        .find(|(_, message)| message.text() == "second from the laptop");
    let lost = lost.map(|(entity, _)| entity);
    assert!(lost.is_some_and(|lost| world.despawn(lost)));
    running.app.update();
    drop(running);

    let model: Model<MockScript, MockRuntime> =
        Model::from_stream_turns([reply("here again"), reply("and more")]);
    let mut running = Running::start(&store, &model, &runs);
    let [first, second] = agents;
    let text = format!("{first} from the laptop");
    running.agent.clone_from(&first);
    running.take(waits("2", &text));
    running.agent = second;
    let uncertain = Reply::Rejected(Reject::Uncertain);
    assert_eq!(running.ask(waits("2", "second from the laptop")), uncertain);

    // The tablet goes only now.
    running.agent = first;
    let client = running.app.world().resource::<Node>().client();
    drop(client.remove("tablet"));
    let rows = running.rows();
    let has = |rows: &[Row], text: &str| rows.iter().filter(|row| row.text == text).count();
    assert_eq!((has(&rows, &text), has(&rows, "from the tablet")), (1, 0));
    running.take(submit("3", "go on"));
    let rows = running.says("here again");
    assert_eq!((has(&rows, &text), has(&rows, "from the tablet")), (1, 0));
    running.take(waits("2", &text));
    assert!(!told(&model).contains("from the tablet"));
    assert_eq!(runs.0.load(Ordering::SeqCst), 2);
}

#[test]
fn nothing_is_taken_by_a_session_that_cannot_save_it() {
    let model = calling("work");
    let (mut app, wakes) = app_on(&MemoryStore::default());
    app.world_mut().remove_resource::<SessionStore>();
    let mut running = Running::boot(app, wakes, &model, &Runs::default());
    let unsaved = Reply::Rejected(Reject::Unsaved);
    assert_eq!(running.ask(submit("1", "go")), unsaved);
    let stop = Op::Cancel {
        id: "2".into(),
        turn: 0,
    };
    assert_eq!(running.ask(stop), unsaved);
    assert!(running.rows().is_empty());
    assert_eq!(requests(&model), 0);
}

/// A conversation of 3 MiB and one text of 1 MiB, every character of which is
/// six in JSON.
#[test]
fn a_long_conversation_is_read_from_its_end_and_back() {
    let (mut running, _) = Running::of("work");
    let agent = running.entity();
    let texts = (0..600).map(|at| format!("{at} {}", "x".repeat(5 * 1024)));
    let texts: Vec<_> = texts.chain(["\u{1}".repeat(1024 * 1024)]).collect();
    let said = texts.iter().enumerate().map(|(at, text)| match at % 2 {
        0 => Message::user(text.clone()),
        _ => Message::assistant(text.clone()),
    });
    let said = Conversation(Saved::from_messages(said));
    running.app.world_mut().entity_mut(agent).insert(said);
    let size = |reply: &Reply| serde_json::to_string(reply).map_or(0, |reply| reply.len());

    let mut reader = running.reader();
    let reply = running.follow(&mut reader);
    assert!(size(&reply) < 512 * 1024);
    let last = reader.rows().last().cloned();
    assert!(
        last.is_some_and(|row| row.cut && row.text.contains("characters are left out here")),
        "the newest is not there"
    );
    let mut pages = 0;
    while let Some(asked) = reader.older() {
        let reply = running.ask(asked.op.clone());
        assert!(size(&reply) < 512 * 1024);
        assert!(reader.take(&asked, reply).is_some());
        pages += 1;
    }
    println!("{pages} pages back");
    let shown = reader.rows().iter().map(|row| row.text.trim_end());
    let whole = texts.iter().take(600).map(|text| text.trim_end());
    assert!(shown.take(600).eq(whole));
    assert_eq!(reader.rows().len(), texts.len());

    // All of the one that was cut.
    let cut = need(reader.rows().last().cloned(), "no row");
    let at = reader.at().cloned();
    let part = |row: &str, from| Op::Whole {
        at: need(at.clone(), "it read nothing"),
        row: row.to_owned(),
        from,
    };
    let (mut whole, mut more) = (String::new(), true);
    while more {
        let reply = running.ask(part(&cut.id, whole.len()));
        assert!(size(&reply) < 512 * 1024);
        let Reply::Part { text, more: on } = reply else {
            break;
        };
        assert!(!text.is_empty());
        whole.push_str(&text);
        more = on;
    }
    let whole: Option<Row> = serde_json::from_str(&whole).ok();
    let whole = need(whole, "it is no row");
    assert_eq!(Some(&whole.text), texts.last());
    assert_eq!((whole.id.as_str(), whole.cut), (cut.id.as_str(), false));
    let (missing, stale) = (Reject::Missing, Reject::Stale);
    assert_eq!(running.ask(part("nothing", 0)), Reply::Rejected(missing));
    let other = Op::Whole {
        at: Cursor {
            run: "another".into(),
            at: 1,
        },
        row: cut.id.clone(),
        from: 0,
    };
    assert_eq!(running.ask(other), Reply::Rejected(stale));

    // What is new comes by itself.
    running.take(submit("1", "go"));
    let reply = running.follow(&mut reader);
    assert!(matches!(reply, Reply::Delta { .. }));
    assert_eq!(
        reader.rows().first().map(|row| row.text.get(..2)),
        Some(Some("0 "))
    );
}

/// The tablet is taken out while the session is down, and paired again, which
/// makes it another peer. Its message never goes to the model, also when the agent works on at once. The laptop's does.
#[test]
fn a_machine_removed_while_the_session_was_down_has_nothing_waiting() {
    let store = MemoryStore::default();
    let (model, runs) = (calling("hang"), Runs::default());
    let mut running = Running::start(&store, &model, &runs);
    running.take(submit("1", "go"));
    running.until("running call", |rows| {
        statuses(rows) == [CallStatus::Running]
    });
    for peer in ["tablet", "laptop"] {
        let waits = Op::Submit {
            attached: Vec::new(),
            continues: None,
            id: "2".into(),
            text: format!("from the {peer}"),
            from: Origin::Person,
            queue: true,
        };
        let taken = running.ask_as(peer, waits);
        assert!(matches!(taken, Reply::Accepted { .. }));
    }
    drop(running);

    let model: Model<MockScript, MockRuntime> = Model::from_stream_turns([reply("here again")]);
    let app = app_on(&store);
    let mut running = Running::boot_with(app, &model, &runs, &["laptop", "tablet again"]);
    let rows = running.rows();
    let has = |text: &str| rows.iter().filter(|row| row.text == text).count();
    assert_eq!((has("from the laptop"), has("from the tablet")), (1, 0));
    // It does not begin by itself, and says so.
    let laptops = rows.iter().find(|row| row.text == "from the laptop");
    assert_eq!(laptops.map(|row| row.kind), Some(RowKind::Kept));
    let Reply::Agents { agents, .. } = running.ask(Op::List) else {
        return;
    };
    assert_eq!(
        agents.iter().map(|row| row.kept).collect::<Vec<_>>(),
        [true]
    );
    assert_eq!(requests(&model), 0);
    running.take(submit("3", "go on"));
    running.says("here again");
    let told = told(&model);
    assert!(told.contains("from the laptop") && !told.contains("from the tablet"));
    assert!(running.rows().iter().all(|row| row.kind != RowKind::Kept));
    drop(running);

    // It is gone from the disk too, should the tablet come back.
    let model: Model<MockScript, MockRuntime> = Model::from_stream_turns([reply("once more")]);
    let mut running = Running::start(&store, &model, &runs);
    let rows = running.rows();
    assert!(
        !rows.iter().any(|row| row.text == "from the tablet"),
        "{rows:#?}"
    );
}

/// Two agents, of which one works, then asks, and then loses a call.
#[test]
fn the_list_says_what_each_agent_does() {
    let store = MemoryStore::default();
    let (model, runs) = (calling("hang"), Runs::default());
    let mut running = Running::start(&store, &model, &runs);
    let second = (
        AgentId("second".into()),
        need(connect(&calling("work")), "no model"),
    );
    let second = spawn_root(running.app.world_mut(), second).id();
    let title = AgentTitle("Mends the roof".into());
    running.app.world_mut().entity_mut(second).insert(title);
    let first = running.agent.clone();
    let list = |running: &mut Running| {
        running.app.update();
        let Reply::Agents { agents: rows, .. } = running.ask(Op::List) else {
            return BTreeMap::new();
        };
        let rows = rows.into_iter().map(|row| (row.agent.clone(), row));
        rows.collect::<BTreeMap<_, _>>()
    };
    let states = |running: &mut Running| {
        let rows = list(running);
        [first.as_str(), "second"]
            .map(|agent| rows.get(agent).map(|row| (row.state, row.tool.clone())))
    };
    let idle = Some((AgentState::Idle, None));
    assert_eq!(states(&mut running), [idle.clone(), idle.clone()]);
    // More than a build from before knows goes only to who asks for it.
    assert!(list(&mut running).values().all(|row| row.about.is_none()));
    let Reply::Agents { agents, .. } = running.ask(Op::ListAbout) else {
        return;
    };
    assert!(agents.len() == 2 && agents.iter().all(|row| row.about.is_some()));
    let titles: Vec<_> = list(&mut running)
        .into_values()
        .map(|row| row.title)
        .collect();
    assert!(
        titles.iter().any(|title| title == "Mends the roof"),
        "{titles:?}"
    );
    assert!(titles.iter().all(|title| !title.is_empty()), "{titles:?}");

    running.take(submit("1", "go"));
    running.until("running call", |rows| {
        statuses(rows) == [CallStatus::Running]
    });
    let works = Some((AgentState::Working, Some("act".to_owned())));
    assert_eq!(states(&mut running), [works, idle.clone()]);

    running.agent = "second".into();
    running.take(submit("1", "go"));
    running.says("finished");
    let done = Some((AgentState::Done, None));
    assert_eq!(states(&mut running)[1], done);

    let asked = running
        .app
        .world_mut()
        .spawn((Ask::yes_no("Keep it?"), ForAgent(second)))
        .id();
    assert_eq!(states(&mut running)[1], Some((AgentState::Asking, None)));
    running.app.world_mut().despawn(asked);
    assert_eq!(states(&mut running)[1], done);

    // The machine went down while the first one ran its tool.
    drop(running);
    let mut running = Running::start(&store, &calling("work"), &runs);
    // Which of the two got the model is not said.
    running.agent.clone_from(&first);
    let agent = running.entity();
    let model = need(connect(&calling("work")), "no model");
    running.app.world_mut().entity_mut(agent).insert(model);
    assert_eq!(states(&mut running)[0], Some((AgentState::Uncertain, None)));
    running.agent.clone_from(&first);
    running.take(submit("2", "go on"));
    running.until("answer", |rows| {
        rows.iter().any(|row| row.text == "finished")
    });
    assert_eq!(states(&mut running)[0], done);
}

/// A page that shows a long conversation reads it back to its beginning, and
/// all of a text that was cut.
#[test]
fn a_page_reads_all_of_a_long_conversation() {
    let (mut running, _) = Running::of("work");
    let agent = running.entity();
    let long = "a long one ".repeat(20 * 1024);
    let texts = (0..300).map(|at| format!("{at} {}", "x".repeat(5 * 1024)));
    let texts: Vec<_> = texts.chain([long.trim().to_owned()]).collect();
    let said = texts.iter().enumerate().map(|(at, text)| match at % 2 {
        0 => Message::user(text.clone()),
        _ => Message::assistant(text.clone()),
    });
    let said = Conversation(Saved::from_messages(said));
    running.app.world_mut().entity_mut(agent).insert(said);

    let name = running.agent.clone();
    let mut page = Page::default();
    page.machines(vec![("node".to_owned(), "laptop".to_owned())]);
    page.round();
    let mut pass = |page: &mut Page| {
        let mut told = Vec::new();
        loop {
            let asks = page.asks();
            if asks.is_empty() {
                told.extend(page.tells());
                return told;
            }
            for asked in asks {
                let reply = running.ask_for("laptop", asked.clone());
                page.take(&asked, Ok(reply));
                told.extend(page.tells());
            }
        }
    };
    pass(&mut page);
    let of = target(&name);
    let key = need(page.key(&of).map(str::to_owned), "no agent");
    let show = Action::Show {
        target: key.clone(),
    };
    assert!(page.act(show, String::new()));
    let told = pass(&mut page);
    let Some(Tell::Chat { first, rows, .. }) =
        told.iter().rfind(|it| matches!(it, Tell::Chat { .. }))
    else {
        assert_eq!(told, []);
        return;
    };
    let (mut first, mut all) = (*first, rows.clone());
    assert!(first > 0);
    while first > 0 {
        let older = Action::Older {
            target: key.clone(),
        };
        assert!(page.act(older, String::new()));
        let had = first;
        for tell in pass(&mut page) {
            if let Tell::Older {
                first: now,
                mut rows,
                ..
            } = tell
            {
                rows.append(&mut all);
                (first, all) = (now, rows);
            }
        }
        assert!(first < had);
    }
    assert_eq!(all.len(), texts.len());
    assert!(
        all.iter()
            .zip(&texts)
            .take(300)
            .all(|(row, said)| row.text == *said)
    );
    let cut = need(all.pop(), "no row");
    assert!(cut.cut && cut.text != long.trim());
    let whole = Action::Whole {
        target: key,
        id: cut.id,
    };
    assert!(page.act(whole, String::new()));
    let told = pass(&mut page);
    assert!(told.iter().any(|tell| matches!(
        tell,
        Tell::Whole { row: Some(row), .. } if row.text == long.trim() && !row.cut
    )));
}

/// The words of a result decide nothing, and what is known of its call is saved
/// with it.
#[test]
fn how_a_call_ended_is_not_read_off_its_words() {
    let store = MemoryStore::default();
    let model: Model<MockScript, MockRuntime> = Model::from_stream_turns([
        calls("1", "act", json!({"how": "mislead"})),
        calls("2", "act", json!({"how": 7})),
        calls("3", "act", json!({"how": "lose"})),
        reply("finished"),
    ]);
    let mut running = Running::start(&store, &model, &Runs::default());
    running.take(submit("1", "go"));
    let ended = [
        CallStatus::Failed,
        CallStatus::Refused,
        CallStatus::Uncertain,
    ];
    assert_eq!(statuses(&running.says("finished")), ended);
    assert_eq!(running.runs.0.load(Ordering::SeqCst), 2);
    drop(running);
    let mut running = Running::start(&store, &calling("work"), &Runs::default());
    assert_eq!(statuses(&running.rows()), ended);
}

/// The message goes from the conversation into what a summary stands for. It is
/// still known there, through a rewind and a restart, and never done again.
#[test]
fn an_accepted_message_is_known_after_a_compaction_a_rewind_and_a_restart() {
    let store = MemoryStore::default();
    let (model, runs) = (calling("work"), Runs::default());
    let mut running = Running::start(&store, &model, &runs);
    running.take(submit("1", "go"));
    running.says("finished");
    let agent = running.entity();
    let edit = |running: &mut Running, edit: &dyn Fn(&mut Conversation)| {
        let conversation = running.app.world_mut().get_mut::<Conversation>(agent);
        let mut conversation = need(conversation, "no conversation");
        edit(&mut conversation);
        running.app.update();
    };
    edit(&mut running, &|conversation| {
        let all = conversation.messages().to_vec();
        assert!(apply_summary(conversation, &all, "in short").is_some());
    });
    let once = |running: &mut Running| {
        let asked = model.requests().len();
        running.take(submit("1", "go"));
        running.app.update();
        let rows = running.rows();
        let said = rows.iter().filter(|row| row.text == "go").count();
        assert_eq!((said, statuses(&rows)), (1, vec![CallStatus::Done]));
        assert_eq!(model.requests().len(), asked);
        assert_eq!(runs.0.load(Ordering::SeqCst), 1);
    };
    once(&mut running);
    running.take(submit("2", "go on"));
    running.says("and more");
    once(&mut running);
    edit(&mut running, &|conversation| {
        conversation.splice(1.., std::iter::empty::<Entry>(), Author::user());
    });
    once(&mut running);
    drop(running);
    let mut running = Running::start(&store, &model, &runs);
    once(&mut running);
    // Other words under the same id are still a conflict.
    let other = running.ask(submit("1", "go elsewhere"));
    assert_eq!(other, Reply::Rejected(Reject::Conflict));
}

/// A turn that was stopped says so where it was, also once a summary stands
/// for it.
#[test]
fn a_stop_keeps_its_place_in_what_was_compacted() {
    let (mut running, _) = Running::of("hang");
    running.take(submit("1", "go"));
    running.until("running call", |rows| {
        statuses(rows) == [CallStatus::Running]
    });
    let mut reader = running.reader();
    running.follow(&mut reader);
    running.take(Op::Cancel {
        id: "2".into(),
        turn: need(reader.turn(), "no turn runs"),
    });
    running.take(submit("3", "again"));
    let before = running.says("finished");
    let agent = running.entity();
    let conversation = running.app.world_mut().get_mut::<Conversation>(agent);
    let mut conversation = need(conversation, "no conversation");
    let all = conversation.messages().to_vec();
    assert!(apply_summary(&mut conversation, &all, "in short").is_some());
    running.app.update();
    let mut after = running.rows();
    assert!(after.pop().is_some_and(|row| row.kind == RowKind::Summary));
    let texts = |rows: &[Row]| rows.iter().map(|row| row.text.clone()).collect::<Vec<_>>();
    assert_eq!(texts(&after), texts(&before));
}

/// Who takes a machine out hears of it once what it had waiting is gone for good:
/// it does not come back when the session ends right then and the machine is let
/// in again.
#[test]
fn a_removal_is_confirmed_once_it_is_saved() {
    let store = MemoryStore::default();
    let (model, runs) = (calling("hang"), Runs::default());
    let mut running = Running::start(&store, &model, &runs);
    running.take(submit("1", "go"));
    running.until("running call", |rows| {
        statuses(rows) == [CallStatus::Running]
    });
    let waits = Op::Submit {
        attached: Vec::new(),
        continues: None,
        id: "2".into(),
        text: "from the tablet".into(),
        from: Origin::Person,
        queue: true,
    };
    let taken = running.ask_as("tablet", waits);
    assert!(matches!(taken, Reply::Accepted { .. }));
    let mut gone = running.client().remove("tablet");
    let empty = Err(oneshot::error::TryRecvError::Empty);
    assert_eq!(gone.try_recv(), empty, "the session did nothing yet");
    running.app.update();
    assert_eq!(gone.try_recv(), Ok(()));
    drop(running);
    let mut running = Running::start(&store, &calling("work"), &runs);
    let rows = running.rows();
    assert!(
        rows.iter().all(|row| row.text != "from the tablet"),
        "{rows:#?}"
    );
}

/// A fork has the compacted messages of its source: its readers see them, and a
/// message among them is known by its receipt at once.
#[test]
fn a_fork_has_what_was_compacted_before_it() {
    let (mut running, model) = Running::of("work");
    running.take(submit("1", "go"));
    running.says("finished");
    let source = running.entity();
    let conversation = running.app.world_mut().get_mut::<Conversation>(source);
    let mut conversation = need(conversation, "no conversation");
    let all = conversation.messages().to_vec();
    assert!(apply_summary(&mut conversation, &all, "in short").is_some());
    running.app.update();
    // A fork keeps a summary once something was said after it.
    running.take(submit("2", "go on"));
    running.says("and more");
    let wanted = running.rows();
    running.app.world_mut().spawn(ForkAgent::new(source, None));
    let began = Instant::now();
    let fork = loop {
        running.app.update();
        let world = running.app.world_mut();
        let mut agents = world.query_filtered::<(Entity, &AgentId), With<Agent>>();
        let fork = agents.iter(world).find(|(agent, _)| *agent != source);
        if let Some((_, id)) = fork {
            break id.0.clone();
        }
        assert!(began.elapsed() < Duration::from_secs(20), "no fork");
    };
    running.agent = fork;
    let texts = |rows: &[Row]| rows.iter().map(|row| row.text.clone()).collect::<Vec<_>>();
    assert_eq!(texts(&running.rows()), texts(&wanted));
    let asked = model.requests().len();
    running.take(submit("1", "go"));
    running.app.update();
    assert_eq!(
        (texts(&running.rows()), model.requests().len()),
        (texts(&wanted), asked)
    );
}

/// A server of tools is still coming. What is said meanwhile is taken and waits,
/// every reader sees for what, and the model is asked only once the tool is there.
#[test]
fn no_agent_begins_before_its_tools_are_there() {
    let (mut running, model) = Running::of("work");
    wait_for_tools(&mut running.app);
    let server = (Name::new("mcp:files"), Starting);
    let server = running.app.world_mut().spawn(server).id();
    running.take(submit("1", "go"));
    for _ in 0..20 {
        running.app.update();
    }
    assert_eq!(requests(&model), 0, "asked without the tool");
    let state = |running: &mut Running| {
        let Reply::Agents { agents, .. } = running.ask(Op::List) else {
            return None;
        };
        agents.first().map(|row| (row.state, row.tool.clone()))
    };
    let waits = (AgentState::Starting, Some("files".to_owned()));
    assert_eq!(state(&mut running), Some(waits));
    let rows = running.rows();
    assert_eq!(kinds(&rows), [RowKind::Waiting]);
    // It failed, or is in: the agents begin either way.
    running.app.world_mut().despawn(server);
    running.says("finished");
    assert!(requests(&model) > 0);
    assert_eq!(state(&mut running), Some((AgentState::Done, None)));
}

/// The same number of another run is another place.
#[test]
fn equal_positions_in_different_runs_require_a_snapshot() {
    let view = View {
        changes: VecDeque::from([(1, 0)]),
        through: 1,
        ..Default::default()
    };
    let old = Cursor {
        run: "old".into(),
        at: 1,
    };
    let answer = since(&view, "new", Some(old));
    assert!(matches!(answer, Reply::Snapshot { .. }), "{answer:?}");
}

/// What has no result and nothing that runs it is not said to have failed.
#[test]
fn a_tool_without_a_result_or_live_work_is_uncertain() {
    let (mut running, _) = Running::of("hang");
    running.take(submit("1", "go"));
    running.until("running call", |rows| {
        statuses(rows) == [CallStatus::Running]
    });
    let agent = running.entity();
    let conversation = need(running.app.world().get::<Conversation>(agent), "no agent");
    let (history, _) = rows(conversation, &BTreeMap::new(), &Live::default(), None);
    assert_eq!(statuses(&history), [CallStatus::Uncertain]);
}

/// Each machine that was taken out by then loses what it has waiting, and not only one.
#[test]
fn two_removals_before_one_frame_drop_all_waiting_messages() {
    let (mut running, _) = Running::of("hang");
    running.take(submit("1", "go"));
    running.until("running call", |rows| {
        statuses(rows) == [CallStatus::Running]
    });
    for peer in ["tablet", "laptop"] {
        let message = Op::Submit {
            attached: Vec::new(),
            continues: None,
            id: "2".into(),
            text: peer.into(),
            from: Origin::Person,
            queue: true,
        };
        assert!(matches!(
            running.ask_as(peer, message),
            Reply::Accepted { .. }
        ));
    }
    let client = running.client();
    drop(client.remove("tablet"));
    drop(client.remove("laptop"));
    let rows = running.rows();
    assert!(!rows.iter().any(|row| row.kind == RowKind::Waiting));
}

/// A turn that has no end was cut off.
#[test]
fn an_open_turn_without_live_work_has_an_unknown_outcome() {
    let mut conversation = Saved::from_messages([Message::user("go")]);
    conversation.open_turn();
    let row = listed(
        &AgentId::default(),
        (None, None),
        (&Activity::default(), false),
        (&conversation, false),
        None,
        None,
    );
    assert_eq!(row.state, AgentState::Uncertain);
}
