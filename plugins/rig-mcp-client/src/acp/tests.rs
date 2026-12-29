//! The tests run this test binary again as the agent: `rig acp` and each of
//! its session processes, with scripted models ([`agent`]); a typed ACP
//! client drives it ([`Driven`]). The lines libtest prints on stdout are not
//! ACP, and both the router and the client skip them.

#![allow(clippy::disallowed_methods, reason = "test fixtures")]

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use agent_client_protocol::schema::{ProtocolVersion, v1 as acp};
use agent_client_protocol::{Agent, Client, ConnectionTo};
use rig_basics::approval::{ApprovalPlugin, ApprovalSystems, NeedsApproval};
use rig_core::Model;
use rig_core::catalog::{Catalog, ModelStatus, SignIn, Transport};
use rig_core::operation::Completion;
use rig_core::providers::registry::ConnectError;
use rig_core::serve::ErasedHandler;
use rig_core::serve::adapters::ModelAdapter;
use rig_core::test_utils::{MockRuntime, MockScript, MockStreamEvent};
use rig_harness::clock::WakeAt;
use rig_harness::harness_protocol::Invocation;
use rig_harness::host::pipes::Writer;
use rig_harness::prelude::*;
use rig_harness::rig_core::catalog::ModelSpec;
use rig_harness::rig_core::providers::registry::ProviderId;
use rig_harness_test_support::{calls, reply, scripted_models};
use serde_json::{Value, json};

use super::AcpPlugin;
use super::router::{SessionCommand, lines};

mod flows;
#[cfg(target_os = "linux")]
mod lifecycle;

#[test]
fn acp_adds_only_the_mcp_core() {
    let mut app = App::new();
    app.insert_resource(Settings::from_toml(""));
    rig_harness::load::<AcpPlugin>(&mut app, "rig-mcp-client", "");
    assert!(app.is_plugin_added::<AcpPlugin>());
    assert!(app.is_plugin_added::<crate::mcp::McpCorePlugin>());
    assert!(!app.is_plugin_added::<crate::mcp::McpPlugin>());
    assert!(!app.is_plugin_added::<crate::approval::McpApprovalPlugin>());
}

/// A model the test agent's catalog has and no key reaches.
const UNREACHABLE: &str = "acp-unreachable/model";

/// Set in the environment of the agent this test binary runs as.
const AGENT: &str = "RIG_ACP_TEST_AGENT";

/// When set, the line limit of the router and its sessions, in bytes.
const LINE_LIMIT_BYTES: &str = "RIG_ACP_TEST_LINE_LIMIT";

/// When set, the router's close grace period, in milliseconds.
const GRACE_MS: &str = "RIG_ACP_TEST_GRACE_MS";

/// Set in the environment of the MCP server this test binary runs as.
const STUB: &str = "RIG_ACP_TEST_MCP";

/// When set, the MCP server stays once its stdin closed, as a server that
/// ignores the end of its input does.
const STAYS: &str = "RIG_ACP_TEST_MCP_STAYS";

/// Set for the MCP stub to answer `initialize` only after this many
/// milliseconds.
const SLOW: &str = "RIG_ACP_TEST_MCP_SLOW";

/// When set, the agent's catalog has [`HELD`], which a sign-in serves once
/// it checked the account for [`HOLD`] after the process started.
const HELD_SIGN_IN: &str = "RIG_ACP_TEST_HELD";

/// The model the held sign-in serves.
const HELD: &str = "acp-held/model";

/// How long the held sign-in checks the account.
const HOLD: Duration = Duration::from_secs(2);

/// A sign-in that serves [`HELD`] on `model`, checking until `until`.
struct HeldSignIn {
    until: Instant,
    model: Model<MockScript, MockRuntime>,
}

impl SignIn for HeldSignIn {
    fn handler(
        &self,
        spec: &ModelSpec,
        _: &Transport,
    ) -> Option<Result<ErasedHandler, ConnectError>> {
        let adapter = ModelAdapter::<Completion>::new(spec.reference(), self.model.clone());
        (spec.reference() == HELD).then(|| Ok(ErasedHandler::new(adapter)))
    }

    fn plan(&self, spec: &ModelSpec) -> Option<&'static str> {
        (spec.reference() == HELD).then_some("Held")
    }

    fn offers(&self, _: &ModelSpec, _: &Transport) -> ModelStatus {
        match Instant::now() < self.until {
            true => ModelStatus::Checking,
            false => ModelStatus::Usable,
        }
    }
}

/// The arguments that run this binary's ignored test `name` alone.
fn libtest(name: &str) -> Vec<OsString> {
    let module = module_path!().split_once("::").map_or("", |(_, path)| path);
    [
        format!("{module}::{name}"),
        "--exact".to_owned(),
        "--ignored".to_owned(),
        "--nocapture".to_owned(),
        "--test-threads=1".to_owned(),
    ]
    .into_iter()
    .map(OsString::from)
    .collect()
}

/// This test binary as rig with ACP on, `rig acp` or, with
/// `acp-session` among its arguments, a session's process. Its models are
/// scripted, one per behaviour a test picks with the `model` option.
#[test]
#[ignore = "the agent the other tests start"]
fn agent() {
    if std::env::var_os(AGENT).is_none() {
        return;
    }
    // libtest left its line about this test open on stdout.
    println!();
    let session = std::env::args().any(|arg| arg == super::session::FRONT);
    let command = match session {
        true => super::session::FRONT,
        false => "acp",
    };
    let script = |turns: Vec<Vec<_>>| Model::from_stream_turns(turns);
    let replies = script((0..32).map(|_| reply("scripted reply")).collect());
    let read = script(vec![
        calls("r1", "read", json!({ "path": "fixture.txt" })),
        reply("read it"),
    ]);
    // The id `read`'s call has, as a provider may use an id again.
    let again = script(vec![
        calls("r1", "read", json!({ "path": "missing.txt" })),
        reply("not there"),
    ]);
    // The main agent hands the guarded read to a subagent on `test/sub`.
    let task = json!({
        "description": "Read the guarded file",
        "prompt": "Read guarded.txt.",
        "model": "test/sub",
    });
    let delegate = script(vec![
        calls("d1", "task", task),
        reply("delegated"),
        reply("noted"),
        reply("noted"),
    ]);
    let sub = script(vec![
        calls("g1", "read", json!({ "path": "guarded.txt" })),
        reply("read it for you"),
    ]);
    // As `delegate`, for a subagent `twice` answers.
    let task = json!({ "description": "Touch twice", "prompt": TWICE, "model": "test/reply" });
    let delegate_twice = script(vec![
        calls("d1", "task", task),
        reply("delegated"),
        reply("noted"),
    ]);
    // A provider that fails every call, retries included.
    let fail = script(
        (0..8)
            .map(|_| vec![MockStreamEvent::error("overloaded")])
            .collect(),
    );
    let guarded = script(vec![
        calls("g1", "read", json!({ "path": "guarded.txt" })),
        reply("guarded done"),
    ]);
    let wait = script(vec![
        calls("w1", "shell", json!({ "command": "sleep 120" })),
        reply("waited"),
    ]);
    // A `shell` call that ends at once.
    let quick = script(vec![
        calls("q1", "shell", json!({ "command": "true" })),
        reply("ran"),
    ]);
    let mcp = script(vec![
        calls("m1", "files__add", json!({ "a": 2, "b": 3 })),
        reply("added"),
    ]);
    // A call of an MCP tool that answers with two text parts.
    let pair = script(vec![calls("p1", "files__pair", json!({})), reply("paired")]);
    let mut models = scripted_models([
        ("test/reply", &replies),
        ("test/read", &read),
        ("test/again", &again),
        ("test/fail", &fail),
        ("test/delegate", &delegate),
        ("test/delegate-twice", &delegate_twice),
        ("test/sub", &sub),
        ("test/guarded", &guarded),
        ("test/wait", &wait),
        ("test/mcp", &mcp),
        ("test/shell", &quick),
        ("test/pair", &pair),
    ]);
    // A model of the catalog no key reaches.
    if let Ok(nowhere) = ProviderId::declare("acp-unreachable") {
        let spec = ModelSpec::new(nowhere, "model").with_tools(true);
        models.0.catalog_mut().insert(spec);
    }
    let held = std::env::var_os(HELD_SIGN_IN).is_some();
    if held && let Ok(vendor) = ProviderId::declare("acp-held") {
        let spec = ModelSpec::new(vendor, "model").with_tools(true);
        models.0.catalog_mut().insert(spec);
        // No key reaches it, so the sign-in serves it.
        models
            .0
            .provide(vendor, |_: &ModelSpec, _: &Catalog, _: &Transport| {
                Err(ConnectError::MissingKey {
                    vendor: "acp-held".to_owned(),
                    tried: Vec::new(),
                })
            });
        let until = Instant::now() + HOLD;
        let model = replies.clone();
        models.0.add_sign_in(HeldSignIn { until, model });
    }
    // `--tools`, which the router hands each session after `--`.
    let tools = std::env::args().filter_map(|arg| {
        let tools = arg.strip_prefix(&format!("--{}=", rig_harness::run::TOOLS))?;
        Some((rig_harness::run::TOOLS.to_owned(), Some(tools.to_owned())))
    });
    let invoked = Invocation {
        command: Some(command.to_owned()),
        flags: tools.collect(),
        ..Invocation::default()
    };
    let mut app = App::new();
    app.insert_resource(Invoked {
        args: invoked,
        terminal: false,
    })
    .add_plugins((HeadlessPlugins, RigHarnessPlugins))
    .insert_resource(models)
    .add_plugins((
        AcpPlugin,
        ApprovalPlugin,
        rig_basics::models::ModelsPlugin,
        rig_basics::models::defaults::DefaultsPlugin,
        rig_basics::sessions::SessionsPlugin,
        rig_basics::sessions::forks::ForksPlugin,
        rig_basics::coding_tools::ReadTool,
        rig_basics::coding_tools::ShellTool,
        (
            rig_basics::coding_tools::AttachPlugin,
            rig_basics::coding_tools::remote::RemoteHostsPlugin,
        ),
        rig_basics::BasicCommandsPlugin,
        rig_basics::compaction::CompactionPlugin,
        rig_basics::subagents::SubagentsPlugin,
        rig_basics::redact::RedactPlugin,
    ))
    .add_command("ask", "Ask a question", ask)
    .add_command("both", "Send two messages", both)
    .add_command("branch", "Fork an in-session branch", branch)
    .add_command("early", "Start a call early", early)
    .add_command("hold", "Wait until stopped", hold)
    .add_observer(asked)
    .add_observer(carry_on)
    .add_observer(release)
    .add_systems(
        AgentPass,
        (guard.before(ApprovalSystems), twice, in_place).in_set(Stage::Gate),
    )
    .add_systems(
        AgentPass,
        (
            stream_then_take_over
                .in_set(PrepareSystems::Edit)
                .before(PrepareSystems::Adapt),
            take_over.in_set(Stage::Arrive),
            give_text_in_review.in_set(ReviewSystems::Edit),
        ),
    );
    let limit = std::env::var(LINE_LIMIT_BYTES).ok();
    if let Some(limit) = limit.and_then(|limit| limit.parse().ok()) {
        app.insert_resource(super::LineLimit(limit));
    }
    let grace = std::env::var(GRACE_MS).ok();
    if let Some(ms) = grace.and_then(|ms| ms.parse().ok()) {
        app.insert_resource(super::router::Grace(Duration::from_millis(ms)));
    }
    if !session {
        let program = std::env::current_exe().unwrap_or_default();
        // What the router adds after them is no test's filter.
        let mut args = libtest("agent");
        args.push("--".into());
        app.insert_resource(SessionCommand { program, args });
    }
    // A frame once the held sign-in answers, as a real one wakes the loop.
    if held {
        let after = SystemTime::now() + HOLD + Duration::from_millis(200);
        app.world_mut().spawn(WakeAt(after));
    }
    let exit = rig_harness::run(app);
    std::process::exit(match exit {
        AppExit::Success => 0,
        AppExit::Error(code) => i32::from(code.get()),
    });
}

/// A question that is no tool's approval: `/ask` asks which of two.
#[derive(Component)]
struct Asked;

fn ask(In(args): In<CommandArgs>, mut commands: Commands) {
    let question = Ask::new("Which one?").choice("a", "A").choice("b", "B");
    commands.spawn((question, Asked, ForAgent(args.agent)));
}

/// `/both <text>`: sends "First.", which starts a turn, then `text`.
fn both(In(args): In<CommandArgs>, mut commands: Commands) {
    for text in ["First.", args.args.as_str()] {
        commands.trigger(Deliver::new(args.agent, text, DeliveryMode::Steer));
    }
}

/// `/branch`: forks an in-session branch agent and shows it.
fn branch(In(args): In<CommandArgs>, mut commands: Commands) {
    commands
        .spawn(rig_harness::rig_ecs::fork::ForkAgent::new(args.agent, None))
        .observe(
            |made: On<Add<rig_harness::rig_ecs::fork::ForkResult>>,
             results: Query<&rig_harness::rig_ecs::fork::ForkResult>,
             mut commands: Commands| {
                let Ok(rig_harness::rig_ecs::fork::ForkResult(Ok(target))) =
                    results.get(made.entity)
                else {
                    return;
                };
                let target = *target;
                commands.insert_resource(ShownAgent(Some(target)));
                commands.write_message(Notice::info(target, "Branched into a new agent."));
            },
        );
}

/// Carries on a turn the session restored, as a plugin may.
fn carry_on(restored: On<Add<Restored>>, turns: Query<(), With<TurnOf>>, mut commands: Commands) {
    if turns.contains(restored.entity) {
        commands.entity(restored.entity).try_insert(CarryOn);
    }
}

/// `/early <id>`: a call with the id `id` a plugin starts before the reply
/// that asks for it ended, as one that starts reads early does, withdrawn
/// at once.
fn early(In(args): In<CommandArgs>, mut commands: Commands) {
    let Ok(read) = rig_harness::rig_core::message::ToolName::new("read") else {
        return;
    };
    let function =
        rig_harness::rig_core::message::ToolFunction::new(read, json!({ "path": "fixture.txt" }));
    let call = rig_harness::rig_core::message::ToolCall::from_wire(args.args.trim(), function);
    let mut early = commands.spawn((
        ToolRequest { call },
        Effect::with_parent_id(None),
        ForAgent(args.agent),
    ));
    early.try_despawn();
}

/// Work that is no turn, as a sign-in waiting for its browser: `/hold`
/// waits until its agent is stopped.
#[derive(Component)]
struct Held(Entity);

fn hold(
    In(args): In<CommandArgs>,
    wake: Res<Wake>,
    root: Res<ProjectRoot>,
    mut commands: Commands,
) {
    let pool = bevy_tasks::IoTaskPool::get_or_init(bevy_tasks::TaskPool::default);
    let waiting = Running::spawn(pool, &wake, std::future::pending::<()>());
    commands.spawn((Held(args.agent), waiting));
    // Tells the test the work is there.
    std::fs::write(root.0.join("held"), "").ok();
}

/// Ends `/hold`'s work as a stop reaches its agent.
fn release(stop: On<StopReached>, held: Query<(Entity, &Held)>, mut commands: Commands) {
    for (work, Held(agent)) in &held {
        if *agent == stop.event_target() {
            commands.entity(work).despawn();
        }
    }
}

/// Says how `/ask`'s question ended.
fn asked(
    settled: On<Add<Settled>>,
    asks: Query<(&Outcome, &ForAgent), With<Asked>>,
    mut notices: MessageWriter<Notice>,
) {
    if let Ok((outcome, &ForAgent(agent))) = asks.get(settled.entity) {
        let text = match &outcome.0 {
            Ok(_) => format!(
                "answered: {:?}",
                Answer::of(outcome).map(|answer| answer.choices)
            ),
            Err(why) => format!("not answered: {why}"),
        };
        notices.write(Notice::info(agent, text));
    }
}

/// A call that reads `guarded.txt`, or runs [`GUARDED`], needs the user's
/// approval.
fn guard(calls: Query<(Entity, &ToolRequest), (ReadyToStart, ToolCalls)>, mut commands: Commands) {
    for (call, request) in &calls {
        let args = request.call.function.arguments_value();
        if args.get("path") == Some(&json!("guarded.txt"))
            || args.get("command") == Some(&json!(GUARDED))
        {
            let reason = NeedsApproval::add("test", "It reads the guarded file.");
            commands.entity(call).queue(reason);
        }
    }
}

/// What `test/delegate-twice` asks its subagent.
const TWICE: &str = "Run the guarded command twice.";

/// The command [`guard`] asks approval for.
const GUARDED: &str = "touch guarded.out";

/// Answers a model call asked [`TWICE`] with a reply that runs
/// [`GUARDED`] twice under one id, as a plugin's answer may: a live stream
/// renames a repeated id. Both change the same files, so the second waits
/// for the first to settle.
fn twice(mut calls: Query<(&ModelRequest, &mut Decision), (With<TurnCall>, ReadyToStart)>) {
    use rig_harness::rig_core::completion::message::{
        AssistantContent, Message, Origin, ToolCall, ToolFunction, ToolName, UserContent,
    };
    use rig_harness::rig_core::completion::{CompletionResponse, FinishReason, Usage};

    for (request, mut decision) in &mut calls {
        // Its first model call: no reply yet, and asked [`TWICE`].
        let history = request
            .history
            .iter()
            .flat_map(|history| history.messages());
        let history = history.map(|message| &**message);
        let asked = history.clone().any(|message| {
            matches!(message, Message::User { content } if content.iter().any(|part|
                matches!(part, UserContent::Text(text) if text.text.contains(TWICE))))
        });
        let mut replies = history.filter(|message| matches!(message, Message::Assistant(_)));
        let asked = asked && replies.next().is_none();
        let Ok(shell) = ToolName::new("shell") else {
            return;
        };
        if !asked {
            continue;
        }
        let run = ToolFunction::new(shell, json!({ "command": GUARDED }));
        let run = AssistantContent::ToolCall(ToolCall::from_wire("s9", run));
        let origin = Origin::new("test.api", "test", "model");
        let reply = CompletionResponse::new(
            vec![run.clone(), run],
            Usage::default(),
            origin,
            Value::Null,
        );
        let reply = reply.with_finish_reason(FinishReason::ToolCalls);
        let answer = rig_harness::rig_core::effect::Answered::Completion(Arc::new(reply));
        decision.decide(Decider::plugin("test"), Ok(answer));
    }
}

/// A prompt a plugin answers in place of the model.
const IN_PLACE: &str = "Answer this in place.";

/// Answers each model call of a prompt asked [`IN_PLACE`] with "hello in
/// place", as a plugin standing in for the model does: nothing streams.
fn in_place(mut calls: Query<(&ModelRequest, &mut Decision), (With<TurnCall>, ReadyToStart)>) {
    use rig_harness::rig_core::completion::message::{
        AssistantContent, Message, Origin, Text, UserContent,
    };
    use rig_harness::rig_core::completion::{CompletionResponse, Usage};

    for (request, mut decision) in &mut calls {
        let mut history = request
            .history
            .iter()
            .flat_map(|history| history.messages());
        let asked = history.any(|message| {
            matches!(&**message, Message::User { content } if content.iter().any(|part|
                matches!(part, UserContent::Text(text) if text.text.contains(IN_PLACE))))
        });
        if !asked {
            continue;
        }
        let text = AssistantContent::Text(Text::new("hello in place".to_owned()));
        let origin = Origin::new("test.api", "test", "model");
        let reply = CompletionResponse::new(vec![text], Usage::default(), origin, Value::Null);
        let answer = rig_harness::rig_core::effect::Answered::Completion(Arc::new(reply));
        decision.decide(Decider::plugin("test"), Ok(answer));
    }
}

/// Prompts whose model call streams only a text part's start, or only a
/// reasoning part, then stalls until a plugin answers it in place.
const OPEN_THEN_TAKEN: &str = "Open a part, then be taken over.";
const THINK_THEN_TAKEN: &str = "Think, then be taken over.";

/// A model that streams these events, then never finishes.
struct Stalls(Vec<StreamEvent>);

impl rig_harness::rig_core::serve::Serve for Stalls {
    fn descriptor(&self) -> rig_harness::rig_core::effect::HandlerDescriptor {
        rig_harness::rig_core::effect::HandlerDescriptor {
            key: rig_harness::rig_core::effect::HandlerKey::from("stalls"),
            family: rig_harness::rig_core::effect::FamilyDescriptor::Custom {
                kind: "test:stalls".into(),
            },
            layers: Vec::new(),
        }
    }

    async fn serve(
        &self,
        _: rig_harness::rig_core::effect::EffectKind,
        _: rig_harness::rig_core::serve::Dispatch,
    ) -> rig_harness::rig_core::serve::Reply {
        use futures::StreamExt;
        use rig_harness::rig_core::streaming::{Item, Relayed};

        let events = self.0.iter().cloned();
        let events = events.map(|event| Ok(Relayed::Item(Item::Event(event))));
        let stalls =
            futures::stream::iter(events.collect::<Vec<_>>()).chain(futures::stream::pending());
        rig_harness::rig_core::serve::Reply::Stream(Box::pin(stalls))
    }
}

/// Prompts whose model call streams a reasoning part, then ends with a
/// reply holding only it, or fails; a reviewer then gives it text.
const THINK_THEN_REVIEWED: &str = "Think, then be given text in review.";
const THINK_THEN_FAIL: &str = "Think, then fail and be taken over.";

/// A model that streams these events, then ends with a reply holding only
/// the reasoning "pondering", or fails.
struct Ends(Vec<StreamEvent>, bool);

impl rig_harness::rig_core::serve::Serve for Ends {
    fn descriptor(&self) -> rig_harness::rig_core::effect::HandlerDescriptor {
        rig_harness::rig_core::effect::HandlerDescriptor {
            key: rig_harness::rig_core::effect::HandlerKey::from("ends"),
            family: rig_harness::rig_core::effect::FamilyDescriptor::Custom {
                kind: "test:ends".into(),
            },
            layers: Vec::new(),
        }
    }

    async fn serve(
        &self,
        _: rig_harness::rig_core::effect::EffectKind,
        _: rig_harness::rig_core::serve::Dispatch,
    ) -> rig_harness::rig_core::serve::Reply {
        use rig_harness::rig_core::completion::message::{AssistantContent, Origin};
        use rig_harness::rig_core::completion::{CompletionResponse, Usage};
        use rig_harness::rig_core::error::{ErrorKind, ErrorReport};
        use rig_harness::rig_core::streaming::{Item, Relayed};

        let events = self.0.iter().cloned();
        let mut items: Vec<_> = events
            .map(|event| Ok(Relayed::Item(Item::Event(event))))
            .collect();
        items.push(match self.1 {
            true => {
                let thought = vec![AssistantContent::reasoning("pondering")];
                let origin = Origin::new("test.api", "test", "model");
                let reply = CompletionResponse::new(thought, Usage::default(), origin, Value::Null);
                Ok(Relayed::Done(Arc::new(reply)))
            }
            false => Err(ErrorReport::new(ErrorKind::Provider, "the stream broke")),
        });
        rig_harness::rig_core::serve::Reply::Stream(Box::pin(futures::stream::iter(items)))
    }
}

/// On a model call a reviewer gives text.
#[derive(Component)]
struct GivenTextInReview;

/// Gives each answered call [`stream_then_take_over`] marked the text
/// "REVIEW-REPLY added in place" when it has none, in Review: added to an
/// answer, or taking over a failure, as a reviewer does in place.
fn give_text_in_review(mut calls: Query<&mut Outcome, (With<GivenTextInReview>, ReadyToSettle)>) {
    use rig_harness::rig_core::completion::message::{AssistantContent, Origin};
    use rig_harness::rig_core::completion::{CompletionResponse, Usage};
    use rig_harness::rig_core::effect::Answered;

    for mut outcome in &mut calls {
        let mut choice = match &outcome.0 {
            Ok(Answered::Completion(reply)) => reply.choice.clone(),
            Err(_) => Vec::new(),
            Ok(_) => continue,
        };
        if choice
            .iter()
            .any(|content| matches!(content, AssistantContent::Text(_)))
        {
            continue;
        }
        choice.push(AssistantContent::text("REVIEW-REPLY added in place"));
        let origin = Origin::new("test.api", "test", "model");
        let reply = CompletionResponse::new(choice, Usage::default(), origin, Value::Null);
        outcome.0 = Ok(Answered::Completion(Arc::new(reply)));
    }
}

/// On a model call a plugin takes over once its stream began.
#[derive(Component)]
struct TakenOver;

/// Sends each model call of a prompt asked [`OPEN_THEN_TAKEN`] or
/// [`THINK_THEN_TAKEN`] to a model that streams no text and stalls.
fn stream_then_take_over(
    mut calls: Query<(Entity, &mut ModelRequest, &ForAgent), (With<TurnCall>, Added<Admitted>)>,
    agents: Query<&Connection>,
    mut commands: Commands,
) {
    use rig_harness::rig_core::completion::message::{AssistantContent, Message, UserContent};
    use rig_harness::rig_core::streaming::{Part, PartKind};

    for (call, mut request, &ForAgent(agent)) in &mut calls {
        let asked = |marker: &str| {
            let mut history = request
                .history
                .iter()
                .flat_map(|history| history.messages());
            history.any(|message| {
                matches!(&**message, Message::User { content } if content.iter().any(|part|
                    matches!(part, UserContent::Text(text) if text.text.contains(marker))))
            })
        };
        let part = Part::new(0);
        let streamed = if asked(OPEN_THEN_TAKEN) {
            vec![StreamEvent::Start {
                part,
                kind: PartKind::Text,
                name: None,
            }]
        } else if asked(THINK_THEN_TAKEN) {
            let reasoning = PartKind::Reasoning;
            vec![
                StreamEvent::Start {
                    part,
                    kind: reasoning,
                    name: None,
                },
                StreamEvent::Reasoning {
                    part,
                    text: "pondering".to_owned(),
                },
                StreamEvent::End {
                    part,
                    content: AssistantContent::reasoning("pondering"),
                },
            ]
        } else if asked(THINK_THEN_REVIEWED) || asked(THINK_THEN_FAIL) {
            let Ok(connection) = agents.get(agent) else {
                continue;
            };
            let thought = vec![
                StreamEvent::Start {
                    part,
                    kind: PartKind::Reasoning,
                    name: None,
                },
                StreamEvent::Reasoning {
                    part,
                    text: "pondering".to_owned(),
                },
                StreamEvent::End {
                    part,
                    content: AssistantContent::reasoning("pondering"),
                },
            ];
            let ends = Ends(thought, asked(THINK_THEN_REVIEWED));
            let handler = rig_harness::rig_core::serve::ErasedHandler::new(ends);
            request.connection = Some(Connection {
                spec: connection.spec.clone(),
                handler: rig_harness::rig_ecs::effects::Handler(handler),
            });
            commands.entity(call).try_insert(GivenTextInReview);
            continue;
        } else {
            continue;
        };
        let Ok(connection) = agents.get(agent) else {
            continue;
        };
        let handler = rig_harness::rig_core::serve::ErasedHandler::new(Stalls(streamed));
        request.connection = Some(Connection {
            spec: connection.spec.clone(),
            handler: rig_harness::rig_ecs::effects::Handler(handler),
        });
        commands.entity(call).try_insert(TakenOver);
    }
}

/// Answers each call [`stream_then_take_over`] sent, once its stream began,
/// with "hello in place", as a plugin taking a reply over does.
fn take_over(
    mut calls: Query<&mut Decision, (With<TakenOver>, With<StreamTiming>, Without<Outcome>)>,
) {
    use rig_harness::rig_core::completion::message::{AssistantContent, Origin, Text};
    use rig_harness::rig_core::completion::{CompletionResponse, Usage};

    for mut decision in &mut calls {
        let text = AssistantContent::Text(Text::new("hello in place".to_owned()));
        let origin = Origin::new("test.api", "test", "model");
        let reply = CompletionResponse::new(vec![text], Usage::default(), origin, Value::Null);
        let answer = rig_harness::rig_core::effect::Answered::Completion(Arc::new(reply));
        decision.decide(Decider::plugin("test"), Ok(answer));
    }
}

/// This test binary as an MCP server with the tool `add(a, b)`, answering
/// JSON-RPC lines on stdin.
#[test]
#[ignore = "the MCP server the other tests name"]
fn mcp_stub() {
    use std::io::{BufRead, Write};

    if std::env::var_os(STUB).is_none() {
        return;
    }
    let mut out = std::io::stdout();
    // libtest left its line about this test open.
    if writeln!(out).is_err() {
        return;
    }
    for line in std::io::stdin().lock().lines() {
        let Ok(request) = line.map(|line| serde_json::from_str::<Value>(&line)) else {
            return;
        };
        let Ok(request) = request else { continue };
        let Some(id) = request.get("id").cloned() else {
            continue;
        };
        let number = |key: &str| {
            let at = format!("/params/arguments/{key}");
            request
                .pointer(&at)
                .and_then(Value::as_f64)
                .unwrap_or_default()
        };
        let result = match request.get("method").and_then(Value::as_str) {
            Some("initialize") => {
                let slow = std::env::var(SLOW).ok().and_then(|ms| ms.parse().ok());
                std::thread::sleep(Duration::from_millis(slow.unwrap_or_default()));
                json!({
                "protocolVersion": request.pointer("/params/protocolVersion"),
                "capabilities": { "tools": {} },
                "serverInfo": { "name": "stub", "version": "0" },
                })
            }
            Some("tools/list") => json!({ "tools": [{
                "name": "add",
                "inputSchema": {
                    "type": "object",
                    "properties": { "a": { "type": "number" }, "b": { "type": "number" } },
                },
            }, {
                "name": "pair",
                "inputSchema": { "type": "object" },
            }]}),
            Some("tools/call") if request.pointer("/params/name") == Some(&json!("pair")) => {
                // A key too, which reaches neither path.
                json!({ "content": [
                    { "type": "text", "text": "first" },
                    { "type": "text", "text": "OPENAI_API_KEY=sk-proj-abcdefghijklmnop1234" },
                ]})
            }
            Some("tools/call") => {
                let sum = number("a") + number("b");
                json!({ "content": [{ "type": "text", "text": sum.to_string() }] })
            }
            _ => json!({}),
        };
        let answer = json!({ "jsonrpc": "2.0", "id": id, "result": result });
        if writeln!(out, "{answer}")
            .and_then(|()| out.flush())
            .is_err()
        {
            break;
        }
    }
    if std::env::var_os(STAYS).is_some() {
        std::thread::sleep(Duration::from_secs(120));
    }
}

/// The stub as a client declares it, with `env` added to its environment.
fn stub_with(name: &str, mut env: Vec<acp::EnvVariable>) -> acp::McpServer {
    let program = std::env::current_exe().unwrap_or_default();
    let args = libtest("mcp_stub")
        .into_iter()
        .map(|arg| arg.to_string_lossy().into_owned());
    env.push(acp::EnvVariable::new(STUB, "1"));
    let stdio = acp::McpServerStdio::new(name, program)
        .args(args.collect())
        .env(env);
    acp::McpServer::Stdio(stdio)
}

/// A scratch place for a test: `home` is its `RIG_HOME`, `project` the
/// client's directory, with a `fixture.txt` and a `guarded.txt`.
struct Place {
    root: PathBuf,
    home: PathBuf,
    project: PathBuf,
    /// The router's `--tools`, if any.
    tools: Option<String>,
    /// The line limit `rig acp` reads with, when not its own.
    limit: Option<usize>,
    /// Variables the router starts with besides its own.
    env: Vec<(String, String)>,
}

impl Place {
    fn new(name: &str) -> Self {
        let exe = std::env::current_exe().unwrap_or_default();
        let root = exe.with_file_name(format!("rig-acp-{}-{name}", std::process::id()));
        std::fs::remove_dir_all(&root).ok();
        let (home, project) = (root.join("home"), root.join("project"));
        for dir in [&home, &project] {
            std::fs::create_dir_all(dir).ok();
        }
        std::fs::write(project.join("fixture.txt"), "fixture text\n").ok();
        std::fs::write(project.join("guarded.txt"), "guarded text\n").ok();
        let project = std::fs::canonicalize(&project).unwrap_or(project);
        Self {
            root,
            home,
            project,
            tools: None,
            limit: None,
            env: Vec::new(),
        }
    }

    /// The same place, its router started with `--tools tools`.
    fn with_tools(mut self, tools: &str) -> Self {
        self.tools = Some(tools.to_owned());
        self
    }
}

impl Drop for Place {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.root).ok();
    }
}

/// How the client answers the agent's questions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Answering {
    Allow,
    Deny,
    /// Keeps the question, for the test to answer ([`Seen::later`]).
    Later,
}

/// What the client saw and how it answers.
#[derive(Default)]
struct Seen {
    /// Every update, and every response to a prompt, in order.
    events: Vec<Event>,
    /// The call each permission request was about.
    asked: Vec<acp::ToolCallUpdate>,
    /// The questions kept to answer later.
    later: Vec<agent_client_protocol::Responder<acp::RequestPermissionResponse>>,
    answering: Option<Answering>,
}

/// What reached the client.
#[derive(Clone, Debug)]
enum Event {
    Update(acp::SessionId, acp::SessionUpdate),
    /// The answer to a request that opens the session, where it came among
    /// the updates.
    Opened(acp::SessionId),
    /// The answer to a prompt of the session, where it came among them.
    Answered(acp::SessionId),
}

/// A client connected to `rig acp`.
struct Driven {
    cx: ConnectionTo<Agent>,
    seen: Arc<Mutex<Seen>>,
    project: PathBuf,
    /// The router's process id.
    router: Option<u32>,
}

impl Driven {
    fn seen(&self) -> std::sync::MutexGuard<'_, Seen> {
        self.seen
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn answering(&self, answering: Answering) {
        self.seen().answering = Some(answering);
    }

    /// The updates of `session` so far.
    fn updates(&self, session: &acp::SessionId) -> Vec<acp::SessionUpdate> {
        let events = self.seen().events.clone();
        let updates = events.into_iter().filter_map(|event| match event {
            Event::Update(id, update) if &id == session => Some(update),
            _ => None,
        });
        updates.collect()
    }

    /// The text of `session`'s agent chunks so far.
    fn said(&self, session: &acp::SessionId) -> String {
        let chunks = self
            .updates(session)
            .into_iter()
            .filter_map(|update| match update {
                acp::SessionUpdate::AgentMessageChunk(chunk) => text(&chunk.content),
                _ => None,
            });
        chunks.collect()
    }

    /// Waits until `done` holds of what was seen, at most 30 seconds.
    async fn until(&self, done: impl Fn(&Seen) -> bool) -> bool {
        let deadline = Instant::now() + Duration::from_secs(30);
        while Instant::now() < deadline {
            if done(&self.seen()) {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        false
    }

    /// A new session in the project, with `servers`.
    async fn new_session(&self, servers: Vec<acp::McpServer>) -> Option<acp::NewSessionResponse> {
        let request = acp::NewSessionRequest::new(&self.project).mcp_servers(servers);
        let (answered, answer) = tokio::sync::oneshot::channel();
        let seen = self.seen.clone();
        let ordered = self
            .cx
            .prepare_request(request)
            .on_receiving_result(async move |result| {
                if let Ok(opened) = &result {
                    let mut seen = seen
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    seen.events.push(Event::Opened(opened.session_id.clone()));
                }
                answered.send(result).ok();
                Ok(())
            });
        ordered.ok()?;
        answer.await.ok()?.ok()
    }

    /// Sends `request`, which opens `session` again; the answer, once it
    /// comes, noted where it came among the updates.
    async fn reopen<Request>(
        &self,
        session: &acp::SessionId,
        request: Request,
    ) -> Result<Request::Response, agent_client_protocol::Error>
    where
        Request: agent_client_protocol::JsonRpcRequest,
    {
        let (answered, answer) = tokio::sync::oneshot::channel();
        let (seen, id) = (self.seen.clone(), session.clone());
        self.cx
            .prepare_request(request)
            .on_receiving_result(async move |result| {
                let mut seen = seen
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                seen.events.push(Event::Opened(id));
                answered.send(result).ok();
                Ok(())
            })?;
        answer
            .await
            .map_err(|_| agent_client_protocol::Error::internal_error())?
    }

    /// Picks the model `model` for `session`.
    async fn model(&self, session: &acp::SessionId, model: &str) -> bool {
        let value = acp::SessionConfigOptionValue::value_id(model.to_owned());
        let request = acp::SetSessionConfigOptionRequest::new(session.clone(), "model", value);
        self.cx.send_request(request).block_task().await.is_ok()
    }

    /// Sends `text` to `session`, answered once its work settled.
    async fn prompt(
        &self,
        session: &acp::SessionId,
        text: &str,
    ) -> Result<acp::StopReason, agent_client_protocol::Error> {
        self.send(session, text).await
    }

    /// Sends `text` to `session`; the answer, once it comes, noted where it
    /// came among the updates.
    fn send(
        &self,
        session: &acp::SessionId,
        text: &str,
    ) -> impl Future<Output = Result<acp::StopReason, agent_client_protocol::Error>> + use<> {
        let request = acp::PromptRequest::new(session.clone(), vec![text.into()]);
        let (answered, answer) = tokio::sync::oneshot::channel();
        let (seen, id) = (self.seen.clone(), session.clone());
        let ordered = self
            .cx
            .prepare_request(request)
            .on_receiving_result(async move |result| {
                let mut seen = seen
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                seen.events.push(Event::Answered(id));
                answered.send(result).ok();
                Ok(())
            });
        async move {
            ordered?;
            let answer = answer
                .await
                .map_err(|_| agent_client_protocol::Error::internal_error())?;
            answer.map(|answer| answer.stop_reason)
        }
    }
}

/// The tool updates of `session`: each call's id and status, in order.
fn tool_steps(driven: &Driven, session: &acp::SessionId) -> Vec<(String, acp::ToolCallStatus)> {
    let steps = driven
        .updates(session)
        .into_iter()
        .filter_map(|update| match update {
            acp::SessionUpdate::ToolCall(call) => {
                Some((call.tool_call_id.to_string(), call.status))
            }
            acp::SessionUpdate::ToolCallUpdate(update) => {
                let status = update.fields.status?;
                Some((update.tool_call_id.to_string(), status))
            }
            _ => None,
        });
    steps.collect()
}

/// The text of a content block.
fn text(content: &acp::ContentBlock) -> Option<String> {
    match content {
        acp::ContentBlock::Text(text) => Some(text.text.clone()),
        _ => None,
    }
}

/// `rig acp` as a process, as the client sees it.
struct Router {
    process: tokio::process::Child,
}

impl Router {
    /// Starts `rig acp` for `place`.
    fn start(
        place: &Place,
    ) -> Option<(
        Self,
        tokio::process::ChildStdin,
        tokio::process::ChildStdout,
    )> {
        let tools = place.tools.iter().flat_map(|tools| {
            let flag = format!("--{}={tools}", rig_harness::run::TOOLS);
            [OsString::from("--"), OsString::from(flag)]
        });
        let mut process = tokio::process::Command::new(std::env::current_exe().ok()?)
            .args(libtest("agent"))
            .args(tools)
            .env(AGENT, "1")
            .env("RIG_HOME", &place.home)
            .env_remove("RIG_RUN")
            .env_remove("RIG_SESSION")
            .envs(
                place
                    .limit
                    .map(|limit| (LINE_LIMIT_BYTES, limit.to_string())),
            )
            .envs(place.env.iter().map(|(name, value)| (name, value)))
            .current_dir(&place.project)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(match std::env::var_os("RIG_ACP_TEST_STDERR") {
                Some(_) => Stdio::inherit(),
                None => Stdio::null(),
            })
            .kill_on_drop(true)
            .spawn()
            .ok()?;
        let (input, output) = (process.stdin.take()?, process.stdout.take()?);
        Some((Self { process }, input, output))
    }

    fn id(&self) -> Option<u32> {
        self.process.id()
    }
}

/// Runs `test` with a client of a new `rig acp` for `place`, the client
/// declaring `capabilities`; the router, once `test` is done and the client
/// closed its side.
fn drive(
    place: &Place,
    capabilities: acp::ClientCapabilities,
    test: impl AsyncFnOnce(&Driven) + Send,
) -> Option<Router> {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .ok()?;
    runtime.block_on(async {
        let (router, input, output) = Router::start(place)?;
        let pid = router.id();
        let seen = Arc::new(Mutex::new(Seen::default()));
        let (updates, permissions) = (seen.clone(), seen.clone());
        let project = place.project.clone();
        let driven = Client
            .builder()
            .on_receive_notification(
                async move |update: acp::SessionNotification, _| {
                    let mut seen = updates
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    seen.events
                        .push(Event::Update(update.session_id, update.update));
                    Ok(())
                },
                agent_client_protocol::on_receive_notification!(),
            )
            .on_receive_request(
                async move |request: acp::RequestPermissionRequest, responder, _| {
                    let mut seen = permissions
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    seen.asked.push(request.tool_call.clone());
                    let answering = seen.answering;
                    if answering == Some(Answering::Later) {
                        seen.later.push(responder);
                        return Ok(());
                    }
                    drop(seen);
                    let chosen = |kind| {
                        let option = request.options.iter().find(|option| option.kind == kind);
                        option.map(|option| option.option_id.clone())
                    };
                    let outcome = match answering {
                        Some(Answering::Allow) => chosen(acp::PermissionOptionKind::AllowOnce),
                        Some(Answering::Deny) => chosen(acp::PermissionOptionKind::RejectOnce),
                        _ => return Ok(()),
                    };
                    let outcome = match outcome {
                        Some(id) => acp::RequestPermissionOutcome::Selected(
                            acp::SelectedPermissionOutcome::new(id),
                        ),
                        None => acp::RequestPermissionOutcome::Cancelled,
                    };
                    responder.respond(acp::RequestPermissionResponse::new(outcome))
                },
                agent_client_protocol::on_receive_request!(),
            )
            .on_receive_request(
                async move |_: acp::CreateElicitationRequest, responder, _| {
                    let mut content = std::collections::BTreeMap::new();
                    content.insert(
                        "choice".to_owned(),
                        acp::ElicitationContentValue::from("b".to_owned()),
                    );
                    let accept = acp::ElicitationAcceptAction::new().content(content);
                    responder.respond(acp::CreateElicitationResponse::new(
                        acp::ElicitationAction::Accept(accept),
                    ))
                },
                agent_client_protocol::on_receive_request!(),
            )
            .connect_with(
                lines(
                    input,
                    output,
                    Writer::inline(std::io::sink(), std::io::sink()),
                    super::LINE_LIMIT,
                )
                .0,
                async move |cx| {
                    let init = acp::InitializeRequest::new(ProtocolVersion::V1)
                        .client_capabilities(capabilities);
                    cx.send_request(init).block_task().await?;
                    let driven = Driven {
                        cx,
                        seen,
                        project,
                        router: pid,
                    };
                    test(&driven).await;
                    Ok(())
                },
            )
            .await;
        driven.ok()?;
        Some(router)
    })
}

/// Whether the process `pid` still runs (a zombie counts as gone).
#[cfg(target_os = "linux")]
fn alive(pid: u32) -> bool {
    std::fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|stat| {
        !stat
            .split(") ")
            .nth(1)
            .is_some_and(|rest| rest.starts_with('Z'))
    })
}

/// Waits until `gone` holds, at most 20 seconds.
#[cfg(target_os = "linux")]
fn eventually(gone: impl Fn() -> bool) -> bool {
    let deadline = Instant::now() + Duration::from_secs(20);
    while Instant::now() < deadline {
        if gone() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    false
}

/// The capabilities of a client that shows forms and notices.
fn full_client() -> acp::ClientCapabilities {
    acp::ClientCapabilities::new()
        .elicitation(
            acp::ElicitationCapabilities::new().form(acp::ElicitationFormCapabilities::new()),
        )
        .session(acp::ClientSessionCapabilities::new().notices(acp::NoticeCapabilities::new()))
}

/// The project directory of `place`, for paths in assertions.
fn project(place: &Place) -> &Path {
    &place.project
}

/// The live processes of `place`: the sessions, and the tools they started.
#[cfg(target_os = "linux")]
fn processes_of(place: &Place) -> Vec<u32> {
    let root = place.root.to_string_lossy().into_owned();
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return Vec::new();
    };
    entries
        .filter_map(|entry| entry.ok()?.file_name().to_str()?.parse::<u32>().ok())
        .filter(|pid| {
            std::fs::read(format!("/proc/{pid}/environ"))
                .is_ok_and(|environ| String::from_utf8_lossy(&environ).contains(&root))
        })
        .filter(|pid| alive(*pid))
        .collect()
}

/// Whether a tool's `sleep` of `place` runs.
#[cfg(target_os = "linux")]
fn sleeping(place: &Place) -> bool {
    processes_of(place).into_iter().any(|pid| {
        std::fs::read(format!("/proc/{pid}/cmdline"))
            .is_ok_and(|line| String::from_utf8_lossy(&line).contains("sleep"))
    })
}

/// `rig acp --tools=read` is refused, saying to put options before `acp`:
/// the router reads only the options before it, so one after it would be
/// dropped.
#[test]
fn an_option_after_acp_is_refused() {
    let args = Invocation::parse(&["acp", "--tools=read"]).unwrap_or_default();
    assert_eq!(args.arguments, ["--tools=read"]);
    let mut app = App::new();
    app.insert_resource(Invoked {
        args,
        terminal: false,
    });
    super::router::install(&mut app);
    let refused = app
        .world()
        .get_resource::<rig_harness::host::launcher::Refused>();
    let why = refused
        .map(|refused| refused.0.as_str())
        .unwrap_or_default();
    assert!(
        why.contains("`--tools=read`") && why.contains("before `acp`"),
        "{why}"
    );
}
