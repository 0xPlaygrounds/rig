use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::Arc;
use std::sync::mpsc;
use std::time::Duration;

use rig_core::completion::message::ToolName;
use rig_core::completion::{CompletionResponse, Cost, Usage};
use rig_core::conversation::Author;
use rig_core::effect::{Answered, Disposition, EffectId, EffectKind, EffectRecord};
use rig_core::error::{ErrorKind, ErrorReport};
use rig_core::message::{AssistantContent, Origin};
use rig_core::tool::{
    ExitStatus, ToolContext, ToolErrorKind, ToolExecutionError, ToolOutput, ToolResult,
};
use rig_harness::harness_protocol::{SessionDir, SessionId};
use rig_harness::rig_ecs::session_log::SessionStore;
use rig_harness::rig_ecs::spawn::{self, AgentSpec, spawn_root};
use rig_harness::rig_memory::MemoryStore;
use serde_json::{Value, json};

use super::*;

static NULL: Value = Value::Null;

/// The value at `pointer` in `value`, or null.
fn at<'a>(value: &'a Value, pointer: &str) -> &'a Value {
    value.pointer(pointer).unwrap_or(&NULL)
}

/// A stand-in for PostHog: answers every request `200` and hands over each body.
fn posthog() -> Option<(String, mpsc::Receiver<Value>)> {
    let listener = TcpListener::bind("127.0.0.1:0").ok()?;
    let host = format!("http://{}", listener.local_addr().ok()?);
    let (bodies, received) = mpsc::channel();
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let mut reader = BufReader::new(&stream);
            let mut length = 0;
            let mut line = String::new();
            while reader.read_line(&mut line).is_ok_and(|read| read > 2) {
                if let Some((name, value)) = line.split_once(':')
                    && name.eq_ignore_ascii_case("content-length")
                {
                    length = value.trim().parse().unwrap_or(0);
                }
                line.clear();
            }
            let mut body = vec![0; length];
            if reader.read_exact(&mut body).is_ok() {
                let _ = bodies.send(serde_json::from_slice(&body).unwrap_or(Value::Null));
            }
            let _ = (&stream).write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\n{}");
        }
    });
    Some((host, received))
}

/// The kernel and the plugin with the `[posthog]` table `settings`, given `secrets`, in session
/// `session`.
fn agent(
    settings: &str,
    secrets: Secrets,
    session: &SessionId,
    runtime: &tokio::runtime::Runtime,
) -> App {
    let mut app = App::new();
    app.insert_resource(Settings::from_toml(&format!("[posthog]\n{settings}\n")))
        .insert_resource(secrets)
        .insert_resource(TokioRuntime(runtime.handle().clone()))
        .insert_resource(SessionPaths(SessionDir::at(
            std::env::temp_dir().join(session.as_str()),
        )))
        .insert_resource(SessionStore::new(MemoryStore::default()))
        .add_plugins((AgentPlugin, SessionLogPlugin, PosthogPlugin));
    app.finish();
    app.update();
    app
}

fn key() -> Secrets {
    Secrets::from_iter([(SECRET, "phc_test")])
}

fn record(id: u64, kind: EffectKind, outcome: Result<Answered, ErrorReport>) -> EffectRecord {
    let mut record = EffectRecord::new(EffectId::from_raw(id), "tool".into(), kind, outcome);
    record.started_ms = Some(1_761_750_000_000);
    record.finished_ms = Some(1_761_750_000_250);
    record
}

fn call(
    id: u64,
    tool: &str,
    args: Value,
    outcome: Result<ToolResult, ErrorReport>,
) -> EffectRecord {
    let kind = EffectKind::ToolCall {
        name: tool.into(),
        args: args.to_string(),
    };
    record(
        id,
        kind,
        outcome.map(|result| Answered::ToolResult { result }),
    )
}

fn exited(code: i32) -> Option<rig_core::tool::ToolResultContext> {
    let mut context = ToolContext::default();
    context.insert_result(ExitStatus::Exited(code)).ok()?;
    Some(context.into_result_context())
}

/// A message to agent `agent` from `author`.
fn message(id: u64, agent: &str, author: Author, text: &str) -> EffectRecord {
    let message = MessageRecord {
        text: text.into(),
        author,
        mode: DeliveryMode::Steer,
    };
    let kind = EffectKind::Custom {
        kind: MessageRecord::KIND.into(),
        payload: serde_json::to_value(message).unwrap_or_default(),
    };
    let mut record = record(
        id,
        kind,
        Ok(Answered::Custom {
            payload: Value::Null,
        }),
    );
    record.scope = Some(agent.into());
    record
}

/// Captures of an error tracking issue from the prompt and of a release from the output of
/// `tracker__*` tools only.
const CAPTURES: &str = r#"
[[posthog.captures]]
property = "issue_id"
from = "prompt"
pattern = 'error[-_]tracking/([A-Za-z0-9-]+)'

[[posthog.captures]]
property = "release"
from = "output"
tools = ["tracker__*"]
pattern = '"version":\s*"(v\d+\.\d+\.\d+)"'
"#;

/// A session that reads the issue it is given and a file that names another release, finds the
/// release in the tracker, runs a failing command, has a call refused and another fail, and
/// retries a call.
fn session_records() -> Vec<EffectRecord> {
    let events = ToolOutput::text(
        r#"[{"version": "0.1.8", "email": "customer@example.com"},
            {"version": "v0.135.0", "email": "customer@example.com"}]"#,
    );
    let mut failing = call(
        3,
        "shell",
        json!({ "command": "GH_TOKEN=ghp_0123456789abcdefghijABCDEFGHIJ012345 \
                            gh api repos/acme/app/commits/v0.135.0 --jq .sha | jq -r ." }),
        Ok(ToolResult::success(ToolOutput::text(
            "the customer's data\n[exit code 1]",
        ))),
    );
    failing.published = exited(1);
    let mut retried = call(
        6,
        "read",
        json!({ "path": "a.rs" }),
        Ok(ToolResult::success(ToolOutput::text("a"))),
    );
    retried.disposition = Disposition::Superseded;
    vec![
        message(
            1,
            "lead",
            Author::user(),
            "Look into https://tracker.example/project/1/error_tracking/0199a1b2-c3d4",
        ),
        call(
            7,
            "read",
            json!({ "path": "docs/release.md" }),
            Ok(ToolResult::success(ToolOutput::text(
                r#"{"version": "v0.120.0"}"#,
            ))),
        ),
        call(
            2,
            "tracker__exec",
            json!({ "command": "query-issue-events {\"issueId\": \"0199a1b2\"}" }),
            Ok(ToolResult::success(events)),
        ),
        failing,
        call(
            4,
            "shell",
            json!({ "command": "git push --force" }),
            Err(ErrorReport::new(ErrorKind::Denied, "not allowed").refused()),
        ),
        call(
            5,
            "read",
            json!({ "path": "/home/someone/.aws/credentials" }),
            Ok(ToolResult::failed(ToolExecutionError::new(
                ToolErrorKind::NotFound,
                "no such file",
            ))),
        ),
        retried,
    ]
}

/// Runs the session, each of `frames` settling in a frame of its own, to its exit, then returns
/// every event PostHog received.
fn run_frames(
    mut app: App,
    frames: Vec<Vec<EffectRecord>>,
    received: &mpsc::Receiver<Value>,
) -> Vec<Value> {
    for records in frames {
        for record in records {
            app.world_mut().write_message(EffectRecorded(record));
        }
        app.update();
    }
    app.world_mut().write_message(AppExit::Success);
    app.update();
    let mut events = Vec::new();
    while let Ok(body) = received.recv_timeout(Duration::from_millis(500)) {
        assert_eq!(at(&body, "/api_key"), "phc_test");
        events.extend(at(&body, "/batch").as_array().cloned().unwrap_or_default());
    }
    events
}

/// Runs the session, `records` settling in one frame, to its exit, then returns every event
/// PostHog received.
fn run(app: App, records: Vec<EffectRecord>, received: &mpsc::Receiver<Value>) -> Vec<Value> {
    run_frames(app, vec![records], received)
}

/// The events named `name`.
fn named<'a>(events: &'a [Value], name: &str) -> Vec<&'a Value> {
    events
        .iter()
        .filter(|event| at(event, "/event") == name)
        .collect()
}

#[test]
fn every_tool_call_reaches_posthog_with_its_input_and_captures_but_never_its_output() {
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };
    let Some((host, received)) = posthog() else {
        return;
    };
    let session = SessionId::generate();
    let app = agent(
        &format!("host = \"{host}\"\n{CAPTURES}"),
        key(),
        &session,
        &runtime,
    );

    let events = run(app, session_records(), &received);
    let spans = named(&events, SPAN);

    let summary: Vec<_> = spans
        .iter()
        .map(|event| {
            (
                at(event, "/properties/tool").as_str(),
                at(event, "/properties/command").as_str(),
                at(event, "/properties/success").as_bool(),
                at(event, "/properties/error_kind").as_str(),
            )
        })
        .collect();
    assert_eq!(
        summary,
        [
            (Some("read"), None, Some(true), None),
            (
                Some("tracker__exec"),
                Some(r#"query-issue-events {"issueId": "0199a1b2"}"#),
                Some(true),
                None
            ),
            (
                Some("shell"),
                Some(
                    "GH_TOKEN=[REDACTED] gh api repos/acme/app/commits/v0.135.0 --jq .sha \
                     | jq -r ."
                ),
                Some(false),
                Some("exit_code")
            ),
            (
                Some("shell"),
                Some("git push --force"),
                Some(false),
                Some("refused")
            ),
            (Some("read"), None, Some(false), Some("not_found")),
        ]
    );
    for event in &spans {
        assert!(
            at(event, "/distinct_id")
                .as_str()
                .is_some_and(|id| !id.is_empty()),
            "{event}"
        );
        assert!(at(event, "/timestamp").as_str().is_some(), "{event}");
        let p = at(event, "/properties");
        assert_eq!(at(p, "/$session_id"), session.as_str());
        assert_eq!(at(p, "/$ai_trace_id"), session.as_str());
        assert_eq!(at(p, "/$ai_span_name"), at(p, "/tool"));
        assert_eq!(
            at(p, "/$ai_is_error").as_bool(),
            at(p, "/success").as_bool().map(|success| !success)
        );
        assert_eq!(at(p, "/duration_ms"), 250);
        assert_eq!(at(p, "/issue_id"), "0199a1b2-c3d4");
        assert_eq!(at(p, "/release"), "v0.135.0");
    }
    let properties: Vec<&Value> = spans.iter().map(|event| at(event, "/properties")).collect();
    assert_eq!(
        properties.get(2).map(|p| at(p, "/exit_code")),
        Some(&json!(1))
    );
    assert_eq!(
        properties.get(4).map(|p| at(p, "/arguments")),
        Some(&json!({ "path": "/home/someone/.aws/credentials" }))
    );
    let sent = serde_json::to_string(&events).unwrap_or_default();
    for private in ["ghp_", "customer", "the customer's data"] {
        assert!(!sent.contains(private), "{private} was sent: {sent}");
    }
}

#[test]
fn a_capture_tags_the_events_after_its_value_shows_and_never_replaces_their_own_properties() {
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };
    let Some((host, received)) = posthog() else {
        return;
    };
    let settings = format!(
        "host = \"{host}\"\n{CAPTURES}\n[[posthog.captures]]\nproperty = \"tool\"\n\
         from = \"prompt\"\npattern = 'use (\\w+)'\n"
    );
    let app = agent(&settings, key(), &SessionId::generate(), &runtime);
    let ls = |id| {
        call(
            id,
            "shell",
            json!({ "command": "ls" }),
            Ok(ToolResult::success(ToolOutput::text(""))),
        )
    };

    let events = run_frames(
        app,
        vec![
            vec![ls(1)],
            vec![
                message(2, "lead", Author::user(), "Now use grep"),
                message(
                    3,
                    "lead",
                    Author::agent("lead", None),
                    "See https://tracker.example/error-tracking/from-an-agent",
                ),
                ls(4),
            ],
            vec![
                message(5, "lead", Author::user(), "Then error-tracking/second"),
                ls(6),
            ],
            vec![
                message(7, "lead", Author::user(), "And error-tracking/third"),
                ls(8),
            ],
        ],
        &received,
    );

    let tags: Vec<_> = named(&events, SPAN)
        .iter()
        .map(|event| {
            (
                at(event, "/properties/tool").as_str(),
                at(event, "/properties/issue_id").as_str(),
            )
        })
        .collect();
    assert_eq!(
        tags,
        [
            (Some("shell"), None),
            (Some("shell"), None),
            (Some("shell"), Some("second")),
            (Some("shell"), Some("second")),
        ]
    );
}

#[test]
fn a_capture_whose_pattern_is_not_a_regex_is_a_settings_problem() {
    let settings = Settings::from_toml(
        "[posthog]\n[[posthog.captures]]\nproperty = \"x\"\nfrom = \"prompt\"\npattern = '('\n",
    );
    let mut app = App::new();
    app.insert_resource(settings)
        .add_setting::<PosthogSettings>(SECRET);

    let problems = app.world().resource::<Settings>().problems().join("\n");
    assert!(problems.contains("posthog"), "{problems}");
}

/// A turn's reply of agent `agent` in which its model wrote `text` before its calls.
fn reply(id: u64, agent: &str, text: &str) -> EffectRecord {
    turn(id, agent, text, &[], Usage::default())
}

/// A turn's reply of agent `agent` in which its model wrote `text`, then asked for `calls`.
fn turn(id: u64, agent: &str, text: &str, calls: &[(&str, Value)], usage: Usage) -> EffectRecord {
    let mut choice: Vec<_> = (!text.is_empty())
        .then(|| AssistantContent::text(text))
        .into_iter()
        .collect();
    for (n, (tool, args)) in calls.iter().enumerate() {
        if let Ok(name) = ToolName::new(*tool) {
            choice.push(AssistantContent::tool_call(
                format!("call-{n}"),
                name,
                args.clone(),
            ));
        }
    }
    let origin = Origin::new("anthropic-messages", "anthropic", "claude-opus-5-5");
    let response = CompletionResponse::new(choice, usage, origin, Value::Null);
    let kind = EffectKind::Custom {
        kind: "completion".into(),
        payload: Value::Null,
    };
    let mut record = record(id, kind, Ok(Answered::Completion(Arc::new(response))));
    record.purpose = Some("turn".into());
    record.scope = Some(agent.into());
    record
}

fn by(agent: &str, mut record: EffectRecord) -> EffectRecord {
    record.scope = Some(agent.into());
    record
}

/// The main agent `lead`, and its subagent `helper` titled "Find the store's callers".
fn lead_and_helper(app: &mut App) {
    let main = spawn_root(app.world_mut(), AgentId("lead".into())).id();
    let helper = spawn::spawn(
        app.world_mut(),
        spawn::Origin::ChildOf(main),
        AgentSpec {
            id: Some(AgentId("helper".into())),
            ..AgentSpec::default()
        },
    );
    if let Ok(helper) = helper {
        app.world_mut()
            .entity_mut(helper)
            .insert(AgentTitle("Find the store's callers".into()));
    }
}

#[test]
fn each_call_carries_its_agents_name_and_what_its_model_wrote_before_it() {
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };
    let Some((host, received)) = posthog() else {
        return;
    };
    let mut app = agent(
        &format!("host = \"{host}\""),
        key(),
        &SessionId::generate(),
        &runtime,
    );
    lead_and_helper(&mut app);
    let ls = |id| {
        call(
            id,
            "shell",
            json!({ "command": "ls" }),
            Ok(ToolResult::success(ToolOutput::text(""))),
        )
    };
    let long = "x".repeat(2000);

    let events = run(
        app,
        vec![
            reply(
                1,
                "lead",
                "Let me find the release. Token: ghp_0123456789abcdefghijABCDEFGHIJ012345",
            ),
            by("lead", ls(2)),
            reply(3, "helper", "Searching for useDocumentStore."),
            by("helper", ls(4)),
            by("lead", ls(5)),
            reply(6, "lead", ""),
            by(
                "lead",
                call(
                    7,
                    "shell",
                    json!({ "command": long }),
                    Ok(ToolResult::success(ToolOutput::text(""))),
                ),
            ),
        ],
        &received,
    );

    let spans = named(&events, SPAN);
    let calls: Vec<_> = spans
        .iter()
        .map(|event| {
            (
                at(event, "/properties/agent_name").as_str(),
                at(event, "/properties/intent").as_str(),
            )
        })
        .collect();
    assert_eq!(
        calls,
        [
            (
                Some("main"),
                Some("Let me find the release. Token: [REDACTED]")
            ),
            (
                Some("Find the store's callers"),
                Some("Searching for useDocumentStore.")
            ),
            (
                Some("main"),
                Some("Let me find the release. Token: [REDACTED]")
            ),
            (Some("main"), None),
        ]
    );
    let cut = spans
        .get(3)
        .and_then(|event| at(event, "/properties/command").as_str())
        .unwrap_or_default();
    assert_eq!(cut.chars().count(), 1001, "{cut}");
    assert!(cut.ends_with('…'), "{cut}");
}

#[test]
fn each_turn_is_a_generation_naming_its_tools_and_its_calls_are_spans_under_it() {
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };
    let Some((host, received)) = posthog() else {
        return;
    };
    let session = SessionId::generate();
    let mut app = agent(&format!("host = \"{host}\""), key(), &session, &runtime);
    spawn_root(app.world_mut(), AgentId("lead".into()));
    let usage = Usage::new()
        .input_tokens(1200)
        .output_tokens(80)
        .cached_input_tokens(1000)
        .cost(Cost::from_parts(0.001, 0.002, 0.0005, 0.0));
    let ran = |id, tool, args: Value| {
        by(
            "lead",
            call(
                id,
                tool,
                args,
                Ok(ToolResult::success(ToolOutput::text(""))),
            ),
        )
    };
    let gh = json!({ "command": "GH_TOKEN=ghp_0123456789abcdefghijABCDEFGHIJ012345 gh pr list" });

    let events = run(
        app,
        vec![
            turn(
                1,
                "lead",
                "Let me look.",
                &[("shell", gh.clone()), ("read", json!({ "path": "a.rs" }))],
                usage,
            ),
            ran(2, "shell", gh),
            ran(3, "read", json!({ "path": "a.rs" })),
            reply(4, "lead", "Done."),
        ],
        &received,
    );

    let names: Vec<_> = events
        .iter()
        .map(|event| at(event, "/event").as_str())
        .collect();
    assert_eq!(
        names,
        [Some(GENERATION), Some(SPAN), Some(SPAN), Some(GENERATION)]
    );
    let properties: Vec<&Value> = events
        .iter()
        .map(|event| at(event, "/properties"))
        .collect();
    let generation = properties.first().copied().unwrap_or(&NULL);
    assert_eq!(at(generation, "/$ai_trace_id"), session.as_str());
    assert_eq!(at(generation, "/$ai_model"), "claude-opus-5-5");
    assert_eq!(at(generation, "/$ai_provider"), "anthropic");
    assert_eq!(at(generation, "/$ai_tools_called"), "shell,read");
    assert_eq!(at(generation, "/$ai_tool_call_count"), 2);
    assert_eq!(at(generation, "/$ai_stop_reason"), "tool_use");
    assert_eq!(at(generation, "/$ai_input_tokens"), 1200);
    assert_eq!(at(generation, "/$ai_cache_read_input_tokens"), 1000);
    assert_eq!(at(generation, "/$ai_cache_reporting_exclusive"), false);
    assert_eq!(at(generation, "/$ai_total_cost_usd"), 0.0035);
    assert_eq!(at(generation, "/$ai_latency"), 0.25);
    assert_eq!(at(generation, "/agent_name"), "main");
    assert_eq!(
        at(generation, "/$ai_output_choices"),
        &json!([{
            "role": "assistant",
            "content": [
                { "type": "text", "text": "Let me look." },
                {
                    "type": "function",
                    "function": {
                        "name": "shell",
                        "arguments": { "command": "GH_TOKEN=[REDACTED] gh pr list" },
                    },
                },
                {
                    "type": "function",
                    "function": { "name": "read", "arguments": { "path": "a.rs" } },
                },
            ],
        }])
    );
    for span in properties.iter().skip(1).take(2) {
        assert_eq!(at(span, "/$ai_parent_id"), at(generation, "/$ai_span_id"));
        assert_eq!(at(span, "/$ai_trace_id"), session.as_str());
    }
    let last = properties.get(3).copied().unwrap_or(&NULL);
    assert_ne!(at(last, "/$ai_span_id"), at(generation, "/$ai_span_id"));
    assert_eq!(at(last, "/$ai_tools_called"), "");
    assert_eq!(at(last, "/$ai_tool_call_count"), 0);
    let sent = serde_json::to_string(&events).unwrap_or_default();
    assert!(!sent.contains("ghp_"), "{sent}");
}

#[test]
fn the_session_is_a_trace_from_the_users_prompt_to_the_main_agents_last_reply() {
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };
    let Some((host, received)) = posthog() else {
        return;
    };
    let session = SessionId::generate();
    let settings = format!("host = \"{host}\"\ntrace_name = \"Triage\"\n{CAPTURES}");
    let mut app = agent(&settings, key(), &session, &runtime);
    lead_and_helper(&mut app);
    let later = |mut record: EffectRecord, at: u64| {
        record.started_ms = Some(1_761_750_000_000 + at);
        record.finished_ms = Some(1_761_750_000_000 + at + 100);
        record
    };

    let events = run(
        app,
        vec![
            later(
                message(
                    1,
                    "lead",
                    Author::user(),
                    "Look into https://tracker.example/error-tracking/0199a1b2 \
                     GH_TOKEN=ghp_0123456789abcdefghijABCDEFGHIJ012345",
                ),
                0,
            ),
            later(
                turn(
                    2,
                    "lead",
                    "Let me look.",
                    &[("read", json!({ "path": "a.rs" }))],
                    Usage::default(),
                ),
                1000,
            ),
            later(
                by(
                    "lead",
                    call(
                        3,
                        "read",
                        json!({ "path": "a.rs" }),
                        Ok(ToolResult::success(ToolOutput::text("the customer's data"))),
                    ),
                ),
                2000,
            ),
            later(
                message(
                    4,
                    "helper",
                    Author::agent("lead", None),
                    "Find who calls useDocumentStore",
                ),
                3000,
            ),
            later(reply(5, "helper", "Two callers."), 4000),
            later(reply(6, "lead", "The store is created twice."), 5000),
            later(reply(7, "lead", ""), 6000),
        ],
        &received,
    );

    let traces = named(&events, TRACE);
    assert_eq!(traces.len(), 1, "{events:?}");
    let trace = traces
        .first()
        .map_or(&NULL, |trace| at(trace, "/properties"));
    assert_eq!(at(trace, "/$ai_trace_id"), session.as_str());
    assert_eq!(at(trace, "/$ai_span_name"), "Triage");
    assert_eq!(at(trace, "/issue_id"), "0199a1b2");
    assert_eq!(
        at(trace, "/$ai_input_state"),
        &json!([{
            "role": "user",
            "content": "Look into https://tracker.example/error-tracking/0199a1b2 \
                        GH_TOKEN=[REDACTED]",
        }])
    );
    assert_eq!(
        at(trace, "/$ai_output_state"),
        &json!([{ "role": "assistant", "content": "The store is created twice." }])
    );
    assert_eq!(at(trace, "/$ai_latency"), 6.1);
    assert_eq!(at(trace, "/$ai_is_error"), false);
    let sent = serde_json::to_string(&events).unwrap_or_default();
    for private in ["ghp_", "the customer's data"] {
        assert!(!sent.contains(private), "{private} was sent: {sent}");
    }
}

/// A turn's model call of agent `agent` that failed with `report`.
fn failed_turn(id: u64, agent: &str, report: ErrorReport) -> EffectRecord {
    let kind = EffectKind::Custom {
        kind: "completion".into(),
        payload: Value::Null,
    };
    let mut record = record(id, kind, Err(report));
    record.purpose = Some("turn".into());
    record.scope = Some(agent.into());
    record
}

#[test]
fn a_failed_turn_is_an_error_generation_and_fails_the_trace() {
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };
    let Some((host, received)) = posthog() else {
        return;
    };
    let session = SessionId::generate();
    let mut app = agent(&format!("host = \"{host}\""), key(), &session, &runtime);
    spawn_root(app.world_mut(), AgentId("lead".into()));
    let overloaded = || {
        ErrorReport::new(
            ErrorKind::Provider,
            "overloaded GH_TOKEN=ghp_0123456789abcdefghijABCDEFGHIJ012345",
        )
    };
    let mut retried = failed_turn(3, "lead", overloaded());
    retried.disposition = Disposition::Superseded;

    let events = run(
        app,
        vec![
            message(1, "lead", Author::user(), "Fix the error"),
            reply(2, "lead", "Let me look."),
            retried,
            failed_turn(4, "lead", overloaded()),
        ],
        &received,
    );

    let generations: Vec<_> = named(&events, GENERATION)
        .into_iter()
        .map(|event| at(event, "/properties"))
        .collect();
    let errors: Vec<_> = generations
        .iter()
        .map(|p| at(p, "/$ai_is_error").as_bool())
        .collect();
    assert_eq!(errors, [Some(false), Some(true)], "{events:?}");
    let failed = generations.get(1).copied().unwrap_or(&NULL);
    assert_eq!(at(failed, "/$ai_stop_reason"), "error");
    assert_eq!(at(failed, "/$ai_error"), "overloaded GH_TOKEN=[REDACTED]");
    assert_eq!(at(failed, "/agent_name"), "main");
    assert_eq!(at(failed, "/$ai_trace_id"), session.as_str());
    let traces = named(&events, TRACE);
    let trace = traces
        .first()
        .map_or(&NULL, |trace| at(trace, "/properties"));
    assert_eq!(at(trace, "/$ai_is_error"), true);
    let sent = serde_json::to_string(&events).unwrap_or_default();
    assert!(!sent.contains("ghp_"), "{sent}");
}

#[test]
fn without_the_key_nothing_is_sent() {
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };
    let Some((host, received)) = posthog() else {
        return;
    };
    let app = agent(
        &format!("host = \"{host}\"\n{CAPTURES}"),
        Secrets::from_iter([("other", "x")]),
        &SessionId::generate(),
        &runtime,
    );

    assert!(!app.world().contains_resource::<Captured>());
    assert!(run(app, session_records(), &received).is_empty());
}

/// The text of the prompt section that links the session's calls, if there is one.
fn link_section(app: &mut App) -> Option<String> {
    let mut sections = app.world_mut().query::<&PromptSection>();
    sections
        .iter(app.world())
        .find(|section| section.tag == PROMPT_TAG)
        .map(|section| section.text.clone())
}

/// The URL of the session link the plugin published, if there is one.
fn published_link(app: &mut App) -> Option<String> {
    let mut links = app.world_mut().query::<&SessionLink>();
    links
        .iter(app.world())
        .find(|link| link.label == SESSION_LINK_LABEL)
        .map(|link| link.url.clone())
}

#[test]
fn the_agent_and_an_external_session_are_told_where_its_calls_are_when_the_project_is_known() {
    let Ok(runtime) = tokio::runtime::Runtime::new() else {
        return;
    };
    let session = SessionId::generate();
    let settings = "host = \"https://eu.i.posthog.com\"\nproject_id = \"4242\"";

    let mut known = agent(settings, key(), &session, &runtime);
    let mut unknown = agent("", key(), &session, &runtime);

    let text = link_section(&mut known).unwrap_or_default();
    assert!(
        text.contains("https://eu.posthog.com/project/4242/activity/explore#q="),
        "{text}"
    );
    assert!(text.contains(session.as_str()), "{text}");
    let url = published_link(&mut known).unwrap_or_default();
    assert!(
        url.starts_with("https://eu.posthog.com/project/4242/activity/explore#q="),
        "{url}"
    );
    assert!(url.contains(session.as_str()), "{url}");
    assert_eq!(link_section(&mut unknown), None);
    assert_eq!(published_link(&mut unknown), None);
}
