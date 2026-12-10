use std::{
    collections::VecDeque,
    future,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use bevy_ecs::lifecycle::Remove;
use rig_core::wasm_compat::WasmBoxedFuture;
use rig_js_codemode::{
    JsWorker, SANDBOX_HTML, SpawnWorker, WorkerError, WorkerSpawner,
    protocol::{HostToWorker, ToolReply, WorkerToHost},
};

use serde_json::Value;

use super::*;

#[test]
fn demo_uses_latest_prompt_as_json_and_reports_actual_results() {
    let prompt = "Quotes \" ' and `backticks`\n</script>";
    let request = CompletionRequest::new(prompt);
    let reply = answer(&request);
    assert!(
        matches!(reply, Ok(AssistantContent::ToolCall(_))),
        "{reply:?}"
    );
    let Ok(AssistantContent::ToolCall(call)) = reply else {
        return;
    };
    assert_eq!(call.function.name, RUN_JS);
    let data = call
        .function
        .arguments
        .get("code")
        .and_then(Value::as_str)
        .and_then(|code| code.lines().next())
        .and_then(|line| line.strip_prefix("const prompt = "))
        .and_then(|line| line.strip_suffix(';'));
    assert_eq!(
        data.and_then(|data| serde_json::from_str::<String>(data).ok())
            .as_deref(),
        Some(prompt)
    );

    for (tool, label, detail) in [
        (
            ToolResult::success("Logged:\nread notes\n\n{\"bytes\":91}".into()),
            "returned",
            "read notes",
        ),
        (note_error("worker stopped"), "failed", "worker stopped"),
    ] {
        let result = Message::tool_results(vec![call.answer(&tool)]);
        let reply = answer(&vec![Message::user(prompt), result.clone()].into());
        let text = reply.as_ref().ok().and_then(AssistantContent::as_text);
        assert!(
            text.is_some_and(
                |text| text.starts_with(&format!("run_js {label}:")) && text.contains(detail)
            ),
            "{reply:?}"
        );
        if tool.is_success() {
            assert!(text.is_some_and(|text| text.contains("\"bytes\":91")));
        }
        let next = answer(&vec![Message::user(prompt), result, Message::user("again")].into());
        assert!(matches!(next, Ok(AssistantContent::ToolCall(_))));
    }
}

fn call(demo: &mut BrowserAgent, name: &str, args: Value) -> Option<ToolResult> {
    #[derive(Resource, Default)]
    struct Answer(Option<ToolResult>);
    let world = demo.app.world_mut();
    if !world.contains_resource::<Answer>() {
        world.init_resource::<Answer>();
        demo.app.add_observer(
            |settled: On<Add<Settled>>,
             outcomes: Query<&Outcome, With<ToolRequest>>,
             mut answer: ResMut<Answer>| {
                if let Ok(outcome) = outcomes.get(settled.entity) {
                    answer.0 = Some(outcome.tool_result());
                }
            },
        );
    }
    let call = ToolCall::from_wire(
        "note-test",
        message::ToolFunction::new(ToolName::new(name).ok()?, args),
    );
    let agent = demo.agent();
    demo.app
        .world_mut()
        .spawn((ToolRequest { call }, Effect::default(), ForAgent(agent)));
    demo.app.update();
    demo.app.world_mut().resource_mut::<Answer>().0.take()
}

#[test]
fn note_tools_enforce_workspace_bounds() -> Result<(), SelectionError> {
    // Use a separate assertion function so `panic_in_result_fn` need not be disabled.
    check_note_tools(BrowserAgent::new(Wake::default())?);
    Ok(())
}

fn check_note_tools(mut demo: BrowserAgent) {
    let mut read = |name| call(&mut demo, "note_read", json!({ "name": name }));
    assert!(read("welcome.txt").is_some_and(|r| r.is_success()));
    assert!(
        read("missing.txt")
            .is_some_and(|r| !r.is_success() && r.output().render().contains("missing.txt"))
    );
    let mut write = |name: &str, content: &str| {
        call(
            &mut demo,
            "note_write",
            json!({ "name": name, "content": content }),
        )
    };
    let name = "n".repeat(64);
    let content = "é".repeat(MAX_BYTES / 2);
    assert!(write(&name, &content).is_some_and(|r| r.is_success()));
    for invalid in ["", "../x", "a/b", &"n".repeat(65)] {
        assert!(
            write(invalid, "x").is_some_and(|r| !r.is_success()),
            "{invalid:?}"
        );
    }
    assert!(write(&name, &(content + "x")).is_some_and(|r| !r.is_success()));
    for i in 3..MAX_NOTES {
        assert!(write(&format!("note{i}.txt"), "x").is_some_and(|r| r.is_success()));
    }
    assert!(write("overflow.txt", "x").is_some_and(|r| !r.is_success()));
    assert!(
        write("welcome.txt", "é").is_some_and(|r| r.is_success() && r.output().render() == "2")
    );
}

#[track_caller]
#[expect(clippy::panic, reason = "fail the test if the fixture cannot start")]
fn new_agent(wake: Wake, spawner: WorkerSpawner) -> BrowserAgent {
    match BrowserAgent::with_spawner(wake, spawner) {
        Ok(demo) => demo,
        Err(error) => panic!("cannot start demo: {error}"),
    }
}

#[test]
fn hosted_sandbox_html_matches_crate_constant() {
    assert_eq!(include_str!("../www/sandbox.html"), SANDBOX_HTML);
}

#[test]
fn native_default_agent_does_not_register_broken_run_js_tool() {
    let demo = BrowserAgent::new(Wake::default());
    assert!(demo.is_ok());
    let Ok(mut demo) = demo else { return };
    let has_run_js = demo
        .app
        .world_mut()
        .query::<&ToolDef>()
        .iter(demo.app.world())
        .any(|def| def.0.name == RUN_JS);
    assert!(
        !has_run_js,
        "native BrowserAgent::new must not advertise run_js without a spawner"
    );
}

#[track_caller]
#[expect(clippy::panic, reason = "fail the test if an event batch is invalid")]
fn decode(raw: serde_json::Result<String>) -> Vec<Value> {
    match raw.and_then(|json| serde_json::from_str(&json)) {
        Ok(events) => events,
        Err(error) => panic!("invalid events: {error}"),
    }
}

fn events_of<'a>(events: &'a [Value], kind: &'a str) -> impl Iterator<Item = &'a Value> {
    events
        .iter()
        .filter(move |event| event.get("type") == Some(&json!(kind)))
}

fn matching_text(events: &[Value], kind: &str, pattern: &str) -> bool {
    events_of(events, kind).any(|event| {
        event
            .get("data")
            .and_then(Value::as_str)
            .is_some_and(|text| text.contains(pattern))
    })
}

#[track_caller]
#[expect(
    clippy::panic,
    reason = "fail the test if the fixture has no conversation"
)]
fn history(demo: &BrowserAgent) -> &Conversation {
    match demo.app.world().get(demo.agent()) {
        Some(history) => history,
        None => panic!("demo conversation missing"),
    }
}

#[test]
fn commands_go_through_gate_and_clear_only_when_idle() {
    let mut demo = new_agent(Wake::default(), WorkerSpawner::new(Workers(None)));
    let agent = demo.agent();
    let help = decode(demo.step(Some("/help")));
    let unknown = decode(demo.step(Some("/nope")));
    assert!(matching_text(&help, "Notice", "sandbox"));
    assert!(events_of(&unknown, "Recalled").any(|event| {
        event
            .pointer("/data/1")
            .and_then(Value::as_str)
            .is_some_and(|text| text.contains("Unknown command /nope"))
    }));
    // Clearing an already-empty conversation still clears transcript notices/recalls.
    let empty_clear = decode(demo.step(Some("/clear")));
    assert_eq!(events_of(&empty_clear, "Cleared").count(), 1);
    assert!(matching_text(
        &empty_clear,
        "Notice",
        "Notes were preserved"
    ));
    let notes = demo.notes_json().ok();
    if let Some(mut conversation) = demo.app.world_mut().get_mut::<Conversation>(agent) {
        conversation.push(Message::user("history"));
    }
    let turn = demo.app.world_mut().spawn(TurnOf(agent)).id();
    let busy = decode(demo.step(Some("/clear")));
    assert!(matching_text(&busy, "Notice", "turn is in progress"));
    assert!(events_of(&busy, "Cleared").next().is_none());
    assert!(
        history(&demo)
            .entries()
            .any(|entry| entry.message == &Message::user("history"))
    );
    demo.app.world_mut().despawn(turn);
    let clear = decode(demo.step(Some("/clear")));
    assert_eq!(events_of(&clear, "Cleared").count(), 1);
    assert!(matching_text(&clear, "Notice", "Notes were preserved"));
    assert!(history(&demo).messages().is_empty());
    assert_eq!(demo.notes_json().ok(), notes);
}

#[derive(Default)]
struct Probe {
    executing: AtomicBool,
    terminated: AtomicBool,
}

struct Workers(Option<Arc<Probe>>);

impl SpawnWorker for Workers {
    fn spawn(&self, _: &Limits) -> Result<Box<dyn JsWorker>, WorkerError> {
        Ok(Box::new(Worker {
            blocking: self.0.clone(),
            outbound: VecDeque::from([WorkerToHost::Ready]),
            reads: BTreeMap::new(),
        }))
    }
}

struct Worker {
    blocking: Option<Arc<Probe>>,
    outbound: VecDeque<WorkerToHost>,
    reads: BTreeMap<u64, String>,
}

impl Worker {
    fn call(&mut self, id: u64, name: &str, args: Value) {
        self.outbound.push_back(WorkerToHost::CallTool {
            id,
            name: name.into(),
            args,
        });
    }
}

impl JsWorker for Worker {
    fn post(&mut self, message: String) -> Result<(), WorkerError> {
        let message =
            serde_json::from_str(&message).map_err(|e| WorkerError::Start(e.to_string()))?;
        if let Some(probe) = &self.blocking {
            match message {
                HostToWorker::Exec { .. } => probe.executing.store(true, Ordering::Release),
                HostToWorker::Terminate => {
                    self.call(
                        1,
                        "note_write",
                        json!({ "name": "late.txt", "content": "late" }),
                    );
                }
                _ => (),
            }
            return Ok(());
        }
        match message {
            HostToWorker::Exec { .. } => {
                self.call(1, "note_read", json!({ "name": "welcome.txt" }));
                self.call(2, "note_read", json!({ "name": "plan.txt" }));
            }
            HostToWorker::ToolReply {
                id: id @ (1 | 2),
                result: ToolReply::Ok { text },
            } => {
                self.reads.insert(id, text);
                if let (Some(welcome), Some(plan)) = (self.reads.get(&1), self.reads.get(&2)) {
                    let content = format!("{welcome}\n\n{plan}");
                    self.call(
                        3,
                        "note_write",
                        json!({ "name": "summary.txt", "content": content }),
                    );
                }
            }
            HostToWorker::ToolReply {
                id: 3,
                result: ToolReply::Ok { text },
            } => {
                self.outbound.push_back(WorkerToHost::Done {
                    ok: true,
                    value: Some(format!("wrote {text} bytes")),
                    error: None,
                });
            }
            HostToWorker::Terminate => (),
            other => {
                return Err(WorkerError::Start(format!(
                    "unexpected host message: {other:?}"
                )));
            }
        }
        Ok(())
    }

    fn next(&mut self) -> WasmBoxedFuture<'_, Option<String>> {
        match self.outbound.pop_front() {
            Some(message) => Box::pin(future::ready(serde_json::to_string(&message).ok())),
            None => Box::pin(future::pending()),
        }
    }

    fn sleep(&self, _: Duration) -> Result<WasmBoxedFuture<'static, ()>, WorkerError> {
        Ok(Box::pin(future::pending()))
    }

    fn terminate(&mut self) {
        if let Some(probe) = &self.blocking {
            probe.terminated.store(true, Ordering::Release);
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.terminate();
    }
}

fn pump_until(
    demo: &mut BrowserAgent,
    events: &mut Vec<Value>,
    done: impl Fn(&BrowserAgent) -> bool,
) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !done(demo) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
        events.extend(decode(demo.step(None)));
    }
    assert!(done(demo), "condition timed out: {events:?}");
}

fn run_turn(demo: &mut BrowserAgent, prompt: &str) -> Vec<Value> {
    let mut events = decode(demo.step(Some(prompt)));
    pump_until(demo, &mut events, |demo| !demo.is_busy());
    events
}

#[test]
fn successful_turn_reads_writes_and_wakes_the_host() {
    let woke = Arc::new(AtomicBool::new(false));
    let signal = woke.clone();
    let mut demo = new_agent(
        Wake::new(move || signal.store(true, Ordering::Release)),
        WorkerSpawner::new(Workers(None)),
    );
    let events = run_turn(&mut demo, "summarize");
    assert!(woke.load(Ordering::Acquire));
    assert!(matching_text(&events, "User", "summarize"));
    assert!(
        events_of(&events, "ToolCall")
            .any(|event| event.pointer("/data/function/name") == Some(&json!(RUN_JS)))
    );
    assert!(
        events_of(&events, "ToolResult").any(|event| {
            event.pointer("/data/name") == Some(&json!(RUN_JS))
                && event.pointer("/data/is_error").is_none()
        }),
        "{events:?}"
    );
    let notes = &demo.app.world().resource::<Notes>().0;
    assert!(
        ["welcome.txt", "plan.txt", "summary.txt"]
            .iter()
            .all(|name| notes.contains_key(*name)),
        "{notes:?}"
    );
    let (Some(welcome), Some(plan), Some(summary)) = (
        notes.get("welcome.txt"),
        notes.get("plan.txt"),
        notes.get("summary.txt"),
    ) else {
        return;
    };
    assert!(summary.contains(welcome) && summary.contains(plan));
    assert!(matching_text(
        &events,
        "Assistant",
        &format!("wrote {} bytes", summary.len())
    ));
}

#[test]
fn stop_cancels_blocked_worker_without_late_writes_and_allows_follow_up() {
    let probe = Arc::new(Probe::default());
    let mut demo = new_agent(
        Wake::default(),
        WorkerSpawner::new(Workers(Some(probe.clone()))),
    );
    let notes = demo.notes_json().ok();
    let mut events = decode(demo.step(Some("hold this turn")));
    pump_until(&mut demo, &mut events, |_| {
        probe.executing.load(Ordering::Acquire)
    });
    assert!(demo.is_busy());
    let stopped = decode(demo.stop());
    assert!(!demo.is_busy());
    assert!(matching_text(&stopped, "Notice", "Stopped."), "{stopped:?}");
    assert!(
        events_of(&stopped, "ToolResult").any(|event| {
            event.pointer("/data/name") == Some(&json!(RUN_JS))
                && event.pointer("/data/is_error") == Some(&json!(true))
                && event
                    .pointer("/data/content/0/text")
                    .and_then(Value::as_str)
                    .is_some_and(|text| text.to_ascii_lowercase().contains("stop"))
        }),
        "{stopped:?}"
    );
    pump_until(&mut demo, &mut events, |_| {
        probe.terminated.load(Ordering::Acquire)
    });
    events.extend(decode(demo.step(None)));
    assert_eq!(demo.notes_json().ok(), notes);
    demo.app.insert_resource(WorkerSpawner::new(Workers(None)));
    let follow_up = run_turn(&mut demo, "try again");
    assert!(
        matching_text(&follow_up, "Assistant", "run_js returned:"),
        "{follow_up:?}"
    );
    let cleared = decode(demo.step(Some("/clear")));
    assert_eq!(events_of(&cleared, "Cleared").count(), 1);
    assert!(history(&demo).messages().is_empty());
    assert!(
        !demo
            .app
            .world()
            .resource::<Notes>()
            .0
            .contains_key("late.txt")
    );
}

#[test]
fn clear_in_the_completion_frame_discards_the_completed_reply() {
    let mut demo = new_agent(Wake::default(), WorkerSpawner::new(Workers(None)));
    demo.app
        .add_observer(|removed: On<Remove<ActiveTurn>>, mut commands: Commands| {
            commands.trigger(Deliver::new(removed.entity, "/clear", DeliveryMode::Steer));
        });
    let events = run_turn(&mut demo, "clear on completion");
    assert_eq!(events_of(&events, "Cleared").count(), 1, "{events:?}");
    let cleared_pos = events
        .iter()
        .position(|event| event.get("type") == Some(&json!("Cleared")));
    let assistant_after_clear = events
        .iter()
        .skip(cleared_pos.map_or(0, |pos| pos + 1))
        .any(|event| event.get("type") == Some(&json!("Assistant")));
    assert!(!assistant_after_clear, "{events:?}");
    assert!(history(&demo).messages().is_empty());
    assert!(
        demo.app
            .world()
            .resource::<Notes>()
            .0
            .contains_key("summary.txt")
    );
}
