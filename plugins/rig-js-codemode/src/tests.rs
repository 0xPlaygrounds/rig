use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bevy_app::TaskPoolPlugin;
use futures::StreamExt;
use futures::channel::mpsc::{UnboundedReceiver, UnboundedSender, unbounded};
use rig_core::effect::EffectId;
use rig_core::message::{ToolCall, ToolFunction, ToolName};
use rig_ecs::prelude::*;
use serde_json::{Value, json};

use super::*;
use crate::protocol::{HostToWorker, ToolReply};

/// How long a test waits for its run.
const DEADLINE: Duration = Duration::from_secs(10);

/// What the scripted worker answers each message the host posts: the
/// messages it sends back.
type Script = Box<dyn FnMut(&HostToWorker) -> Vec<Value> + Send>;

/// A worker that follows a script instead of running JavaScript.
struct Scripted {
    script: Script,
    sent: UnboundedSender<String>,
    received: UnboundedReceiver<String>,
    terminated: Arc<AtomicBool>,
    times_out: bool,
    booted: Arc<AtomicBool>,
}

impl Scripted {
    /// A worker that said it is ready and answers by `script`; the flag is
    /// set once it is killed.
    fn new(script: Script, times_out: bool) -> (Self, Arc<AtomicBool>) {
        let (sent, received) = unbounded();
        sent.unbounded_send(json!({ "type": "ready" }).to_string())
            .ok();
        let terminated = Arc::new(AtomicBool::new(false));
        let worker = Self {
            script,
            sent,
            received,
            terminated: terminated.clone(),
            times_out,
            booted: Arc::new(AtomicBool::new(false)),
        };
        (worker, terminated)
    }

    /// A worker that never sends `ready`, simulating a missing or blocked sandbox document.
    fn silent() -> (Self, Arc<AtomicBool>) {
        let (sent, received) = unbounded();
        let terminated = Arc::new(AtomicBool::new(false));
        let worker = Self {
            script: Box::new(|_| Vec::new()),
            sent,
            received,
            terminated: terminated.clone(),
            times_out: true,
            booted: Arc::new(AtomicBool::new(true)),
        };
        (worker, terminated)
    }
}

impl JsWorker for Scripted {
    fn post(&mut self, message: String) -> Result<(), WorkerError> {
        let message: HostToWorker = serde_json::from_str(&message)
            .map_err(|error| WorkerError::Start(error.to_string()))?;
        if matches!(message, HostToWorker::Exec { .. }) {
            self.booted.store(true, Ordering::Release);
        }
        for answer in (self.script)(&message) {
            self.sent.unbounded_send(answer.to_string()).ok();
        }
        Ok(())
    }

    fn next(&mut self) -> WasmBoxedFuture<'_, Option<String>> {
        Box::pin(self.received.next())
    }

    fn sleep(&self, _: Duration) -> Result<WasmBoxedFuture<'static, ()>, WorkerError> {
        if self.times_out && self.booted.load(Ordering::Acquire) {
            Ok(Box::pin(futures::future::ready(())))
        } else {
            Ok(Box::pin(futures::future::pending()))
        }
    }

    fn terminate(&mut self) {
        self.terminated.store(true, Ordering::Release);
    }
}

impl Drop for Scripted {
    fn drop(&mut self) {
        self.terminate();
    }
}

/// Hands out one scripted worker.
struct Once(Mutex<Option<Scripted>>);

impl SpawnWorker for Once {
    fn spawn(&self, _: &Limits) -> Result<Box<dyn JsWorker>, WorkerError> {
        let worker = self.0.lock().ok().and_then(|mut worker| worker.take());
        worker
            .map(|worker| Box::new(worker) as Box<dyn JsWorker>)
            .ok_or(WorkerError::Gone)
    }
}

/// Answers an `echo` call at once with its arguments.
fn echo(called: On<ToolCalled<Value>>, mut commands: Commands) {
    let echoed = Outcome::from(ToolResult::success(called.args.to_string().into()));
    commands.entity(called.call).insert_if_new(echoed);
}

/// The result of every effect that settled, by its entity.
#[derive(Resource, Default)]
struct Results(Vec<(Entity, ToolResult)>);

/// A kernel app with code mode within `limits` on `spawner`, the tools `echo`
/// and `hold` (which never answers), and an agent.
fn app_with(spawner: WorkerSpawner, limits: Limits) -> (App, Receiver<()>, Entity) {
    let (sender, wakes) = channel();
    let mut app = App::new();
    app.add_plugins((
        TaskPoolPlugin::default(),
        AgentPlugin,
        JsCodeModePlugin::with_spawner(spawner).with_limits(limits),
    ))
    .insert_resource(Wake::new(move || {
        sender.send(()).ok();
    }))
    .init_resource::<Results>()
    .add_open_tool("echo", "Echo.", ToolOptions::default(), echo)
    .add_open_tool(
        "hold",
        "Hold.",
        ToolOptions::default(),
        |_: On<ToolCalled<Value>>| {},
    )
    .add_observer(
        |settled: On<Add<Settled>>, outcomes: Query<&Outcome>, mut results: ResMut<Results>| {
            if let Ok(outcome) = outcomes.get(settled.entity) {
                results.0.push((settled.entity, outcome.tool_result()));
            }
        },
    );
    app.finish();
    let agent = spawn_root(app.world_mut(), ()).id();
    app.update();
    (app, wakes, agent)
}

/// A kernel app with code mode within `limits` on `worker` (or a failing
/// spawner when `None`).
fn app(worker: Option<Scripted>, limits: Limits) -> (App, Receiver<()>, Entity) {
    app_with(WorkerSpawner::new(Once(Mutex::new(worker))), limits)
}

/// Starts `agent`'s `run_js` call of `code`, as its model call 1 asked.
fn start(app: &mut App, agent: Entity, code: &str) -> Option<Entity> {
    let name = ToolName::new(RUN_JS).ok()?;
    let call = ToolCall::from_wire("js-1", ToolFunction::new(name, json!({ "code": code })));
    let parent = Effect::with_parent_id(Some(EffectId::from_raw(1)));
    let world = app.world_mut();
    Some(
        world
            .spawn((ToolRequest { call }, parent, ForAgent(agent)))
            .id(),
    )
}

/// Runs frames until `done` holds or the deadline passed.
fn run_until(app: &mut App, wakes: &Receiver<()>, done: impl Fn(&mut World) -> bool) {
    let started = Instant::now();
    while started.elapsed() < DEADLINE {
        app.update();
        if done(app.world_mut()) {
            return;
        }
        wakes.recv_timeout(Duration::from_millis(20)).ok();
    }
}

/// The result `call` settled with, as text, and whether it succeeded.
fn settled(world: &World, call: Entity) -> Option<(bool, String)> {
    let results = &world.resource::<Results>().0;
    let (_, result) = results.iter().find(|(entity, _)| *entity == call)?;
    Some((result.is_success(), result.output().render()))
}

/// A program run within `limits` to its end: the call's result and whether
/// its worker was killed.
fn ran_within(
    limits: Limits,
    worker: Scripted,
    terminated: &AtomicBool,
) -> Option<(bool, String, bool)> {
    let (mut app, wakes, agent) = app(Some(worker), limits);
    let call = start(&mut app, agent, "return 1")?;
    run_until(&mut app, &wakes, |world| settled(world, call).is_some());
    let (ok, text) = settled(app.world(), call)?;
    Some((ok, text, terminated.load(Ordering::Acquire)))
}

/// A program run to its end within the default limits.
fn ran(worker: Scripted, terminated: &AtomicBool) -> Option<(bool, String, bool)> {
    ran_within(Limits::default(), worker, terminated)
}

#[test]
fn concurrent_tool_calls_run_on_the_dispatch_path_and_the_value_returns() {
    let offered = Arc::new(Mutex::new(Vec::new()));
    let seen = offered.clone();
    let mut replies = Vec::new();
    let script: Script = Box::new(move |message| match message {
        HostToWorker::Exec { tools, .. } => {
            if let Ok(mut seen) = seen.lock() {
                seen.clone_from(tools);
            }
            vec![
                json!({ "type": "log", "text": "starting" }),
                json!({ "type": "call_tool", "id": 1, "name": "echo", "args": { "n": 1 } }),
                json!({ "type": "call_tool", "id": 2, "name": "echo", "args": { "n": 2 } }),
            ]
        }
        HostToWorker::ToolReply {
            id,
            result: ToolReply::Ok { text },
        } => {
            replies.push((*id, text.clone()));
            if replies.len() < 2 {
                return Vec::new();
            }
            replies.sort();
            let value: Vec<&str> = replies.iter().map(|(_, text)| text.as_str()).collect();
            vec![json!({ "type": "done", "ok": true, "value": value.join("|"), "error": null })]
        }
        _ => Vec::new(),
    });
    let (worker, terminated) = Scripted::new(script, false);
    let ran = ran(worker, &terminated);
    assert!(ran.is_some(), "the run settled");
    let Some((ok, text, killed)) = ran else {
        return;
    };
    assert!(ok, "{text}");
    assert!(
        text.contains("Logged:\nstarting\n\n{\"n\":1}|{\"n\":2}"),
        "{text}"
    );
    assert!(killed, "the worker is killed once the program ended");
    let offered = offered
        .lock()
        .map(|tools| tools.clone())
        .unwrap_or_default();
    assert_eq!(offered, ["echo", "hold"]);
}

#[test]
fn a_forged_call_id_stops_the_run_and_kills_the_worker() {
    let script: Script = Box::new(|message| match message {
        HostToWorker::Exec { .. } => vec![
            json!({ "type": "call_tool", "id": 1, "name": "echo", "args": {} }),
            json!({ "type": "call_tool", "id": 1, "name": "echo", "args": {} }),
        ],
        _ => Vec::new(),
    });
    let (worker, terminated) = Scripted::new(script, false);
    let ran = ran(worker, &terminated);
    assert!(ran.is_some(), "the run settled");
    let Some((ok, text, killed)) = ran else {
        return;
    };
    assert!(
        !ok && text.contains("tool call id 1 does not follow 1"),
        "{text}"
    );
    assert!(killed);
}

#[test]
fn a_program_past_its_deadline_is_stopped() {
    let (worker, terminated) = Scripted::new(Box::new(|_| Vec::new()), true);
    let ran = ran(worker, &terminated);
    assert!(ran.is_some(), "the run settled");
    let Some((ok, text, killed)) = ran else {
        return;
    };
    assert!(!ok && text.contains("ran for more than 60000 ms"), "{text}");
    assert!(killed);
}

#[test]
fn a_run_past_its_deadline_accepts_no_late_completion_though_the_timer_is_late() {
    // Booted in time, the program outlasts its timeout; the timer never
    // fires, so only the elapsed-time guard can stop the late `done`.
    let script: Script = Box::new(|message| match message {
        HostToWorker::Exec { .. } => {
            std::thread::sleep(Duration::from_millis(40));
            vec![json!({ "type": "done", "ok": true, "value": "ran", "error": null })]
        }
        _ => Vec::new(),
    });
    let (worker, terminated) = Scripted::new(script, false);
    let limits = Limits {
        timeout: Duration::from_millis(20),
        ..Limits::default()
    };
    let ran = ran_within(limits, worker, &terminated);
    assert!(ran.is_some(), "the run settled");
    let Some((ok, text, killed)) = ran else {
        return;
    };
    assert!(!ok && text.contains("ran for more than 20 ms"), "{text}");
    assert!(killed);
}

#[test]
fn a_boot_past_its_deadline_starts_no_work_though_the_timer_is_late() {
    let script: Script = Box::new(|message| match message {
        HostToWorker::Exec { .. } => {
            vec![json!({ "type": "done", "ok": true, "value": "ran", "error": null })]
        }
        _ => Vec::new(),
    });
    let (worker, terminated) = Scripted::new(script, false);
    let limits = Limits {
        timeout: Duration::ZERO,
        ..Limits::default()
    };
    let ran = ran_within(limits, worker, &terminated);
    assert!(ran.is_some(), "the run settled");
    let Some((ok, text, killed)) = ran else {
        return;
    };
    assert!(!ok && text.contains("did not start within 0 ms"), "{text}");
    assert!(killed);
}

#[test]
fn a_worker_that_never_sends_ready_fails_with_boot_timeout() {
    let (worker, terminated) = Scripted::silent();
    let ran = ran(worker, &terminated);
    assert!(ran.is_some(), "the run settled");
    let Some((ok, text, killed)) = ran else {
        return;
    };
    assert!(
        !ok && text.contains("did not start within 5000 ms"),
        "{text}"
    );
    assert!(killed);
}

#[test]
fn a_settled_call_lets_go_of_its_run() {
    let (mut app, _, _) = app(None, Limits::default());
    let (stop, mut stopped) = oneshot::channel::<()>();
    let world = app.world_mut();
    let call = world.spawn(JsRun { _stop: stop }).id();
    world.entity_mut(call).insert(Settled);
    world.flush();
    assert!(world.get::<JsRun>(call).is_none(), "the run is dropped");
    assert!(stopped.try_recv().is_err(), "the run's stop fired");
}

#[test]
fn ending_the_call_kills_the_worker_and_ends_its_open_tool_call() {
    let script: Script = Box::new(|message| match message {
        HostToWorker::Exec { .. } => {
            vec![json!({ "type": "call_tool", "id": 1, "name": "hold", "args": {} })]
        }
        _ => Vec::new(),
    });
    let (worker, terminated) = Scripted::new(script, false);
    let (mut app, wakes, agent) = app(Some(worker), Limits::default());
    let call = start(&mut app, agent, "await tools.hold()");
    assert!(call.is_some());
    let Some(call) = call else { return };
    let held = |world: &mut World| {
        let mut calls = world.query::<(&ToolRequest, &ChildOf)>();
        calls.iter(world).any(|(request, parent)| {
            request.call.function.name.as_str() == "hold" && parent.parent() == call
        })
    };
    run_until(&mut app, &wakes, held);
    assert!(held(app.world_mut()), "the program's tool call is open");
    app.world_mut()
        .entity_mut(call)
        .insert(Outcome::refused("stopped"));
    run_until(&mut app, &wakes, |world| {
        !held(world) && terminated.load(Ordering::Acquire)
    });
    assert!(
        !held(app.world_mut()),
        "the open tool call ended with its parent"
    );
    assert!(terminated.load(Ordering::Acquire), "the worker was killed");
}

#[test]
fn sandbox_html_embeds_csp_and_relay_safely() {
    assert!(SANDBOX_HTML.contains(SANDBOX_CSP));
    assert!(SANDBOX_HTML.contains(SANDBOX_RELAY));
    assert!(
        SANDBOX_RELAY.contains("window.origin !== \"null\""),
        "sandbox_relay.js must refuse unsandboxed framing"
    );
    assert!(
        !SANDBOX_RELAY.to_ascii_lowercase().contains("</script"),
        "sandbox_relay.js must not contain a closing script tag"
    );
}

#[test]
fn validate_sandbox_url_accepts_relative_and_http_urls_only() {
    for good in [
        "./sandbox.html",
        "/assets/sandbox.html",
        "sandbox.html?v=1",
        "http://127.0.0.1:8081/sandbox.html",
        "https://sandbox.example.com/rig/sandbox.html",
    ] {
        assert_eq!(validate_sandbox_url(good), Ok(good), "{good}");
    }
    for bad in [
        "",
        " ./sandbox.html",
        "./sandbox.html\n",
        "//evil.example/sandbox.html",
        r"/\evil.example/sandbox.html",
        r"\\evil.example/sandbox.html",
        "http://",
        "https://",
        "http:///sandbox.html",
        "http://?q=1",
        "javascript:alert(1)",
        "data:text/html,<script>alert(1)</script>",
        "blob:https://example.com/123",
        "about:blank",
        "http:missing-slashes",
    ] {
        assert!(
            matches!(validate_sandbox_url(bad), Err(WorkerError::Start(_))),
            "{bad:?}"
        );
    }
}

#[test]
fn a_late_done_after_the_deadline_cannot_win_over_timeout() {
    struct LateDone {
        step: u8,
        terminated: Arc<AtomicBool>,
    }

    impl JsWorker for LateDone {
        fn post(&mut self, _: String) -> Result<(), WorkerError> {
            Ok(())
        }

        fn next(&mut self) -> WasmBoxedFuture<'_, Option<String>> {
            let step = self.step;
            self.step = self.step.saturating_add(1);
            Box::pin(async move {
                match step {
                    0 => Some(json!({ "type": "ready" }).to_string()),
                    1 => {
                        std::thread::sleep(Duration::from_millis(25));
                        Some(
                            json!({ "type": "done", "ok": true, "value": "late", "error": null })
                                .to_string(),
                        )
                    }
                    _ => None,
                }
            })
        }

        fn sleep(&self, _: Duration) -> Result<WasmBoxedFuture<'static, ()>, WorkerError> {
            Ok(Box::pin(futures::future::pending()))
        }

        fn terminate(&mut self) {
            self.terminated.store(true, Ordering::Release);
        }
    }

    struct LateSpawner(Mutex<Option<LateDone>>);
    impl SpawnWorker for LateSpawner {
        fn spawn(&self, _: &Limits) -> Result<Box<dyn JsWorker>, WorkerError> {
            self.0
                .lock()
                .ok()
                .and_then(|mut worker| worker.take())
                .map(|worker| Box::new(worker) as Box<dyn JsWorker>)
                .ok_or_else(|| WorkerError::Start("already spawned".to_owned()))
        }
    }

    let terminated = Arc::new(AtomicBool::new(false));
    let worker = LateDone {
        step: 0,
        terminated: terminated.clone(),
    };
    let limits = Limits {
        timeout: Duration::from_millis(10),
        ..Limits::default()
    };
    let (mut app, wakes, agent) = app(None, limits);
    app.insert_resource(WorkerSpawner::new(LateSpawner(Mutex::new(Some(worker)))));
    let call = start(&mut app, agent, "return 'late'");
    assert!(call.is_some());
    let Some(call) = call else { return };
    run_until(&mut app, &wakes, |world| settled(world, call).is_some());
    let result = settled(app.world(), call);
    assert!(
        result
            .as_ref()
            .is_some_and(|(ok, text)| !ok && text.contains("ran for more than 10 ms")),
        "{result:?}"
    );
    assert!(terminated.load(Ordering::Acquire));
}

#[test]
fn an_already_cancelled_run_never_spawns_a_worker() {
    struct RecordSpawn(Arc<AtomicBool>);
    impl SpawnWorker for RecordSpawn {
        fn spawn(&self, _: &Limits) -> Result<Box<dyn JsWorker>, WorkerError> {
            self.0.store(true, Ordering::Release);
            Err(WorkerError::Start("should not spawn".to_owned()))
        }
    }

    let (app, _, _) = app(None, Limits::default());
    let caller = app.world().resource::<AgentCaller>().clone();
    let spawned = Arc::new(AtomicBool::new(false));
    let spawner = WorkerSpawner::new(RecordSpawn(spawned.clone()));
    let (stop, stopped) = oneshot::channel();
    drop(stop);
    let bridge = Bridge::new(Limits::default(), "return 1".to_owned(), Vec::new());
    let result = futures::executor::block_on(run(
        spawner,
        Limits::default().max_output_bytes,
        bridge,
        caller,
        AgentId("a".to_owned()),
        stopped,
    ));
    assert!(!result.is_success());
    assert!(!spawned.load(Ordering::Acquire), "spawner was never called");
}

#[test]
fn early_failures_obey_max_output_bytes() {
    let limits = Limits {
        max_output_bytes: 0,
        ..Limits::default()
    };
    let (mut app, wakes, agent) = app(None, limits);
    let call = start(&mut app, agent, "return 1");
    assert!(call.is_some());
    let Some(call) = call else { return };
    run_until(&mut app, &wakes, |world| settled(world, call).is_some());
    let result = settled(app.world(), call);
    assert_eq!(result, Some((false, String::new())));
}
