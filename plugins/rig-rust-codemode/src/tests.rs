use std::fs;
use std::path::Path;
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

use rig_core::test_utils::MockCompletionModel;
use rig_ecs::prelude::*;
use rig_harness::prelude::Home;
use rig_harness_test_support::{
    MemoryStore, app_on, calls, connect, run_until, scratch_dir, start_call,
};
use serde_json::json;

use super::*;

#[derive(Deserialize, JsonSchema)]
struct Echo {
    text: String,
}

fn echo(called: On<ToolCalled<Echo>>, mut commands: Commands) {
    commands
        .entity(called.call)
        .insert(Outcome::from(ToolResult::success(
            called.args.text.clone().into(),
        )));
}

#[derive(Component)]
struct HeldEcho;

fn hold_echo(calls: Query<(Entity, &ToolRequest), ReadyToStart>, mut commands: Commands) {
    for (call, request) in &calls {
        if request.call.function.name.as_str() == "echo" {
            commands.spawn((HeldEcho, HoldOf(call)));
        }
    }
}

fn app(root: &Path, model: &MockCompletionModel) -> (App, Receiver<()>, Entity) {
    let (mut app, wake) = app_on(&MemoryStore::default());
    app.insert_resource(RigHome(Home::at(root)))
        .add_plugins((AgentPlugin, SessionLogPlugin, RustCodeModePlugin))
        .add_open_tool("echo", "Echo text.", ToolOptions::default(), echo);
    let agent = match connect(model) {
        Some(connection) => {
            let choice = ModelChoice(connection.spec.reference());
            spawn_root(app.world_mut(), (connection, choice)).id()
        }
        None => spawn_root(app.world_mut(), ()).id(),
    };
    (app, wake, agent)
}

fn no_scratch(root: &Path) -> bool {
    fs::read_dir(root.join("cache/rust-codemode/runs"))
        .is_ok_and(|mut entries| entries.next().is_none())
}

#[test]
fn real_rustc_and_wasmi_run_through_the_open_tool() {
    let root = scratch_dir("rust-codemode-real");
    let (mut app, wake, agent) = app(
        &root,
        &MockCompletionModel::from_stream_turns(
            Vec::<Vec<rig_core::test_utils::MockStreamEvent>>::new(),
        ),
    );
    // Refusal must not depend on these tools being absent from the harness.
    app.add_open_tool("run_js", "Test stand-in.", ToolOptions::default(), echo)
        .add_open_tool("run_steel", "Test stand-in.", ToolOptions::default(), echo);
    app.finish();
    app.update();
    for (code, success, message) in [
        (
            r##"fn main() {
            let source = "hello \"Rig\" 🌱\n";
            let mut map = std::collections::HashMap::new();
            map.insert("key", source);
            let result = call_tool("echo", &format!(r#"{{"text":{}}}"#, json_str(source)));
            match result {
                Ok(text) => assert_eq!(map.get("key"), Some(&text.as_str())),
                Err(error) => panic!("{error}"),
            }
            println!("echo via Harness: {source}");
        }"##,
            true,
            "echo via Harness: hello \"Rig\" 🌱",
        ),
        (
            r#"use std::path::PathBuf;
            let path = PathBuf::from("Cargo.toml");
            let env = "prod";
            let link = 1;
            let feature = true;
            if env != "dev" && feature {
                println!("vars:{}:{link}", path.display());
            }"#,
            true,
            "vars:Cargo.toml:1",
        ),
        (
            r#"let r#use = true; if r#use {} fn main() { println!("ran"); }"#,
            true,
            "ran",
        ),
        (
            r#"fn helper() -> impl std::fmt::Display + use<> { 1u8 } fn main() { let env = helper(); println!("ran:{env}"); }"#,
            true,
            "ran:1",
        ),
        (
            r#"fn main() -> Result<(), &'static str> { Err("main failure") }"#,
            false,
            "main returned an error",
        ),
        (
            r#"fn main() -> Result<(), &'static str> { println!("main success"); Ok(()) }"#,
            true,
            "main success",
        ),
        (
            r#"let x: usize = "not a number";"#,
            false,
            "mismatched types",
        ),
        ("loop {}", false, "fuel budget"),
        (
            "let data = std::hint::black_box(vec![0u8; 64 * 1024 * 1024]); println!(\"{}\", data.len());",
            false,
            "growth",
        ),
        (
            r#"#[inline(never)] fn deep(n: u32) -> u32 {
            if n == 0 { return n; }
            std::hint::black_box(deep(n - 1)) + 1
        } println!("{}", deep(std::hint::black_box(10_000)));"#,
            false,
            "stack",
        ),
        (
            r#"for name in ["run_rust", "run_steel", "run_js"] {
            let answer = call_tool(name, "{}");
            assert!(matches!(answer, Err(ref error) if error.contains("Recursive code-mode")));
        } eprintln!("recursion refused");"#,
            true,
            "recursion refused",
        ),
        (
            r#"print!("output reaches the cap:");
            print!("{}🌱", "x".repeat(64 * 1024 - "output reaches the cap:".len() - 1));
            let large = "tail".repeat(256 * 1024);
            for _ in 0..4 { print!("{large}"); }"#,
            true,
            "output reaches the cap:",
        ),
        (
            r#"panic!("panic from snippet");"#,
            false,
            "panic from snippet",
        ),
    ] {
        let call = start_call(
            app.world_mut(),
            agent,
            (RUN_RUST, "rust"),
            json!({"code": code}),
        )
        .unwrap_or(Entity::PLACEHOLDER);
        run_until(&mut app, &wake, |world| {
            world.get::<Outcome>(call).is_some()
        });
        let result = app.world().get::<Outcome>(call).map(Outcome::tool_result);
        let text = result
            .as_ref()
            .and_then(|result| result.output().as_text())
            .unwrap_or_default();
        assert_eq!(
            result.as_ref().map(ToolResult::is_success),
            Some(success),
            "{text}"
        );
        assert!(text.contains(message), "missing {message:?} in {text:?}");
        assert!(!text.contains(root.to_string_lossy().as_ref()), "{text}");
        if message == "mismatched types" {
            assert!(text.contains("snippet.rs:"), "{text}");
        } else if message == "output reaches the cap:" {
            assert_eq!(text.len(), 64 * 1024 - 1);
            assert!(!text.contains("tail"));
        }
        assert!(no_scratch(&root));
    }
}

#[test]
fn stop_turn_cancels_the_nested_tool_and_its_hold() {
    let root = scratch_dir("rust-codemode-stop");
    let model = MockCompletionModel::from_stream_turns([calls(
        "rust",
        RUN_RUST,
        json!({
            "code": r##"let _ = call_tool("echo", r#"{"text":"wait"}"#);"##,
        }),
    )]);
    let (mut app, wake, agent) = app(&root, &model);
    app.add_systems(AgentPass, hold_echo.in_set(Stage::Gate));
    app.finish();
    app.update();
    app.world_mut()
        .trigger(Deliver::new(agent, "Echo it.", DeliveryMode::Queue));
    run_until(&mut app, &wake, |world| {
        world
            .try_query::<&HeldEcho>()
            .is_some_and(|mut holds| holds.iter(world).next().is_some())
    });
    assert_eq!(
        app.world_mut()
            .query::<&HeldEcho>()
            .iter(app.world())
            .count(),
        1
    );
    app.world_mut().trigger(StopTurn::new(agent));
    app.world_mut().flush();
    assert_eq!(
        app.world_mut()
            .query::<&HeldEcho>()
            .iter(app.world())
            .count(),
        0
    );
    assert_eq!(
        app.world_mut()
            .query::<&ToolRequest>()
            .iter(app.world())
            .count(),
        1
    );
    assert!(no_scratch(&root));
}

#[test]
fn fuel_slices_stop_a_running_guest_on_cancellation() {
    let root = scratch_dir("rust-codemode-slices");
    let (mut app, _, _) = app(
        &root,
        &MockCompletionModel::from_stream_turns(
            Vec::<Vec<rig_core::test_utils::MockStreamEvent>>::new(),
        ),
    );
    app.finish();
    app.update();
    let harness = app.world().resource::<Harness>().clone();
    let (control, stop) = Control::new();
    let wasm = guard::check("loop {}");
    let wasm = match wasm {
        Ok(source) => compile::compile(source, &root.join("cache/rust-codemode/runs"), &control),
        Err(error) => Err(error.into()),
    };
    let wasm = wasm
        .map_err(|error| eprintln!("{error}"))
        .unwrap_or_default();
    assert!(!wasm.is_empty());
    let limits = Limits {
        max_fuel: NonZeroU64::MAX,
        ..Limits::default()
    };
    let (sender, done) = std::sync::mpsc::channel();
    let worker = thread::spawn(move || {
        let _ = sender.send(runtime::execute(
            &wasm,
            harness,
            AgentId::default(),
            limits,
            control,
        ));
    });
    assert!(matches!(
        done.recv_timeout(Duration::from_millis(75)),
        Err(std::sync::mpsc::RecvTimeoutError::Timeout)
    ));
    let start = Instant::now();
    drop(stop);
    let result = done.recv_timeout(Duration::from_millis(250));
    assert!(
        result.as_ref().is_ok_and(|result| result
            .output()
            .as_text()
            .is_some_and(|text| text.contains("cancelled"))),
        "worker did not cancel in {:?}: {result:?}",
        start.elapsed()
    );
    assert!(worker.join().is_ok());
    assert!(no_scratch(&root));
}
