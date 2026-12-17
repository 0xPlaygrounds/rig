use std::path::Path;
use std::sync::mpsc::Receiver;

use rig_core::Model;
use rig_core::test_utils::{MockRuntime, MockScript};
use rig_ecs::prelude::*;
use rig_harness::prelude::Home;
use rig_harness_test_support::{MemoryStore, app_on, calls, connect, scratch_dir, start_call};
use serde_json::{Value, json};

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

fn app(root: &Path, model: &Model<MockScript, MockRuntime>) -> (App, Receiver<()>, Entity) {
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

/// What `program` with `args` printed and how it ended.
fn command_output(program: &str, args: &[&str]) -> Option<std::process::Output> {
    let mut command = std::process::Command::new(program);
    command.args(args);
    rig_tools::process::Process::start(command, rig_tools::process::Spawn::default())
        .and_then(|process| process.output(None))
        .ok()
}

/// Runs `app` until `done`, for as long as a cold build of a program's
/// dependencies may take on a slow machine: the shared helper's deadline
/// is for work that does not compile crates.
fn run_until(app: &mut App, wakes: &Receiver<()>, done: impl Fn(&World) -> bool) {
    let started = std::time::Instant::now();
    while !done(app.world()) && started.elapsed() < std::time::Duration::from_secs(300) {
        app.update();
        wakes
            .recv_timeout(std::time::Duration::from_millis(100))
            .ok();
    }
}

fn no_model() -> Model<MockScript, MockRuntime> {
    Model::from_stream_turns(Vec::<Vec<rig_core::test_utils::MockStreamEvent>>::new())
}

/// The answer to a `cargo` call of `args`: whether it succeeded, and its text.
fn ran(app: &mut App, wake: &Receiver<()>, agent: Entity, args: Value) -> (bool, String) {
    let call =
        start_call(app.world_mut(), agent, (CARGO, "rust"), args).unwrap_or(Entity::PLACEHOLDER);
    run_until(app, wake, |world| world.get::<Outcome>(call).is_some());
    let result = app.world().get::<Outcome>(call).map(Outcome::tool_result);
    let text = result
        .as_ref()
        .map(|result| result.output().render())
        .unwrap_or_default();
    (result.is_some_and(|result| result.is_success()), text)
}

fn utility(root: &Path, source: &str) -> Value {
    let workspace = root.join("rust");
    assert!(project::initialize(&workspace).is_ok());
    assert!(std::fs::write(workspace.join("src/bin/probe.rs"), source).is_ok());
    json!({"project":"home","args":["run","--offline","--bin","probe"]})
}

#[test]
fn focus_guest_rejects_stale_selections_and_uses_the_current_call_base() {
    let root = scratch_dir("focus-guest");
    let (mut app, wake, agent) = app(&root, &no_model());
    app.add_open_tool(
        "focus_memory",
        "Test selection.",
        ToolOptions::default(),
        |called: On<ToolCalled<Value>>, mut commands: Commands| {
            let text = if called.args == json!({"op":"read"}) {
                json!({"selection_version":"new","base":"current"}).to_string()
            } else if called.args == json!({"op":"set","base":"current","hide":[2]}) {
                "proposed".to_owned()
            } else {
                "unexpected arguments".to_owned()
            };
            commands
                .entity(called.call)
                .insert(Outcome::from(ToolResult::success(text.into())));
        },
    );
    app.finish();
    app.update();
    utility(&root, include_str!("../guest/focus.rs"));
    let request = |version: &str| json!({"project":"home","args":["run","--offline","--bin","probe","--","set",version,"2"]});
    let (ok, text) = ran(&mut app, &wake, agent, request("old"));
    assert!(!ok && text.contains("selection changed"), "{text}");
    let (ok, text) = ran(&mut app, &wake, agent, request("new"));
    assert!(ok && text.contains("proposed"), "{text}");
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn cargo_uses_the_selected_project_and_literal_arguments() {
    let root = scratch_dir("rust-codemode-cargo");
    let (mut app, wake, agent) = app(&root, &no_model());
    assert!(std::fs::create_dir_all(root.join("src")).is_ok());
    assert!(
        std::fs::write(
            root.join("Cargo.toml"),
            "[workspace]\n[package]\nname='caller'\nversion='0.1.0'\n"
        )
        .is_ok()
    );
    assert!(std::fs::create_dir(root.join(".cargo")).is_ok());
    assert!(
        std::fs::write(
            root.join(".cargo/config.toml"),
            "[env]\nRIG_PROBE_LABEL = 'local'\n"
        )
        .is_ok()
    );
    let source = r#"fn main() {
        assert!(std::env::var_os("RIG_TOOL_SOCKET").is_none());
        println!("{}: {}", env!("RIG_PROBE_LABEL"), std::env::args().nth(1).unwrap());
    }"#;
    assert!(std::fs::write(root.join("src/main.rs"), source).is_ok());
    app.insert_resource(ProjectRoot(root.clone()))
        .insert_resource(RunTools::new([CARGO]));
    app.finish();
    app.update();
    let (ok, text) = ran(
        &mut app,
        &wake,
        agent,
        json!({"args":["run","--offline","--","a b '$HOME; *"]}),
    );
    assert!(ok && text.contains("local: a b '$HOME; *"), "{text}");
    let (ok, text) = ran(
        &mut app,
        &wake,
        agent,
        json!({"args":["check","--offline","--bin","missing"]}),
    );
    assert!(!ok && text.contains("missing"), "{text}");
    let consumer = utility(
        &root,
        r#"fn main() -> Result<(), Box<dyn std::error::Error>> {
            assert!(std::fs::read_to_string("Cargo.toml")?.contains("caller"));
            let label = "project";
            match rig_host::call_tool("echo", rig_host::json!({"text": label})) {
                Ok(answer) => println!("{label}: echo returned {answer}"),
                Err(rig_host::ToolError::Failed(_)) => println!("{label}: echo refused"),
                Err(error) => return Err(error.into()),
            }
            Ok(())
        }"#,
    );
    assert!(
        std::fs::write(
            root.join("rust/build.rs"),
            r#"fn main(){assert!(std::env::var_os("RIG_TOOL_SOCKET").is_none());}"#
        )
        .is_ok()
    );
    let (ok, text) = ran(&mut app, &wake, agent, consumer.clone());
    assert!(ok && text.contains("project: echo refused"), "{text}");
    app.world_mut().remove_resource::<RunTools>();
    app.update();
    let (ok, text) = ran(&mut app, &wake, agent, consumer);
    assert!(
        ok && text.contains("project: echo returned project"),
        "{text}"
    );
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn ambiguous_or_empty_requests_are_rejected_before_execution() {
    let root = scratch_dir("rust-codemode-invalid");
    let (mut app, wake, agent) = app(&root, &no_model());
    app.finish();
    app.update();
    for request in [
        json!({"args":[]}),
        json!({"project":"home","args":["run"]}),
        json!({"project":"home","args":["add","--manifest-path=other","itoa"]}),
        json!({"project":"home","args":["-C","..","build"]}),
    ] {
        let (ok, text) = ran(&mut app, &wake, agent, request);
        assert!(!ok, "{text}");
    }
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn real_cargo_builds_and_runs_programs_that_call_rig_tools() {
    let root = scratch_dir("rust-codemode-real");
    let (mut app, wake, agent) = app(&root, &no_model());
    // Every HostsProgram tool is refused to a program, centrally.
    app.add_program_tool("run_js", "Test stand-in.", ToolOptions::default(), echo);
    app.finish();
    app.update();

    // A fallible main with `?`, tool calls and threads.
    let (ok, text) = ran(
        &mut app,
        &wake,
        agent,
        utility(
            &root,
            r#"
            fn main() -> Result<(), Box<dyn std::error::Error>> {
                let calls = rig_host::parallel([0, 1, 2, 3], |n| {
                    rig_host::call_tool("echo", rig_host::json!({"text": format!("hi 🌱 {n}")}))
                });
                let texts = calls.into_iter().collect::<Result<Vec<_>, _>>()?;

                println!("{} {}", texts.join(","), 42);
                let [refused, good] = rig_host::parallel(["run_js", "echo"], |name| {
                    rig_host::call_tool(name, rig_host::json!({"text": "still ran"}))
                });
                println!("{}", good?);
                eprintln!("{}", refused.map_err(|error| error.to_string()).unwrap_err());
                Ok(())
            }
            "#,
        ),
    );
    assert!(ok, "{text}");
    assert!(
        text.contains("hi 🌱 0,hi 🌱 1,hi 🌱 2,hi 🌱 3 42"),
        "{text}"
    );
    assert!(
        text.contains("recursive code-mode") && text.contains("still ran"),
        "{text}"
    );
    assert!(text.contains("[exit code 0]"), "{text}");

    let (ok, text) = ran(&mut app, &wake, agent, {
        utility(
            &root,
            r#"fn main() -> std::io::Result<()> {
                let mut input = String::new();
                std::io::stdin().read_line(&mut input)?;
                println!("{}: {input}", std::env::args().nth(1).unwrap());
                Ok(())
            }"#,
        );
        json!({"project":"home","args":["run", "--bin=probe", "--", "$HOME ' *"],"stdin":"literal input"})
    });
    assert!(ok && text.contains("$HOME ' *: literal input"), "{text}");

    // A main that fails fails the call, with what it printed.
    let (ok, text) = ran(
        &mut app,
        &wake,
        agent,
        utility(
            &root,
            r#"fn main() -> Result<(), Box<dyn std::error::Error>> {
            rig_host::call_tool("echo", rig_host::json!({"text":"private argument"}))?;
            assert!(rig_host::call_tool("run_js", rig_host::json!({})).is_err());
            println!("before");
            Err("main failed".into())
        }"#,
        ),
    );
    assert!(
        !ok && text.contains("before") && text.contains("main failed"),
        "{text}"
    );
    assert!(text.contains("[exit code 1]"), "{text}");
    assert!(text.contains("requests attempted: 2"), "{text}");
    assert!(
        text.contains("1 successful, 1 unsuccessful, 0 unconfirmed"),
        "{text}"
    );
    assert!(!text.contains("private argument"), "{text}");

    // A program that does not build answers with cargo's errors.
    let (ok, text) = ran(
        &mut app,
        &wake,
        agent,
        utility(&root, "fn main() { let x: usize = \"no\"; }"),
    );
    assert!(
        !ok && text.contains("did not build") && text.contains("mismatched types"),
        "{text}"
    );

    // A program past its timeout is stopped.
    let (ok, text) = ran(&mut app, &wake, agent, {
        utility(
            &root,
            "fn main() { std::thread::sleep(std::time::Duration::from_secs(60)); }",
        );
        json!({"project":"home","args":["run","--bin","probe"],"timeout_secs":5})
    });
    assert!(!ok && text.contains("timed out"), "{text}");
    assert!(!text.contains("python3"), "{text}");

    // A build target named in cargo's environment puts the program
    // elsewhere, and the user's own flags reach the build.
    let host = command_output("rustc", &["-vV"])
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .and_then(|text| {
            text.lines()
                .find_map(|line| line.strip_prefix("host: ").map(str::to_owned))
        });
    assert!(host.is_some(), "rustc names its host");
    let processes = app.world().resource::<Processes>().clone();
    processes.set(
        processes
            .launcher()
            .with_env("CARGO_BUILD_TARGET", host.unwrap_or_default())
            .with_env("RUSTFLAGS", "--cfg rig_cargo_test"),
    );
    let (ok, text) = ran(
        &mut app,
        &wake,
        agent,
        utility(
            &root,
            "fn main() { if cfg!(rig_cargo_test) { println!(\"built with the user's flags\"); } }",
        ),
    );
    assert!(ok && text.contains("built with the user's flags"), "{text}");
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn build_diagnostics_and_execution_output_spill_separately() {
    let root = scratch_dir("rust-codemode-spill");
    let (mut app, wake, agent) = app(&root, &no_model());
    app.insert_resource(Scratch(Some(root.clone())));
    app.world_mut()
        .entity_mut(agent)
        .insert(ToolAccess::only([CARGO]));
    app.finish();
    app.update();
    // The fixture needs a successful build with a warning even under CI's -D warnings.
    let processes = app.world().resource::<Processes>().clone();
    processes.set(
        processes
            .launcher()
            .with_env("CARGO_ENCODED_RUSTFLAGS", "--force-warn=deprecated"),
    );
    let (ok, text) = ran(&mut app, &wake, agent, {
        utility(
            &root,
            r#"
            #[deprecated(note = "use the new function")]
            fn old() {}
            fn main() {
                old();
                for i in 0..500 { println!("row {i}"); }
            }
        "#,
        );
        json!({"project":"home","args":["run","--bin","probe"],"max_output_bytes":128})
    });
    assert!(ok && text.contains("[exit code 0]"), "{text}");
    assert!(!text.contains("row 250"), "{text}");
    assert!(
        !text.contains("`read`") && !text.contains("`shell`"),
        "{text}"
    );
    let paths: Vec<_> = text
        .lines()
        .filter_map(|line| {
            line.strip_suffix(']')?
                .split_once("; full output: ")
                .map(|(_, path)| path)
        })
        .collect();
    assert_eq!(paths.len(), 2, "{text}");
    let [build, execution] = paths.as_slice() else {
        return;
    };
    assert_ne!(build, execution);
    // Use only what the guest sees. No read tool, directory scan or replay.
    let (ok, recovered) = ran(&mut app, &wake, agent, {
        utility(
            &root,
            r#"fn main() -> std::io::Result<()> {
            let mut paths = std::env::args_os().skip(1);
            let diagnostics = std::fs::read_to_string(paths.next().unwrap())?;
            assert!(diagnostics.contains("use the new function") && diagnostics.contains("probe.rs:"));
            let output = std::fs::read_to_string(paths.next().unwrap())?;
            assert_eq!(output.lines().count(), 500);
            println!("{} / {}", output.lines().nth(250).unwrap(), output.lines().last().unwrap());
            Ok(())
        }"#,
        );
        json!({"project":"home","args":["run","--bin","probe","--",build,execution]})
    });
    assert!(ok && recovered.contains("row 250 / row 499"), "{recovered}");
    let _ = std::fs::remove_dir_all(root);
}

fn assert_stopped(pid_file: &Path) {
    // The program itself is gone, within the stop's grace.
    let pid = std::fs::read_to_string(pid_file).unwrap_or_default();
    let pid = pid.trim();
    assert!(!pid.is_empty(), "the program wrote its pid");
    let alive =
        || command_output("kill", &["-0", pid]).is_some_and(|output| output.status.success());
    let stopped = std::time::Instant::now();
    while alive() && stopped.elapsed() < std::time::Duration::from_secs(5) {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert!(!alive(), "the program {pid} outlived the stop");
}

#[test]
fn stop_during_build_does_not_start_the_guest() {
    let root = scratch_dir("rust-codemode-stop-build");
    let pid = root.join("pid");
    let model = Model::from_stream_turns([calls("rust", CARGO, utility(&root, "fn main() {}"))]);
    let (mut app, wake, agent) = app(&root, &model);
    let processes = app.world().resource::<Processes>();
    processes.set(
        processes
            .launcher()
            .with_env("PROBE_PID", pid.as_os_str())
            .wrapped([
                "sh",
                "-c",
                r#"test "$0" = cargo || exit 1; echo $$ > "$PROBE_PID"; exec sleep 60"#,
            ]),
    );
    app.finish();
    app.update();
    app.world_mut()
        .trigger(Deliver::new(agent, "Build.", DeliveryMode::Queue));
    let start = std::time::Instant::now();
    run_until(&mut app, &wake, |_| {
        pid.metadata().is_ok_and(|m| m.len() > 0) || start.elapsed() > Duration::from_secs(10)
    });
    app.world_mut().trigger(StopTurn::new(agent));
    app.world_mut().flush();
    assert_stopped(&pid);
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    let lease = futures::executor::block_on(project::acquire(&root.join("rust"), Some(deadline)));
    assert!(lease.is_ok(), "stopped build kept the workspace lock");
    assert!(!root.join("cache/rust-codemode/runs").exists());
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn stop_turn_ends_the_program_and_its_waiting_tool_call() {
    let root = scratch_dir("rust-codemode-stop");
    let pid_file = root.join("pid");
    let code = format!(
        r#"fn main() -> std::io::Result<()> {{
            std::fs::write({:?}, std::process::id().to_string())?;
            let _ = rig_host::call_tool("echo", rig_host::json!({{"text": "wait"}}));
            std::thread::sleep(std::time::Duration::from_secs(60));
            Ok(())
        }}"#,
        pid_file.to_string_lossy()
    );
    let model = Model::from_stream_turns([calls("rust", CARGO, utility(&root, &code))]);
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
    let held = |app: &mut App| {
        app.world_mut()
            .query::<&HeldEcho>()
            .iter(app.world())
            .count()
    };
    assert_eq!(held(&mut app), 1);
    app.world_mut().trigger(StopTurn::new(agent));
    app.world_mut().flush();
    assert_eq!(held(&mut app), 0);
    assert_stopped(&pid_file);
    // The nested call ended with the cargo call; only that one is left.
    assert_eq!(
        app.world_mut()
            .query::<&ToolRequest>()
            .iter(app.world())
            .count(),
        1
    );
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn home_run_separates_program_arguments_from_cargo_options() {
    let args = [
        "run",
        "--bin=probe",
        "--",
        "--manifest-path",
        "a b",
        "--",
        "",
    ]
    .map(String::from);
    let call = home_command(args.into());
    assert!(matches!(call, Ok(HomeCommand::Run { name, flags, args })
        if name == "probe" && flags.last().is_some_and(|f| f == "--bin=probe")
            && args == ["--manifest-path", "a b", "--", ""]));
    for conflict in [
        "--config=x",
        "--target-dir=x",
        "--bin=second",
        "--test",
        "--example=demo",
        "--bench=measure",
        "--benches",
        "--examples",
        "--lib",
        "--message-format=json",
    ] {
        assert!(home_command(["run", "--bin=probe", conflict].map(String::from).into()).is_err());
    }
}

#[test]
fn two_homes_ignore_a_shared_target_and_keep_their_own_binaries() {
    let root = scratch_dir("cargo-separate-homes");
    let shared = root.join("shared");
    for name in ["first", "second", "first"] {
        let home = root.join(name);
        let request = if home.exists() {
            json!({"project":"home","args":["run","--offline","--bin","probe"]})
        } else {
            utility(
                &home,
                &format!("fn main() {{ println!(\"from {name}\"); }}"),
            )
        };
        let (mut app, wake, agent) = app(&home, &no_model());
        let processes = app.world().resource::<Processes>();
        processes.set(processes.launcher().with_env("CARGO_TARGET_DIR", &shared));
        app.finish();
        app.update();
        let (ok, text) = ran(&mut app, &wake, agent, request);
        assert!(
            ok && text.contains(&format!("from {name}")) && text.contains("entry at launch:"),
            "{text}"
        );
        assert!(home.join("rust/target").is_dir() && !shared.exists());
    }
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn file_services_stay_caller_only_in_either_registration_order() {
    use rig_basics::coding_tools::ReadTool;
    for first in [true, false] {
        let (mut app, wake) = app_on(&MemoryStore::default());
        app.insert_resource(rig_harness::prelude::Settings::from_toml(
            "[rust_codemode]\nfile_services=true",
        ))
        .add_plugins((AgentPlugin, SessionLogPlugin));
        if first {
            app.add_plugins((ReadTool, RustCodeModePlugin));
        } else {
            app.add_plugins((RustCodeModePlugin, ReadTool));
        }
        let worker = spawn_root(
            app.world_mut(),
            (ToolAccess::only([CARGO, "read"]), NoProgramTools),
        )
        .id();
        app.finish();
        app.update();
        let world = app.world_mut();
        let reads: Vec<_> = world
            .query::<(&ToolDef, Has<CallerOnly>)>()
            .iter(world)
            .filter_map(|(d, hidden)| (d.0.name.as_str() == "read").then_some(hidden))
            .collect();
        assert_eq!(reads, [true]);
        for (name, args) in [
            ("read", json!({"path":"Cargo.toml"})),
            (CARGO, json!({"args":["--version"]})),
        ] {
            let call = start_call(app.world_mut(), worker, (name, name), args)
                .unwrap_or(Entity::PLACEHOLDER);
            run_until(&mut app, &wake, |w| w.get::<Outcome>(call).is_some());
            assert!(
                app.world()
                    .get::<Outcome>(call)
                    .is_some_and(|out| !out.tool_result().is_success())
            );
        }
    }
}

#[test]
fn file_services_require_a_grant_and_return_typed_images_only_through_cargo() {
    let root = scratch_dir("cargo-file-services");
    let (mut app, wake) = app_on(&MemoryStore::default());
    app.insert_resource(RigHome(Home::at(&root)))
        .insert_resource(ProjectRoot(root.clone()))
        .insert_resource(rig_harness::prelude::Settings::from_toml(
            "[rust_codemode]\nfile_services=true",
        ))
        .add_plugins((AgentPlugin, SessionLogPlugin, RustCodeModePlugin));
    let agent = spawn_root(app.world_mut(), ToolAccess::only([CARGO, "read"])).id();
    app.finish();
    app.update();
    let image = "logo.png";
    use rig_core::message::{DocumentSourceKind, ImageMediaType};
    // A one-pixel grayscale PNG.
    let png = [
        137u8, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0, 0, 0, 1, 8,
        0, 0, 0, 0, 58, 126, 155, 85, 0, 0, 0, 10, 73, 68, 65, 84, 120, 156, 99, 96, 0, 0, 0, 2, 0,
        1, 72, 175, 164, 113, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
    ];
    let data = DocumentSourceKind::Base64("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA6fptVAAAACklEQVR4nGNgAAAAAgABSK+kcQAAAABJRU5ErkJggg==".into());
    assert!(std::fs::write(root.join(image), png).is_ok());
    let direct = start_call(
        app.world_mut(),
        agent,
        ("read", "direct"),
        json!({"path":image}),
    )
    .unwrap_or(Entity::PLACEHOLDER);
    run_until(&mut app, &wake, |world| {
        world.get::<Outcome>(direct).is_some()
    });
    assert!(
        app.world()
            .get::<Outcome>(direct)
            .is_some_and(|out| !out.tool_result().is_success())
    );
    let source = format!(
        "{}\nuse rig_host::serde_json;",
        include_str!("../guest/files.rs")
    );
    utility(&root, &source);
    let request =
        json!({"project":"home","args":["run","--offline","--bin","probe","--","image",image]});
    let call = start_call(app.world_mut(), agent, (CARGO, "image"), request)
        .unwrap_or(Entity::PLACEHOLDER);
    run_until(&mut app, &wake, |world| {
        world.get::<Outcome>(call).is_some()
    });
    let result = app.world().get::<Outcome>(call).map(Outcome::tool_result);
    assert!(
        result.as_ref().is_some_and(|r| r.is_success()
            && matches!(
                r.output().as_content(),
                [ToolResultContent::Text(_), ToolResultContent::Image(actual)] if actual.data == data && actual.media_type == Some(ImageMediaType::PNG)
            )),
        "{result:?}"
    );
    let (ok, text) = ran(
        &mut app,
        &wake,
        agent,
        json!({"project":"home","args":["run","--offline","--bin","probe","--","write","blocked"],"stdin":"no"}),
    );
    assert!(
        !ok && text.contains("no tool named") && !root.join("blocked").exists(),
        "{text}"
    );
    // A second attachment fails, and a failed run must not publish the first.
    let repeat = r##"use std::io::{BufRead, BufReader, Write};
    fn main() -> std::io::Result<()> {
        for _ in 0..2 {
            let mut socket = std::os::unix::net::UnixStream::connect(std::env::var_os("RIG_TOOL_SOCKET").unwrap())?;
            socket.write_all(br#"{"name":"read","args":{"path":"logo.png"},"attach_image":true}
"#)?;
            let mut reply = String::new();
            BufReader::new(socket).read_line(&mut reply)?;
            print!("{reply}");
        }
        std::process::exit(1)
    }"##;
    let call = start_call(
        app.world_mut(),
        agent,
        (CARGO, "repeat"),
        utility(&root, repeat),
    )
    .unwrap_or(Entity::PLACEHOLDER);
    run_until(&mut app, &wake, |world| {
        world.get::<Outcome>(call).is_some()
    });
    let result = app.world().get::<Outcome>(call).map(Outcome::tool_result);
    assert!(
        result.as_ref().is_some_and(|r| {
            let text = r.output().render();
            !r.is_success()
                && text.contains("Image attached")
                && text.contains("Only one image")
                && !r
                    .output()
                    .as_content()
                    .iter()
                    .any(|block| matches!(block, ToolResultContent::Image(_)))
        }),
        "{result:?}"
    );
    let _ = std::fs::remove_dir_all(root);
}

mod teams;
