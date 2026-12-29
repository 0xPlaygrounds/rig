use std::io;
use std::path::Path;
use std::sync::Arc;

use rig_harness::prelude::*;
use rig_harness::rig_core::Model;
use rig_harness::rig_core::serde_json::json;
use rig_harness::rig_core::test_utils::{MockRuntime, MockScript};
use rig_harness::rig_core::tool::ToolContext;
use rig_harness_test_support::{
    Collected, Ended, MemoryStore, ToolOutputs, app_on, collect, connect, first_agent, log_ended,
    log_tool_outputs, reply, run_until, scratch_dir, scripted_models, start_call,
};
use rig_tools::workspace::{Contents, Stat, Workspace};
use rig_tools::{Shell, ShellArgs};

use super::remote::RemoteHostsPlugin;
use super::{
    AttachPlugin, AttachSystems, EditTool, Kept, ReadFiles, ReadTool, ShellTool, WriteTool,
};
use crate::test_support::Slow;

fn test_dir(name: &str) -> std::path::PathBuf {
    scratch_dir(&format!("{name}-{}", std::process::id()))
}

fn slow_attaching(
    root: &Path,
) -> (
    App,
    std::sync::mpsc::Receiver<()>,
    Entity,
    Arc<std::sync::atomic::AtomicBool>,
) {
    let slow = Slow::default();
    let released = slow.released.clone();
    let (app, wakes, agent) = attaching(Some(Arc::new(slow)), root, "");
    (app, wakes, agent, released)
}

fn steer(app: &mut App, agent: Entity, text: &str) -> Entity {
    let message = app
        .world_mut()
        .spawn((Incoming::new(text, DeliveryMode::Steer), ForAgent(agent)))
        .id();
    app.update();
    message
}

/// The message that says `text` while the plugin keeps it, its entity, and
/// whether its files are read.
fn kept<'w>(world: &'w World, text: &str) -> Option<(Entity, &'w Incoming, bool)> {
    let mut kept = world.try_query::<(Entity, &Kept, Has<ReadFiles>)>()?;
    kept.iter(world)
        .find(|(_, kept, _)| kept.message.text().contains(text))
        .map(|(entity, kept, read)| (entity, &kept.message, read))
}

/// Whether the agents' work is over, as a run that waits for it asks.
fn idle(app: &mut App) -> bool {
    let idle = app.world_mut().run_system_cached(|work: Work| work.idle());
    idle.ok() == Some(true)
}

/// The text of each message Prepare systems saw, once each time.
#[derive(Resource, Default)]
struct Prepared(Vec<String>);

fn note_prepared(app: &mut App) {
    app.init_resource::<Prepared>().add_systems(
        AgentPass,
        (|messages: Query<&Incoming, Added<Admitted>>, mut prepared: ResMut<Prepared>| {
            let texts = messages.iter().map(|it| it.text().to_owned());
            prepared.0.extend(texts);
        })
        .in_set(PrepareSystems::Edit),
    );
}

/// The labels of the files attached to `message`.
fn attached(message: &Incoming) -> Vec<&str> {
    let labels = message.parts.iter().filter_map(|part| match part {
        MessagePart::Attachment(attached) => Some(attached.label.as_str()),
        MessagePart::Text(_) => None,
    });
    labels.collect()
}

fn release(flag: &std::sync::atomic::AtomicBool) {
    flag.store(true, std::sync::atomic::Ordering::Relaxed);
}

fn warn_texts(app: &App) -> Vec<&str> {
    app.world()
        .resource::<Collected<Notice>>()
        .0
        .iter()
        .filter(|notice| notice.level == NoticeLevel::Warn)
        .map(|notice| notice.text.as_str())
        .collect()
}

fn recalled_texts(app: &App) -> Vec<&str> {
    app.world()
        .resource::<Collected<Recalled>>()
        .0
        .iter()
        .map(|back| back.text.as_str())
        .collect()
}

/// The shell tool on `processes`, cutting as `output` says.
fn shell(processes: &Processes, output: &ShellOutput) -> PerCallShell {
    let mut world = World::new();
    world.insert_resource(processes.clone());
    world.insert_resource(output.clone());
    PerCallShell::new(Shell::default(), &mut world)
}

fn tool_app(configure: impl FnOnce(&mut App)) -> (App, std::sync::mpsc::Receiver<()>) {
    let (mut app, wakes) = app_on(&MemoryStore::default());
    app.init_resource::<ToolOutputs>()
        .add_observer(log_tool_outputs);
    configure(&mut app);
    app.finish();
    app.update();
    (app, wakes)
}

fn run_calls<const N: usize>(
    app: &mut App,
    wakes: &std::sync::mpsc::Receiver<()>,
    agent: Entity,
    calls: [(&str, serde_json::Value); N],
) -> [String; N] {
    let world = app.world_mut();
    let ids: [String; N] = std::array::from_fn(|n| format!("c{n}"));
    for (id, (tool, args)) in ids.iter().zip(calls) {
        start_call(world, agent, (tool, id), args);
    }
    run_until(app, wakes, |world| {
        let outputs = &world.resource::<ToolOutputs>().0;
        ids.iter().all(|id| outputs.contains_key(id))
    });
    let outputs = &app.world().resource::<ToolOutputs>().0;
    ids.map(|id| outputs.get(&id).cloned().unwrap_or_default())
}

#[test]
fn an_agent_with_a_work_dir_reads_and_runs_commands_there() {
    let dir = test_dir("work-dir");
    std::fs::write(dir.join("note.txt"), "in the work dir").ok();
    let (mut app, wakes) = tool_app(|app| {
        app.add_plugins((AgentPlugin, ReadTool, ShellTool));
    });
    let agent = spawn_root(app.world_mut(), WorkDir(dir.clone())).id();
    // The three calls run at once and may end in any order.
    let [read, outside, pwd] = run_calls(
        &mut app,
        &wakes,
        agent,
        [
            ("read", json!({ "path": "note.txt" })),
            ("read", json!({ "path": "../note.txt" })),
            ("shell", json!({ "command": "pwd" })),
        ],
    );
    assert!(read.contains("in the work dir"), "{read}");
    assert!(
        !outside.is_empty() && !outside.contains("in the work dir"),
        "{outside}"
    );
    let canonical = dir.canonicalize().unwrap_or_default();
    assert!(pwd.contains(&*canonical.to_string_lossy()), "{pwd}");
    std::fs::remove_dir_all(&dir).ok();
}

/// A workspace that is not this machine's disk: it has one file,
/// `/served/note.txt`, and runs nothing.
#[derive(Debug)]
struct Served;

impl Served {
    const NOTE: &str = "/served/note.txt";
}

impl Workspace for Served {
    fn host(&self) -> Option<&str> {
        Some("test://served")
    }

    fn stat(&self, path: &Path) -> io::Result<Stat> {
        Ok(match path == Path::new(Self::NOTE) {
            true => Stat::File {
                size: 11,
                read_only: false,
                modified: None,
            },
            false => Stat::Missing,
        })
    }

    fn read(&self, path: &Path, _: u64) -> io::Result<Contents> {
        match path == Path::new(Self::NOTE) {
            true => Ok(Contents {
                bytes: b"served text".to_vec(),
                size: 11,
            }),
            false => Err(io::ErrorKind::NotFound.into()),
        }
    }

    fn write(&self, _: &Path, _: &[u8]) -> io::Result<()> {
        Err(io::ErrorKind::Unsupported.into())
    }

    crate::tests::workspace_stubs!();
}

#[test]
fn a_call_without_a_work_dir_reads_from_the_project_root_in_the_apps_workspace() {
    let (mut app, wakes) = tool_app(|app| {
        app.insert_resource(ProjectWorkspace(Arc::new(Served)))
            .insert_resource(ProjectRoot("/served".into()))
            .add_plugins((AgentPlugin, ReadTool));
    });
    let agent = spawn_root(app.world_mut(), ()).id();
    let [read] = run_calls(
        &mut app,
        &wakes,
        agent,
        [("read", json!({ "path": "note.txt" }))],
    );
    assert!(read.contains("served text"), "{read}");
}

/// An app with [`AttachPlugin`] in `workspace` at `root`, its loop's
/// wakes, and an agent whose model answers every message, so each stays in
/// the conversation, with the notices kept.
fn attaching(
    workspace: Option<Arc<dyn Workspace>>,
    root: &Path,
    settings: &str,
) -> (App, std::sync::mpsc::Receiver<()>, Entity) {
    let (mut app, wakes) = app_on(&MemoryStore::default());
    if let Some(workspace) = workspace {
        app.insert_resource(ProjectWorkspace(workspace));
    }
    app.insert_resource(Settings::from_toml(settings))
        .insert_resource(ProjectRoot(root.to_path_buf()))
        .add_plugins((AgentPlugin, AttachPlugin, RemoteHostsPlugin));
    collect::<Notice>(&mut app);
    collect::<Recalled>(&mut app);
    app.finish();
    app.update();
    let model = Model::from_stream_turns([reply("read"), reply("read")]);
    let agent = match connect(&model) {
        Some(connection) => spawn_root(app.world_mut(), connection).id(),
        None => spawn_root(app.world_mut(), ()).id(),
    };
    (app, wakes, agent)
}

/// What `agent`'s conversation holds, as text.
fn said(world: &World, agent: Entity) -> String {
    format!("{:?}", world.get::<Conversation>(agent))
}

/// The labels of the files attached to each message, as a plugin after
/// [`AttachSystems`] sees them.
#[derive(Resource, Default)]
struct Labels(Vec<String>);

fn read_labels(messages: Query<&Incoming, Added<Admitted>>, mut labels: ResMut<Labels>) {
    let attached = messages.iter().flat_map(|message| &message.parts);
    labels.0.extend(attached.filter_map(|part| match part {
        MessagePart::Attachment(attached) => Some(attached.label.clone()),
        MessagePart::Text(_) => None,
    }));
}

#[test]
fn an_agent_attaches_from_its_work_dir_and_is_warned_of_a_missing_path() {
    let dir = test_dir("attach");
    std::fs::write(dir.join("a.txt"), "attached text").ok();
    let mut app = App::new();
    app.add_plugins((TaskPoolPlugin::default(), AgentPlugin, AttachPlugin))
        .init_resource::<Labels>()
        .add_systems(
            AgentPass,
            read_labels
                .in_set(PrepareSystems::Compose)
                .after(AttachSystems),
        );
    collect::<Notice>(&mut app);
    app.finish();
    app.update();
    let world = app.world_mut();
    let agent = spawn_root(world, WorkDir(dir.clone())).id();
    let text = "compare @a.txt with @gone/x.rs, @alice";
    world.spawn((Incoming::new(text, DeliveryMode::Steer), ForAgent(agent)));
    app.update();
    assert_eq!(app.world().resource::<Labels>().0, ["a.txt"]);
    assert_eq!(warn_texts(&app), ["@gone/x.rs: no such file"]);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn in_another_workspace_a_message_waits_for_its_files() {
    let served: Arc<dyn Workspace> = Arc::new(Served);
    let (mut app, wakes, agent) = attaching(Some(served), Path::new("/served"), "");
    steer(&mut app, agent, "read @note.txt");
    let waits = kept(app.world(), "read @note.txt").is_some();
    assert!(waits, "the message waits for its files");
    run_until(&mut app, &wakes, |world| {
        said(world, agent).contains("served text")
    });
    assert!(
        said(app.world(), agent).contains("served text"),
        "{}",
        said(app.world(), agent)
    );
}

/// `@HOST:PATH` attaches that host's file through its transport, even with
/// a file at the same path here.
#[cfg(unix)]
#[test]
fn a_host_reference_attaches_the_hosts_file() {
    let dir = test_dir("attach-host");
    let home = dir.join("home");
    std::fs::create_dir_all(&home).ok();
    std::fs::write(home.join("note.txt"), "ON_THE_HOST").ok();
    std::fs::create_dir_all(dir.join("bench:~")).ok();
    std::fs::write(dir.join("bench:~").join("note.txt"), "WRONG_LOCAL_SHADOW").ok();
    let settings = format!(
        "[remote.hosts]\nbench = ['sh', '-c', 'cd \"$0\" && HOME=\"$0\" exec sh -c \"$1\"', '{}']\n",
        home.display()
    );
    let (mut app, wakes, agent) = attaching(None, &dir, &settings);
    let text = "quote @bench:~/note.txt";
    let world = app.world_mut();
    world.spawn((Incoming::new(text, DeliveryMode::Steer), ForAgent(agent)));
    run_until(&mut app, &wakes, |world| {
        said(world, agent).contains("ON_THE_HOST")
    });
    let first = said(app.world(), agent);
    assert!(
        first.contains("ON_THE_HOST") && !first.contains("WRONG_LOCAL_SHADOW"),
        "{first}"
    );
    // From a work directory on the host, `~` is the host's home, and the
    // file goes by its place there.
    std::fs::write(home.join("other.txt"), "OTHER_ON_THE_HOST").ok();
    let world = app.world_mut();
    world
        .entity_mut(agent)
        .insert(WorkDir("bench:~/app".into()));
    let text = "quote @~/other.txt";
    world.spawn((Incoming::new(text, DeliveryMode::Steer), ForAgent(agent)));
    run_until(&mut app, &wakes, |world| {
        said(world, agent).contains("OTHER_ON_THE_HOST")
    });
    let said = said(app.world(), agent);
    assert!(said.contains("bench:~/other.txt"), "{said}");
    std::fs::remove_dir_all(&dir).ok();
}

/// While a slow workspace reads a message's files the frame goes on, and
/// stopping the turn puts the message back in the input, once, instead of
/// sending it: Prepare systems see it only as it was sent.
#[test]
fn a_slow_read_keeps_the_message_and_a_stop_recalls_it() {
    let (mut app, _wakes, agent, released) = slow_attaching(Path::new("/nowhere"));
    note_prepared(&mut app);
    let text = "read @notes.txt";
    let started = std::time::Instant::now();
    steer(&mut app, agent, text);
    let waited = started.elapsed();
    assert!(
        kept(app.world(), text).is_some(),
        "the message waits for its files"
    );
    assert!(waited < std::time::Duration::from_secs(2), "{waited:?}");
    app.world_mut().trigger(StopTurn::new(agent));
    app.update();
    app.update();
    // The read it left, once it ends, sends nothing.
    release(&released);
    let after = std::time::Instant::now();
    while after.elapsed() < std::time::Duration::from_millis(300) {
        app.update();
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(recalled_texts(&app), [text]);
    assert_eq!(app.world().resource::<Prepared>().0, [text]);
    let conversation = app.world().get::<Conversation>(agent);
    assert!(
        conversation.is_none_or(|conversation| conversation.messages().is_empty()),
        "{conversation:?}"
    );
}

/// What `shell` answers `command`.
fn run(shell: &PerCallShell, command: &str) -> String {
    let args = ShellArgs::new(command);
    bevy_tasks::block_on(shell.call(&mut ToolContext::new(), args)).unwrap_or_default()
}

#[test]
fn each_shell_call_starts_as_the_processes_say_at_the_time() {
    let processes = Processes::default();
    let shell = shell(&processes, &ShellOutput::default());
    let greeting = "echo \"greeting: $GREETING\"";
    assert!(run(&shell, greeting).contains("greeting: \n"));
    processes.set(processes.launcher().with_env("GREETING", "hello"));
    let output = run(&shell, greeting);
    assert!(output.contains("greeting: hello"), "{output}");
}

#[test]
fn without_a_cut_the_shell_returns_every_line() {
    let output = ShellOutput::default();
    let shell = shell(&Processes::default(), &output);
    let lines = rig_tools::MAX_LINES + 500;
    let count = format!("seq 1 {lines}");
    let numbers = |text: &str| {
        text.lines()
            .filter(|line| line.parse::<usize>().is_ok())
            .count()
    };
    assert!(numbers(&run(&shell, &count)) <= rig_tools::MAX_LINES);
    output.set(None);
    let whole = run(&shell, &count);
    assert_eq!(numbers(&whole), lines, "{whole:.200}");
}

#[test]
fn a_shell_call_reports_its_output_as_it_runs() {
    let (mut app, wakes) = app_on(&MemoryStore::default());
    app.add_plugins((AgentPlugin, ShellTool));
    app.finish();
    app.update();
    let world = app.world_mut();
    let agent = spawn_root(world, ()).id();
    let command = json!({ "command": "sleep 1" });
    let call = start_call(world, agent, ("shell", "c0"), command);
    // The call's output is where its tool reports as it runs.
    run_until(&mut app, &wakes, |world| {
        call.is_some_and(|call| world.get::<CallOutput>(call).is_some())
    });
}

/// The texts of the system prompt's `remote_hosts` sections.
fn host_sections(app: &mut App) -> Vec<String> {
    let mut sections = app.world_mut().query::<&PromptSection>();
    sections
        .iter(app.world())
        .filter(|section| section.tag == "remote_hosts")
        .map(|section| section.text.clone())
        .collect()
}

/// With `[remote.hosts]`, `read` and `shell` reach a `HOST:PATH` through
/// the host's transport, plain paths stay here, and the system prompt names
/// the hosts; without hosts there is no such section.
#[test]
fn a_host_path_reaches_the_host_the_settings_name() {
    let dir = test_dir("remote-hosts");
    let home = dir.join("home");
    std::fs::create_dir_all(&home).ok();
    std::fs::write(home.join("note.txt"), "on the host").ok();
    std::fs::write(dir.join("note.txt"), "on this machine").ok();
    // Runs its last argument with `sh` in `home`, as ssh runs it there.
    let settings = format!(
        "[remote.hosts]\nbench = ['sh', '-c', 'cd \"$0\" && HOME=\"$0\" exec sh -c \"$1\"', '{}']\n",
        home.display()
    );
    let (mut app, wakes) = tool_app(|app| {
        app.insert_resource(Settings::from_toml(&settings))
            .insert_resource(ProjectRoot(dir.clone()))
            .add_plugins((AgentPlugin, ReadTool, ShellTool, RemoteHostsPlugin));
    });
    let agent = spawn_root(app.world_mut(), ()).id();
    let [there, here, pwd] = run_calls(
        &mut app,
        &wakes,
        agent,
        [
            ("read", json!({ "path": "bench:~/note.txt" })),
            ("read", json!({ "path": "note.txt" })),
            ("shell", json!({ "command": "pwd", "cwd": "bench:~" })),
        ],
    );
    assert!(there.contains("on the host"), "{there}");
    assert!(here.contains("on this machine"), "{here}");
    assert!(pwd.contains(&*home.to_string_lossy()), "{pwd}");
    let sections = host_sections(&mut app);
    assert!(
        sections.len() == 1 && sections.iter().all(|text| text.contains("`bench`")),
        "{sections:?}"
    );
    // The arguments that take a path say they take one there too.
    let mut tools = app.world_mut().query::<&ToolDef>();
    let told: Vec<(String, bool)> = tools
        .iter(app.world())
        .map(|def| {
            let argument = if def.0.name.as_str() == "shell" {
                "cwd"
            } else {
                "path"
            };
            let pointer = format!("/properties/{argument}/description");
            let text = def
                .0
                .parameters
                .pointer(&pointer)
                .and_then(|text| text.as_str());
            (
                def.0.name.to_string(),
                text.is_some_and(|text| text.contains("`bench:~/app")),
            )
        })
        .collect();
    assert!(
        told.len() == 2 && told.iter().all(|(_, told)| *told),
        "{told:?}"
    );
    std::fs::remove_dir_all(&dir).ok();

    let mut local = App::new();
    local
        .insert_resource(Settings::from_toml(""))
        .add_plugins((AgentPlugin, RemoteHostsPlugin));
    local.finish();
    assert!(host_sections(&mut local).is_empty());
    assert!(
        local
            .world()
            .resource::<ProjectWorkspace>()
            .0
            .host()
            .is_none()
    );
}

/// The lines of `agent`'s transcript as the terminal view lays them out
/// at 120 columns.
#[cfg(feature = "tui")]
fn transcript(app: &mut App, agent: Entity) -> Vec<String> {
    let view = rig_tui::TranscriptView::default();
    let laid = rig_tui::TranscriptLayout::lay_out(app.world_mut(), &view, agent, 120);
    let lines = laid.map(|laid| laid.lines().map(|line| line.text).collect());
    lines.unwrap_or_default()
}

/// A resumed session draws the rows of `read`, `edit` and a failing
/// `shell` as the live one did, from what each call published: the
/// session keeps it with the call's result, so no effect log is needed.
#[cfg(feature = "tui")]
#[test]
fn a_resumed_session_draws_its_tool_rows_as_the_live_one_did() {
    use rig_harness::settings::Settings;
    use rig_harness_test_support::{
        Ended, calls, first_agent, log_ended, scripted_models, tui_view,
    };

    use super::EditTool;

    let dir = test_dir("resumed-rows");
    std::fs::write(dir.join("notes.txt"), "one\ntwo\nthree\n").ok();
    let edits = json!([{ "old_text": "two", "new_text": "TWO" }]);
    let model = Model::from_stream_turns([
        calls("r1", "read", json!({ "path": "notes.txt" })),
        calls("e1", "edit", json!({ "path": "notes.txt", "edits": edits })),
        calls("s1", "shell", json!({ "command": "echo out; exit 3" })),
        reply("done"),
    ]);
    let store = MemoryStore::default();
    let open = |model: &Model<MockScript, MockRuntime>| {
        let (mut app, wakes) = app_on(&store);
        app.insert_resource(Settings::default())
            .insert_resource(scripted_models([("test/model", model)]))
            .add_plugins((AgentPlugin, SessionLogPlugin, ReadTool, EditTool, ShellTool))
            .init_resource::<Ended>()
            .add_observer(log_ended);
        tui_view(&mut app);
        app.finish();
        app.cleanup();
        app.update();
        (app, wakes)
    };
    let (mut live, wakes) = open(&model);
    let world = live.world_mut();
    let agent = (ModelChoice("test/model".to_owned()), WorkDir(dir.clone()));
    let agent = spawn_root(world, agent).id();
    world.trigger(Deliver::new(agent, "go", DeliveryMode::Queue));
    run_until(&mut live, &wakes, |world| {
        !world.resource::<Ended>().0.is_empty()
    });
    live.update();
    let rows = transcript(&mut live, agent);
    drop(live);
    let (mut resumed, _) = open(&Model::from_stream_turns([reply("unused")]));
    let agent = first_agent(resumed.world_mut()).unwrap_or(Entity::PLACEHOLDER);
    let resumed_rows = transcript(&mut resumed, agent);
    for rows in [rows, resumed_rows] {
        let has = |text: &str| rows.iter().any(|row| row.contains(text));
        // The read's count and numbered lines, the edit's diff and how the
        // command ended.
        assert!(
            has("read notes.txt 3 lines") && has("     2  two"),
            "{rows:#?}"
        );
        assert!(has("@@ -1,3 +1,3 @@"), "{rows:#?}");
        let shell = rows.iter().find(|row| row.contains("$ echo out; exit 3"));
        let ended = shell.is_some_and(|row| row.trim_end().ends_with("· exit 3"));
        assert!(ended, "{rows:#?}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// A message sent while one before it still waits for its files waits
/// too, so the model reads them in the order they were sent.
#[test]
fn a_message_does_not_pass_one_whose_files_are_read() {
    let (mut app, wakes, agent, released) = slow_attaching(Path::new("/nowhere"));
    steer(&mut app, agent, "FIRST_MESSAGE @notes.txt");
    steer(&mut app, agent, "SECOND_MESSAGE");
    assert!(
        kept(app.world(), "SECOND_MESSAGE").is_some(),
        "the second message waits for the first"
    );
    release(&released);
    run_until(&mut app, &wakes, |world| {
        said(world, agent).contains("SECOND_MESSAGE")
    });
    let said = said(app.world(), agent);
    let at = |text: &str| said.find(text);
    assert!(
        at("FIRST_MESSAGE").is_some() && at("FIRST_MESSAGE") < at("SECOND_MESSAGE"),
        "{said}"
    );
}

/// Stopping the turn while a message waits for its files, and another
/// behind it, puts both back in the input, in the order they were sent.
#[test]
fn a_stop_recalls_every_waiting_message_in_order() {
    let (mut app, _wakes, agent, released) = slow_attaching(Path::new("/nowhere"));
    for text in ["FIRST_MESSAGE @notes.txt", "SECOND_MESSAGE"] {
        steer(&mut app, agent, text);
    }
    app.world_mut().trigger(StopTurn::new(agent));
    app.update();
    release(&released);
    assert_eq!(
        recalled_texts(&app),
        ["FIRST_MESSAGE @notes.txt\n\nSECOND_MESSAGE"]
    );
}

/// A message that is not the user's own, such as a skill's, waiting behind
/// one whose files are read, goes on when a stop puts the user's back in
/// the input.
#[test]
fn a_skills_message_is_not_left_waiting_by_a_stop() {
    let (mut app, wakes, agent, released) = slow_attaching(Path::new("/nowhere"));
    steer(&mut app, agent, "FIRST_MESSAGE @notes.txt");
    let mut skill = Incoming::new("SKILL_BODY", DeliveryMode::Steer);
    skill.author = Author::user().titled("skill");
    app.world_mut().spawn((skill, ForAgent(agent)));
    app.update();
    app.world_mut().trigger(StopTurn::new(agent));
    app.update();
    release(&released);
    assert!(kept(app.world(), "SKILL_BODY").is_none());
    run_until(&mut app, &wakes, |world| {
        said(world, agent).contains("SKILL_BODY")
    });
    assert!(said(app.world(), agent).contains("SKILL_BODY"));
}

/// A skill's message whose own files were read while it waited behind a
/// user's message goes on once a stop puts the user's back in the input.
#[test]
fn a_read_skills_message_goes_on_after_a_stop() {
    let (mut app, wakes, agent, released) = slow_attaching(Path::new("/nowhere"));
    steer(&mut app, agent, "FIRST_MESSAGE @notes.txt");
    let mut skill = Incoming::new("SKILL_BODY @fast.txt", DeliveryMode::Steer);
    skill.author = Author::user().titled("skill");
    app.world_mut().spawn((skill, ForAgent(agent)));
    // Its own files are read; it waits only for the first.
    let read = |world: &World| kept(world, "SKILL_BODY").is_some_and(|(.., read)| read);
    run_until(&mut app, &wakes, read);
    assert!(read(app.world()), "it waits");
    app.world_mut().trigger(StopTurn::new(agent));
    run_until(&mut app, &wakes, |world| {
        said(world, agent).contains("SKILL_BODY")
    });
    release(&released);
    assert!(said(app.world(), agent).contains("SKILL_BODY"));
}

/// A message waiting behind one whose files are on a host has its own files
/// on this machine attached at once; only its delivery waits.
#[test]
fn a_waiting_messages_local_files_are_attached_at_once() {
    let dir = test_dir("attach-local");
    std::fs::write(dir.join("fast_local.txt"), "LOCAL_TEXT").ok();
    let (mut app, wakes, agent, released) = slow_attaching(&dir);
    steer(&mut app, agent, "FIRST_MESSAGE @notes.txt");
    steer(&mut app, agent, "SECOND_MESSAGE @fast_local.txt");
    let second = kept(app.world(), "SECOND_MESSAGE").map(|(_, message, _)| attached(message));
    assert_eq!(second, Some(vec!["fast_local.txt"]));
    release(&released);
    run_until(&mut app, &wakes, |world| {
        said(world, agent).contains("SECOND_MESSAGE")
    });
    std::fs::remove_dir_all(&dir).ok();
}

/// A message naming a file here and one on a host has the one here
/// attached at once; the one on the host follows when it is read.
#[test]
fn a_mixed_messages_local_file_is_attached_at_once() {
    let dir = test_dir("attach-mixed");
    std::fs::write(dir.join("fast_local.txt"), "LOCAL_TEXT").ok();
    let (mut app, wakes, agent, released) = slow_attaching(&dir);
    steer(&mut app, agent, "MIXED @fast_local.txt @notes.txt");
    let mixed = kept(app.world(), "MIXED").map(|(_, message, _)| attached(message));
    assert_eq!(mixed, Some(vec!["fast_local.txt"]));
    release(&released);
    run_until(&mut app, &wakes, |world| {
        said(world, agent).contains("MIXED")
    });
    std::fs::remove_dir_all(&dir).ok();
}

/// A message sent again after its files were read is the one its sender
/// sent: its author, mode and `literal`, and a marker beside it that is not
/// even `Clone`. A run that waits for the agents' work waits for it.
#[test]
fn a_message_sent_again_is_the_one_its_sender_sent() {
    #[derive(Component)]
    struct Mine;
    #[derive(Resource, Default)]
    struct Sent(Vec<(Author, DeliveryMode, bool)>);
    let (mut app, wakes, agent, released) = slow_attaching(Path::new("/nowhere"));
    app.init_resource::<Sent>().add_observer(
        |delivered: On<Add<DeliveredIn>>,
         messages: Query<&Incoming, With<Mine>>,
         mut sent: ResMut<Sent>| {
            if let Ok(it) = messages.get(delivered.entity) {
                sent.0.push((it.author.clone(), it.mode, it.literal));
            }
        },
    );
    let author = Author::user().titled("ana");
    let message = Incoming::new("/look at @notes.txt", DeliveryMode::Queue);
    let message = message.with_author(author.clone()).literal();
    app.world_mut().spawn((message, ForAgent(agent), Mine));
    for _ in 0..3 {
        app.update();
        assert!(kept(app.world(), "/look at").is_some());
        assert!(!idle(&mut app));
    }
    release(&released);
    run_until(&mut app, &wakes, |world| {
        !world.resource::<Sent>().0.is_empty()
    });
    let sent = &app.world().resource::<Sent>().0;
    assert_eq!(sent, &[(author, DeliveryMode::Queue, true)]);
}

/// A message that comes in the frame an earlier one's files are read does
/// not pass it.
#[test]
fn a_message_sent_as_the_files_are_read_does_not_pass() {
    let (mut app, wakes, agent, _released) = slow_attaching(Path::new("/nowhere"));
    steer(&mut app, agent, "FIRST_MESSAGE @notes.txt");
    let first = kept(app.world(), "FIRST_MESSAGE").map(|(first, ..)| first);
    let world = app.world_mut();
    let second = Incoming::new("SECOND_MESSAGE", DeliveryMode::Steer);
    world.spawn((second, ForAgent(agent)));
    let read = ReadFiles::from(Ok(rig_tools::attach::Attached::default()));
    world
        .entity_mut(first.unwrap_or(Entity::PLACEHOLDER))
        .insert(read);
    run_until(&mut app, &wakes, |world| {
        said(world, agent).contains("SECOND_MESSAGE")
    });
    let said = said(app.world(), agent);
    let at = |text: &str| said.find(text);
    assert!(
        at("FIRST_MESSAGE").is_some() && at("FIRST_MESSAGE") < at("SECOND_MESSAGE"),
        "{said}"
    );
}

/// A message sent while a turn runs, which ends before the message's file is
/// read, starts one turn of its own, with its file, and the agents' work is
/// not over in between. Prepare systems see it twice.
#[test]
fn a_message_read_past_the_end_of_a_turn_starts_one_of_its_own() {
    let dir = test_dir("attach-late");
    std::fs::write(dir.join("notes.txt"), "REMOTE_TEXT").ok();
    let (mut app, wakes, agent, released) = slow_attaching(&dir);
    note_prepared(&mut app);
    let hold_first = |calls: Query<Entity, (ReadyToStart, With<TurnCall>)>,
                      mut held: Local<bool>,
                      mut commands: Commands| {
        if let Some(call) = calls.iter().next().filter(|_| !*held) {
            commands.spawn(HoldOf(call));
            *held = true;
        }
    };
    app.init_resource::<Ended>()
        .add_observer(log_ended)
        .add_systems(AgentPass, hold_first.in_set(Stage::Gate));
    let ended = |world: &World| world.resource::<Ended>().0.len();
    let look = "LOOK @notes.txt";
    steer(&mut app, agent, "go");
    steer(&mut app, agent, look);
    assert!(app.world().get::<ActiveTurn>(agent).is_some());
    let world = app.world_mut();
    let mut holds = world.query_filtered::<Entity, With<HoldOf>>();
    let holds: Vec<Entity> = holds.iter(world).collect();
    for hold in holds {
        world.despawn(hold);
    }
    run_until(&mut app, &wakes, |world| ended(world) == 1);
    for _ in 0..3 {
        app.update();
        assert!(kept(app.world(), look).is_some());
        assert!(app.world().get::<ActiveTurn>(agent).is_none());
        assert!(!idle(&mut app));
    }
    release(&released);
    run_until(&mut app, &wakes, |world| ended(world) == 2);
    for _ in 0..3 {
        app.update();
    }
    assert_eq!(ended(app.world()), 2);
    assert!(idle(&mut app));
    let conversation = app.world().get::<Conversation>(agent);
    let messages = conversation.map(|it| it.messages()).unwrap_or_default();
    let messages: Vec<String> = messages.iter().map(|it| format!("{it:?}")).collect();
    let with_file = |text: &String| text.contains(look) && text.contains("REMOTE_TEXT");
    let read: Vec<bool> = messages.iter().map(with_file).collect();
    assert_eq!(read, [false, false, true, false], "{messages:?}");
    assert_eq!(app.world().resource::<Prepared>().0, ["go", look, look]);
    std::fs::remove_dir_all(&dir).ok();
}

/// After an exit while files are read, the next run puts the local user's
/// messages back in the input, once and in the order they were sent, and
/// keeps a titled user's in the conversation for the next turn. No file was
/// attached, and no model is asked.
#[test]
fn a_restart_gives_back_the_messages_whose_files_were_read_at_the_exit() {
    let dir = test_dir("attach-restart");
    std::fs::write(dir.join("notes.txt"), "REMOTE_TEXT").ok();
    let store = MemoryStore::default();
    let model = Model::from_stream_turns([reply("unused")]);
    let slow = Slow::default();
    let released = slow.released.clone();
    let slow: Arc<dyn Workspace> = Arc::new(slow);
    let open = || {
        let (mut app, _) = app_on(&store);
        app.insert_resource(ProjectWorkspace(slow.clone()))
            .insert_resource(ProjectRoot(dir.clone()))
            .insert_resource(scripted_models([("test/model", &model)]))
            .add_plugins((AgentPlugin, SessionLogPlugin, AttachPlugin));
        collect::<Recalled>(&mut app);
        app.finish();
        app.cleanup();
        for _ in 0..5 {
            app.update();
        }
        let agent = first_agent(app.world_mut()).unwrap_or(Entity::PLACEHOLDER);
        (app, agent)
    };
    let quit = |mut app: App| {
        app.world_mut().write_message(AppExit::Success);
        app.update();
    };
    let (mut app, agent) = open();
    let choice = ModelChoice("test/model".to_owned());
    app.world_mut().entity_mut(agent).insert(choice);
    app.update();
    assert!(app.world().get::<Connection>(agent).is_some());
    steer(&mut app, agent, "FIRST_MESSAGE @notes.txt");
    let titled = Incoming::new("TITLED_MESSAGE @notes.txt", DeliveryMode::Steer);
    let titled = titled.with_author(Author::user().titled("ana"));
    app.world_mut().spawn((titled, ForAgent(agent)));
    app.update();
    steer(&mut app, agent, "SECOND_MESSAGE");
    quit(app);

    let back = "FIRST_MESSAGE @notes.txt\n\nSECOND_MESSAGE";
    for expected in [vec![back], vec![]] {
        let (app, agent) = open();
        assert!(app.world().get::<Connection>(agent).is_some());
        assert_eq!(recalled_texts(&app), expected);
        let conversation = app.world().get::<Conversation>(agent);
        let messages = conversation.map(|it| it.messages()).unwrap_or_default();
        let kept = format!("{messages:?}");
        assert_eq!(messages.len(), 1, "{kept}");
        assert!(kept.contains("TITLED_MESSAGE @notes.txt"), "{kept}");
        assert!(!kept.contains("REMOTE_TEXT"), "{kept}");
        quit(app);
    }
    assert_eq!(model.request_count(), 0);
    release(&released);
    std::fs::remove_dir_all(&dir).ok();
}

/// An exit while a message's files are read leaves it in its agent's inbox,
/// as it does one that waits for the model.
#[test]
fn an_exit_keeps_a_message_whose_files_are_read() {
    let (mut app, _wakes, agent, _released) = slow_attaching(Path::new("/nowhere"));
    steer(&mut app, agent, "FIRST_MESSAGE @notes.txt");
    app.world_mut().write_message(AppExit::Success);
    app.update();
    let conversation = app.world().get::<Conversation>(agent);
    let asides = conversation.into_iter().flat_map(|it| it.asides());
    let left = asides.filter_map(|(_, aside)| aside.read::<Incoming>("rig.inbox"));
    let left: Vec<String> = left.map(|it| it.text().to_owned()).collect();
    assert_eq!(left, ["FIRST_MESSAGE @notes.txt"]);
}

/// A message's files come in the order it names them, a file on a host
/// read later included: images carry no name to the model.
#[test]
fn a_mixed_messages_files_keep_the_order_it_names_them() {
    let dir = test_dir("attach-order");
    std::fs::write(dir.join("fast_local.txt"), "LOCAL_TEXT").ok();
    std::fs::write(dir.join("fast_remote.txt"), "REMOTE_TEXT").ok();
    let (mut app, wakes, agent) = attaching(Some(Arc::new(Slow::default())), &dir, "");
    let text = "ORDER @fast_local.txt @fast_remote.txt";
    app.world_mut()
        .spawn((Incoming::new(text, DeliveryMode::Steer), ForAgent(agent)));
    run_until(&mut app, &wakes, |world| {
        said(world, agent).contains("REMOTE_TEXT")
    });
    let said = said(app.world(), agent);
    let at = |text: &str| said.find(text);
    assert!(
        at("LOCAL_TEXT").is_some() && at("LOCAL_TEXT") < at("REMOTE_TEXT"),
        "{said}"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// A file on a host under a directory that may not be searched there is
/// reported with why, not as missing.
#[cfg(unix)]
#[test]
fn a_host_path_that_cannot_be_read_says_why() {
    use std::os::unix::fs::PermissionsExt;
    let dir = test_dir("attach-host-locked");
    let locked = dir.join("home").join("locked");
    std::fs::create_dir_all(&locked).ok();
    std::fs::write(locked.join("x.txt"), "SECRET").ok();
    std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000)).ok();
    // Root reads it anyway: nothing to check there.
    let readable = std::fs::metadata(locked.join("x.txt")).is_ok();
    let settings = format!(
        "[remote.hosts]\nbench = ['sh', '-c', 'cd \"$0\" && HOME=\"$0\" exec sh -c \"$1\"', '{}']\n",
        dir.join("home").display()
    );
    let (mut app, wakes, agent) = attaching(None, &dir, &settings);
    let text = "quote @bench:~/locked/x.txt";
    app.world_mut()
        .spawn((Incoming::new(text, DeliveryMode::Steer), ForAgent(agent)));
    run_until(&mut app, &wakes, |world| {
        said(world, agent).contains("quote")
    });
    std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).ok();
    std::fs::remove_dir_all(&dir).ok();
    if readable {
        return;
    }
    let warned = warn_texts(&app);
    assert!(
        warned.len() == 1
            && warned
                .iter()
                .all(|text| text.starts_with("could not read bench:~/locked/x.txt: ")),
        "{warned:?}"
    );
}

/// What counts as read is each agent's own: an agent replaces a file only
/// if it read or wrote that version itself. One agent's edit of a file the
/// other read, and a file only the other read, are refused to the other
/// until it reads them.
#[test]
fn each_agent_replaces_only_files_it_saw_itself() {
    let dir = test_dir("seen-per-agent");
    std::fs::write(dir.join("shared.txt"), "one\n").ok();
    std::fs::write(dir.join("theirs.txt"), "theirs\n").ok();
    let (mut app, wakes) = tool_app(|app| {
        app.insert_resource(ProjectRoot(dir.clone())).add_plugins((
            AgentPlugin,
            ReadTool,
            EditTool,
            WriteTool,
        ));
    });
    let world = app.world_mut();
    let main = spawn_root(world, ()).id();
    let helper = spawn_root(world, ()).id();
    let edit = json!({ "path": "shared.txt", "edits": [{ "old_text": "one", "new_text": "two" }] });
    let steps = [
        (main, "read", "1", json!({ "path": "shared.txt" })),
        (helper, "read", "2", json!({ "path": "shared.txt" })),
        (helper, "edit", "3", edit),
        (
            main,
            "write",
            "4",
            json!({ "path": "shared.txt", "content": "main\n" }),
        ),
        (helper, "read", "5", json!({ "path": "theirs.txt" })),
        (
            main,
            "write",
            "6",
            json!({ "path": "theirs.txt", "content": "main\n" }),
        ),
        (main, "read", "7", json!({ "path": "shared.txt" })),
        (
            main,
            "write",
            "8",
            json!({ "path": "shared.txt", "content": "main\n" }),
        ),
    ];
    for (agent, tool, id, args) in steps {
        start_call(app.world_mut(), agent, (tool, id), args);
        let done = |world: &World| world.resource::<ToolOutputs>().0.contains_key(id);
        run_until(&mut app, &wakes, done);
    }
    let outputs = app.world().resource::<ToolOutputs>().0.clone();
    let text = |name: &str| std::fs::read_to_string(dir.join(name)).ok();
    let (theirs, shared) = (text("theirs.txt"), text("shared.txt"));
    std::fs::remove_dir_all(&dir).ok();
    let said = |id: &str| outputs.get(id).cloned().unwrap_or_default();
    assert!(said("4").contains("changed since"), "{}", said("4"));
    assert!(said("6").contains("not been read"), "{}", said("6"));
    assert_eq!(theirs.as_deref(), Some("theirs\n"));
    assert!(said("8").starts_with("Replaced"), "{}", said("8"));
    assert_eq!(shared.as_deref(), Some("main\n"));
}

/// A file too large to attach is named to the model with the reason, as
/// it is to the user, and a missing path too, so neither goes looking.
#[test]
fn the_model_is_told_which_files_were_not_attached_and_why() {
    let dir = test_dir("unattached");
    let huge = std::fs::File::create(dir.join("huge.txt"));
    assert!(huge.and_then(|file| file.set_len(17 * 1024 * 1024)).is_ok());
    let (mut app, _, agent) = attaching(None, &dir, "");
    let text = "how big is @huge.txt and @gone.txt?";
    let world = app.world_mut();
    world.entity_mut(agent).insert(WorkDir(dir.clone()));
    world.spawn((Incoming::new(text, DeliveryMode::Steer), ForAgent(agent)));
    app.update();
    let said = said(app.world(), agent);
    assert!(said.contains("huge.txt is not attached: "), "{said}");
    assert!(said.contains("the tools open files up to 16 MB"), "{said}");
    assert!(said.contains("@gone.txt: no such file"), "{said}");
    let typed = app
        .world()
        .get::<Conversation>(agent)
        .and_then(|conversation| rig_tools::attach::first_typed(conversation));
    assert_eq!(typed.as_deref(), Some(text));
    std::fs::remove_dir_all(&dir).ok();
}
