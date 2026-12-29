use std::io;
use std::path::Path;
use std::sync::Arc;

use rig_harness::prelude::*;
use rig_harness::rig_core::Model;
use rig_harness::rig_core::serde_json::json;
use rig_harness::rig_core::test_utils::{MockRuntime, MockScript};
use rig_harness::rig_core::tool::ToolContext;
use rig_harness_test_support::{
    Collected, MemoryStore, ToolOutputs, app_on, collect, connect, log_tool_outputs, reply,
    run_until, scratch_dir, start_call,
};
use rig_tools::workspace::{Contents, Stat, Workspace};
use rig_tools::{Shell, ShellArgs};

use super::remote::RemoteHostsPlugin;
use super::{AttachPlugin, AttachSystems, EditTool, ReadTool, ShellTool, WriteTool};

fn test_dir(name: &str) -> std::path::PathBuf {
    scratch_dir(&format!("{name}-{}", std::process::id()))
}

fn steer(app: &mut App, agent: Entity, text: &str) {
    let message = Incoming::new(text, DeliveryMode::Steer);
    app.world_mut().spawn((message, ForAgent(agent)));
    app.update();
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
    // The note about the other is one too.
    assert_eq!(app.world().resource::<Labels>().0, ["a.txt", "gone/x.rs"]);
    assert_eq!(warn_texts(&app), ["@gone/x.rs: no such file"]);
    std::fs::remove_dir_all(&dir).ok();
}

/// The text of each message as it was delivered, without attachments.
#[derive(Resource, Default)]
struct Sent(Vec<String>);

/// A file on another machine is not looked at: the message goes at once with
/// a note about it to the model, which the user is told too, with the files
/// here attached.
#[test]
fn a_file_on_another_machine_is_left_for_the_model_to_read() {
    let dir = test_dir("attach-host");
    std::fs::write(dir.join("here.txt"), "ON_THIS_MACHINE").ok();
    // A host that must not be asked: it would leave a file.
    let asked = dir.join("asked");
    let settings = format!(
        "[remote.hosts]\nbench = ['sh', '-c', 'touch \"$0\"', '{}']\n",
        asked.display()
    );
    let (mut app, _, agent) = attaching(None, &dir, &settings);
    // As the input gets it back if the message is not sent.
    app.init_resource::<Sent>().add_observer(
        |sent: On<Add<DeliveredAs>>, mail: Query<&Incoming>, mut texts: ResMut<Sent>| {
            texts
                .0
                .extend(mail.get(sent.entity).map(Incoming::joined_text));
        },
    );
    let text = "compare @here.txt @bench:~/pic.png @bench:~/pic.png @bench:Makefile";
    steer(&mut app, agent, text);
    let conversation = app.world().get::<Conversation>(agent);
    let said = format!("{:?}", conversation.map(|it| it.messages()));
    assert!(said.contains("ON_THIS_MACHINE"), "{said}");
    let why = "is not attached: it is on another machine; use `read` if it is available.";
    let notes = ["bench:~/pic.png", "bench:Makefile"].map(|path| format!("{path} {why}"));
    for note in &notes {
        assert_eq!(said.matches(note).count(), 1, "{said}");
    }
    assert_eq!(warn_texts(&app), notes);
    // What the agent reads about them is no text of the message.
    let sent = &app.world().resource::<Sent>().0;
    assert_eq!(sent, &[text]);
    assert!(!asked.exists());
    std::fs::remove_dir_all(&dir).ok();
}

/// In a workspace on another machine no path is looked at, and a mention
/// stays text.
#[test]
fn in_a_workspace_elsewhere_files_are_left_for_the_model_to_read() {
    let served: Arc<dyn Workspace> = Arc::new(Served);
    let (mut app, _, agent) = attaching(Some(served), Path::new("/served"), "");
    steer(&mut app, agent, "ask @alice about @note.txt");
    let said = said(app.world(), agent);
    assert!(!said.contains("alice is not attached"), "{said}");
    assert!(said.contains("note.txt is not attached"), "{said}");
    assert!(!said.contains("served text"), "{said}");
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

/// A message a restart brings back, accepted before it or not, is not acted
/// on again: no file is attached, no command runs and no question is answered
/// by it. It reaches its agent as it was saved, once, and stays so.
#[test]
fn no_plugin_acts_again_on_a_message_a_restart_brings_back() {
    use rig_harness::ask::AskPlugin;
    use rig_harness::rig_core::conversation::Aside;
    #[derive(Resource, Default)]
    struct Notes(usize);
    let dir = test_dir("twice");
    std::fs::write(dir.join("here.txt"), "FILE_TEXT").ok();
    for (kind, attached) in [("rig.inbox", 1), ("rig.inbox.held", 0)] {
        let store = MemoryStore::default();
        let open = || {
            let (mut app, _) = app_on(&store);
            app.insert_resource(ProjectRoot(dir.clone()))
                .add_plugins((AgentPlugin, SessionLogPlugin, AttachPlugin, AskPlugin))
                .init_resource::<Notes>()
                .add_command(
                    "note",
                    "Notes",
                    |_: In<CommandArgs>, mut notes: ResMut<Notes>| {
                        notes.0 += 1;
                    },
                )
                .add_observer(|added: On<Add<Agent>>, mut commands: Commands| {
                    let ask = Ask::new("Go on?").free_text();
                    commands.spawn((ask, ForAgent(added.entity)));
                });
            app.finish();
            app.cleanup();
            app
        };
        let mut app = open();
        app.update();
        let mut conversation = Conversation::default();
        for text in ["see @here.txt", "/note this", "yes"] {
            // The local user's own goes back to the input instead.
            let mut message = Incoming::new(text, DeliveryMode::Steer);
            message.author = Author::user().titled("ana");
            if attached == 1 && text.contains('@') {
                let part = Attachment {
                    label: "here.txt".to_owned(),
                    content: message::UserContent::text("FILE_TEXT"),
                };
                message.parts.insert(0, MessagePart::Attachment(part));
            }
            let value = serde_json::to_value(message).unwrap_or_default();
            conversation.add_aside(Aside::new(kind, Author::rig(), value));
        }
        let agent = spawn_root(app.world_mut(), conversation).id();
        let id = app.world().get::<AgentId>(agent).cloned();
        app.update();
        drop(app);
        for restart in 0..2 {
            let case = format!("{kind}, restart {restart}");
            let mut app = open();
            for _ in 0..3 {
                app.update();
            }
            let world = app.world_mut();
            assert_eq!(world.resource::<Notes>().0, 0, "{case}");
            let mut asks = world.query_filtered::<&Decision, With<Ask>>();
            assert!(asks.iter(world).count() > 0, "{case}");
            assert!(asks.iter(world).all(|it| !it.is_decided()), "{case}");
            let mut agents = world.query::<(&AgentId, &Conversation)>();
            let found = agents.iter(world).find(|(it, _)| Some(*it) == id.as_ref());
            let said = format!("{:?}", found.map(|(_, it)| it.messages()));
            for (text, times) in [
                ("FILE_TEXT", attached),
                ("see @here.txt", 1),
                ("/note this", 1),
                ("yes", 1),
            ] {
                assert_eq!(said.matches(text).count(), times, "{case}: {text}: {said}");
            }
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}
