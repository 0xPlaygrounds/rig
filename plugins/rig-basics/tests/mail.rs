use DeliveryMode::*;
use rig_basics::{coding_tools::AttachPlugin, redact::RedactPlugin};
use rig_harness::prelude::*;
use rig_harness::rig_core::{
    Model,
    test_utils::{MockRuntime, MockScript},
};
use rig_harness_test_support::{
    Collected, MemoryStore, app_on, collect, connect, first_agent, reply, scratch_dir,
};
use rig_memory::Store;
use rig_tools::workspace::{Contents, Local, Stat, Workspace};
use std::{
    io,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
type Mock = Model<MockScript, MockRuntime>;
#[derive(Default, Debug)]
struct Disk {
    released: AtomicBool,
    reads: AtomicUsize,
    waiting: AtomicBool,
}
impl Workspace for Disk {
    fn host_for(&self, _: &Path) -> Option<&str> {
        Some("test://slow")
    }
    fn stat(&self, path: &Path) -> io::Result<Stat> {
        self.waiting.store(true, Ordering::SeqCst);
        let start = Instant::now();
        while !self.released.load(Ordering::SeqCst) {
            if start.elapsed() > Duration::from_secs(15) {
                return Err(io::ErrorKind::TimedOut.into());
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        Local.stat(path)
    }
    fn read(&self, path: &Path, limit: u64) -> io::Result<Contents> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        Local.read(path, limit)
    }
    fn write(&self, _: &Path, _: &[u8]) -> io::Result<()> {
        Err(io::ErrorKind::Unsupported.into())
    }
    fn remove(&self, _: &::std::path::Path) -> ::std::io::Result<()> {
        Err(::std::io::ErrorKind::Unsupported.into())
    }

    fn rename(&self, _: &::std::path::Path, _: &::std::path::Path) -> ::std::io::Result<()> {
        Err(::std::io::ErrorKind::Unsupported.into())
    }

    fn canonical(&self, path: &::std::path::Path) -> ::std::path::PathBuf {
        path.to_path_buf()
    }

    fn files(
        &self,
        _: &::std::path::Path,
        _: Option<&str>,
        _: ::rig_tools::workspace::Listing,
    ) -> ::std::io::Result<::rig_tools::workspace::Listed> {
        Ok(::rig_tools::workspace::Listed::default())
    }

    fn spawn(
        &self,
        _: &::rig_tools::process::Launcher,
        _: Option<&::std::path::Path>,
        _: &::std::ffi::OsStr,
        _: &[::std::ffi::OsString],
        _: ::rig_tools::process::Spawn,
    ) -> ::std::io::Result<::rig_tools::process::Process> {
        Err(::std::io::ErrorKind::Unsupported.into())
    }
}
#[derive(Resource, Default)]
struct Trace {
    idle: bool,
    settled: Vec<String>,
    gated: Vec<String>,
}
fn open(
    store: &MemoryStore,
    disk: Arc<Disk>,
    configure: impl FnOnce(&mut App),
) -> (App, Entity, Mock) {
    let (mut app, _) = app_on(store);
    let root = scratch_dir(&format!("acceptance-{}", std::process::id()));
    assert!(std::fs::write(root.join("remote.txt"), "body-Q").is_ok());
    let model = Model::from_stream_turns((0..8).map(|_| reply("answer-Q")));
    let connection = connect(&model);
    assert!(connection.is_some());
    app.insert_resource(ProjectRoot(root))
        .insert_resource(ProjectWorkspace(disk))
        .add_plugins((AgentPlugin, SessionLogPlugin, AttachPlugin, RedactPlugin))
        .init_resource::<Trace>()
        .add_observer(move |event: On<Add<Agent>>, mut cmd: Commands| {
            if let Some(c) = connection.clone() {
                cmd.entity(event.entity).insert(c);
            }
        })
        .add_observer(
            |event: On<Add<Settled>>, mail: Query<&Incoming>, mut trace: ResMut<Trace>| {
                if let Ok(m) = mail.get(event.entity) {
                    trace.settled.push(m.text().into());
                }
            },
        )
        .add_systems(PostUpdate, |work: Work, mut trace: ResMut<Trace>| {
            trace.idle = work.idle()
        })
        .add_systems(
            AgentPass,
            (|mut mail: Query<(&Incoming, &mut Decision), ReadyToStart>,
              mut trace: ResMut<Trace>| {
                for (m, mut decision) in &mut mail {
                    trace.gated.push(m.text().into());
                    if m.text().starts_with("deny-") {
                        decision.decide(Decider::plugin("policy"), Outcome::refused("no"));
                    }
                }
            })
            .in_set(Stage::Gate),
        );
    collect::<Recalled>(&mut app);
    configure(&mut app);
    app.finish();
    app.update();
    let a = first_agent(app.world_mut()).unwrap_or_else(|| panic!("missing root"));
    (app, a, model)
}
fn send(app: &mut App, a: Entity, m: Incoming) -> Entity {
    let id = app.world_mut().spawn((m, ForAgent(a))).id();
    app.update();
    id
}
fn wait(app: &mut App, done: impl Fn(&App) -> bool) {
    let start = Instant::now();
    loop {
        app.update();
        if done(app) {
            return;
        }
        assert!(start.elapsed() < Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(2));
    }
}
fn finish(app: &mut App) {
    wait(app, |app| app.world().resource::<Trace>().idle);
    app.update();
}
fn history(app: &App, a: Entity) -> String {
    format!(
        "{:?}",
        app.world().get::<Conversation>(a).map(|c| c.messages())
    )
}
fn back(app: &App) -> String {
    app.world()
        .resource::<Collected<Recalled>>()
        .0
        .iter()
        .map(|r| r.text.as_str())
        .collect::<Vec<_>>()
        .join("\n")
}
fn raw(store: &MemoryStore) -> String {
    let mut bytes = vec![];
    for log in store.logs().unwrap_or_else(|e| panic!("{e}")) {
        bytes.extend(store.read_log(&log).unwrap_or_else(|e| panic!("{e}")));
    }
    String::from_utf8_lossy(&bytes).into_owned()
}
fn ordered(s: &str, items: &[&str]) {
    assert!(
        items.iter().all(|t| s.matches(t).count() == 1)
            && items.iter().map(|t| s.find(t)).is_sorted(),
        "{items:?}: {s}"
    );
}
fn sent(model: &Mock) -> String {
    model
        .requests()
        .last()
        .map(|r| serde_json::to_string(&r.chat_history).unwrap_or_default())
        .unwrap_or_default()
}
fn pair(app: &mut App, a: Entity, disk: &Disk) {
    send(app, a, Incoming::new("first-Q @remote.txt", Steer));
    send(app, a, Incoming::new("second-Q", Steer));
    wait(app, |_| disk.waiting.load(Ordering::SeqCst));
}
#[test]
fn p07_waiting_is_work_not_an_answer() {
    let disk = Arc::new(Disk::default());
    let (mut app, a, model) = open(&MemoryStore::default(), disk.clone(), |_| {});
    pair(&mut app, a, &disk);
    let trace = app.world().resource::<Trace>();
    assert!(!trace.idle && trace.settled.is_empty());
    assert_eq!(model.request_count(), 0);
    assert!(!history(&app, a).contains("-Q"));
    disk.released.store(true, Ordering::SeqCst);
    finish(&mut app);
    ordered(&sent(&model), &["body-Q", "first-Q", "second-Q"]);
    assert_eq!(disk.reads.load(Ordering::SeqCst), 1);
    assert_eq!(app.world().resource::<Trace>().settled.len(), 2);
}
#[test]
fn p08_stop_while_reading() {
    let disk = Arc::new(Disk::default());
    let (mut app, a, model) = open(&MemoryStore::default(), disk.clone(), |_| {});
    pair(&mut app, a, &disk);
    app.world_mut().trigger(StopTurn::new(a));
    app.update();
    disk.released.store(true, Ordering::SeqCst);
    finish(&mut app);
    ordered(&back(&app), &["first-Q @remote.txt", "second-Q"]);
    assert_eq!(model.request_count(), 0);
    assert!(!history(&app, a).contains("-Q"));
}
#[test]
fn p09_exit_draft_never_written_raw() {
    let store = MemoryStore::default();
    let (mut app, a, _) = open(&store, Arc::default(), |_| {});
    app.add_systems(
        PostUpdate,
        move |mut cmd: Commands, mut exit: MessageWriter<AppExit>| {
            cmd.trigger(Deliver::new(
                a,
                "draft-Q DB_PASSWORD=QuartzExample7788",
                Queue,
            ));
            exit.write(AppExit::Success);
        },
    );
    app.update();
    drop(app);
    let log = raw(&store);
    assert!(!log.contains("QuartzExample7788"));
    let (mut app, a, model) = open(&store, Arc::default(), |_| {});
    finish(&mut app);
    ordered(&back(&app), &["draft-Q DB_PASSWORD="]);
    assert!(!back(&app).contains("QuartzExample7788"));
    assert!(!history(&app, a).contains("draft-Q"));
    assert_eq!(model.request_count(), 0);
}
#[test]
fn p10_same_batch_learns_secret() {
    let store = MemoryStore::default();
    let (mut app, a, model) = open(&store, Arc::default(), |_| {});
    for t in [
        "earlier-Q QuartzExample9944",
        "later-Q DB_PASSWORD=QuartzExample9944",
    ] {
        app.world_mut().trigger(Deliver::new(a, t, Steer));
    }
    finish(&mut app);
    for s in [raw(&store), history(&app, a), sent(&model)] {
        assert!(s.contains("earlier-Q") && s.contains("later-Q"));
        assert!(!s.contains("QuartzExample9944"), "{s}");
    }
}
