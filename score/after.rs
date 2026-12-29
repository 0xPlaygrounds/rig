//! Written after seeing the finalist. Independent of the locked score.
use DeliveryMode::*;
use bevy_ecs::system::RunSystemOnce;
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
    fn host_for(&self, path: &Path) -> Option<&str> {
        (!path.ends_with("local.txt")).then_some("test://slow")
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
    assert!(std::fs::write(root.join("local.txt"), "local-body-L").is_ok());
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
    collect::<Notice>(&mut app);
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
use rig_harness::rig_core::{
    effect::{EffectKind, FamilyDescriptor, HandlerDescriptor, HandlerKey},
    serve::{Dispatch, ErasedHandler, Reply, Serve},
};
use rig_harness::rig_ecs::effects::Handler;
struct Pending;
impl Serve for Pending {
    fn descriptor(&self) -> HandlerDescriptor {
        HandlerDescriptor {
            key: HandlerKey::from("test"),
            family: FamilyDescriptor::Custom {
                kind: "test:pending".into(),
            },
            layers: vec![],
        }
    }
    async fn serve(&self, _: EffectKind, _: Dispatch) -> Reply {
        std::future::pending().await
    }
}
fn busy(store: &MemoryStore, disk: Arc<Disk>) -> (App, Entity) {
    let (mut app, a, _) = open(store, disk, |_| {});
    let mut c = app
        .world_mut()
        .get_mut::<Connection>(a)
        .unwrap_or_else(|| panic!("missing mock"));
    c.handler = Handler(ErasedHandler::new(Pending));
    send(&mut app, a, Incoming::new("launch-Z", Steer));
    assert!(app.world().get::<ActiveTurn>(a).is_some());
    (app, a)
}
fn plugin(t: &str, mode: DeliveryMode) -> Incoming {
    Incoming::new(t, mode).with_author(Author::plugin("watch"))
}
fn disk() -> Arc<Disk> {
    let disk = Arc::new(Disk::default());
    disk.released.store(true, Ordering::SeqCst);
    disk
}

#[test]
fn after01_remote_contract() {
    let disk = disk();
    let (mut app, a, m) = open(&MemoryStore::default(), disk.clone(), |_| {});
    send(&mut app, a, Incoming::new("read-L @remote.txt", Steer));
    finish(&mut app);
    assert_eq!(m.request_count(), 1);
    let payload = sent(&m);
    ordered(&payload, &["read-L @remote.txt"]);
    if std::env::var_os("OLD_MAIL").is_some() {
        ordered(&payload, &["body-Q", "read-L"]);
        assert_eq!(disk.reads.load(Ordering::SeqCst), 1);
    } else {
        assert!(!disk.waiting.load(Ordering::SeqCst));
        assert_eq!(disk.reads.load(Ordering::SeqCst), 0);
        assert!(!payload.contains("body-Q"));
        let notices = &app.world().resource::<Collected<Notice>>().0;
        let note = "remote.txt is not attached";
        assert_eq!(
            notices.iter().filter(|n| n.text.contains(note)).count(),
            1,
            "{notices:?}"
        );
        ordered(&payload, &["<unattached", note, "file tools"]);
    }
}
#[test]
fn after02_single_frame_order() {
    let (mut app, a, m) = open(&MemoryStore::default(), disk(), |_| {});
    for msg in [
        Incoming::new("first-L @remote.txt", Steer),
        plugin("watch-L", Steer),
        Incoming::new("last-L", Steer),
    ] {
        app.world_mut().spawn((msg, ForAgent(a)));
    }
    finish(&mut app);
    let expected = ["first-L", "watch-L", "last-L"];
    ordered(&history(&app, a), &expected);
    ordered(&sent(&m), &expected);
    assert_eq!(m.request_count(), 1);
    assert_eq!(app.world().resource::<Trace>().settled.len(), 3);
}
fn queued(app: &mut App, a: Entity) {
    for text in ["first-L @remote.txt", "second-L"] {
        app.world_mut().trigger(Deliver::new(a, text, Queue));
    }
    app.update();
}
#[test]
fn after03_stop() {
    let (mut app, a) = busy(&MemoryStore::default(), disk());
    queued(&mut app, a);
    app.world_mut().trigger(StopTurn::new(a));
    finish(&mut app);
    assert!(!history(&app, a).contains("first-L"));
    let returned = back(&app);
    ordered(&returned, &["first-L @remote.txt", "second-L"]);
    assert_eq!(returned, "first-L @remote.txt\n\nsecond-L");
}
#[test]
fn after04_quit() {
    let store = MemoryStore::default();
    let (mut app, a) = busy(&store, disk());
    queued(&mut app, a);
    app.world_mut().write_message(AppExit::Success);
    app.update();
    let early = back(&app);
    drop(app);
    let (mut app, a, m) = open(&store, disk(), |_| {});
    finish(&mut app);
    assert_eq!(m.request_count(), 0);
    assert!(!history(&app, a).contains("first-L"));
    let returned = early + &back(&app);
    ordered(&returned, &["first-L @remote.txt", "second-L"]);
    drop(app);
    let (mut app, _, m) = open(&store, disk(), |_| {});
    finish(&mut app);
    assert_eq!(m.request_count(), 0);
    assert!(back(&app).is_empty());
    assert_eq!(returned, "first-L @remote.txt\n\nsecond-L");
}
#[test]
fn after05_local_snapshot() {
    let store = MemoryStore::default();
    let disk = disk();
    let (mut app, a) = busy(&store, disk.clone());
    send(
        &mut app,
        a,
        Incoming::new("skill-L @local.txt", Queue).with_author(Author::user().titled("skill")),
    );
    assert_eq!(disk.reads.load(Ordering::SeqCst), 1);
    assert!(raw(&store).contains("local-body-L"));
    drop(app);
    let (mut app, a, m) = open(&store, disk.clone(), |app| {
        let root = &app.world().resource::<ProjectRoot>().0;
        assert!(std::fs::write(root.join("local.txt"), "changed-body-L").is_ok());
    });
    finish(&mut app);
    assert_eq!(m.request_count(), 0);
    assert_eq!(disk.reads.load(Ordering::SeqCst), 1);
    assert!(app.world().resource::<Trace>().gated.is_empty());
    assert!(back(&app).is_empty());
    send(&mut app, a, Incoming::new("probe-L", Steer));
    finish(&mut app);
    let payload = sent(&m);
    ordered(&payload, &["local-body-L", "skill-L", "probe-L"]);
    assert!(!payload.contains("changed-body-L"));
    send(&mut app, a, Incoming::new("fresh-L @local.txt", Steer));
    finish(&mut app);
    ordered(&sent(&m), &["local-body-L", "changed-body-L", "fresh-L"]);
    assert_eq!(disk.reads.load(Ordering::SeqCst), 2);
}
#[test]
fn after06_takeover_and_resend() {
    let (mut app, a, m) = open(&MemoryStore::default(), disk(), |app| {
        app.add_systems(
            AgentPass,
            (|mut mail: Query<(&Incoming, &mut Decision), ReadyToStart>| {
                for (m, mut decision) in &mut mail {
                    if m.text() == "take-job-L" {
                        decision.decide(Decider::plugin("worker"), Outcome::custom(true));
                    }
                }
            })
            .in_set(Stage::Gate),
        );
    });
    send(&mut app, a, Incoming::new("take-job-L", Steer));
    finish(&mut app);
    assert!(!history(&app, a).contains("take-job-L"));
    assert_eq!(m.request_count(), 0);
    send(&mut app, a, Incoming::new("live-L", Steer));
    finish(&mut app);
    assert_eq!(m.request_count(), 1);
    send(&mut app, a, plugin("ready-L", Steer));
    finish(&mut app);
    let payload = sent(&m);
    assert!(!payload.contains("take-job-L"));
    ordered(&payload, &["live-L", "ready-L"]);
    assert_eq!(
        app.world().resource::<Trace>().gated,
        ["take-job-L", "live-L", "ready-L"]
    );
}
#[test]
fn after07_idle_and_acks() {
    let (mut app, a, m) = open(&MemoryStore::default(), disk(), |_| {});
    assert!(app.world().resource::<Trace>().idle);
    let id = app
        .world_mut()
        .spawn((Incoming::new("pending-L", Steer), ForAgent(a)))
        .id();
    let idle = app.world_mut().run_system_once(|work: Work| work.idle());
    assert!(matches!(idle, Ok(false)));
    assert!(app.world().resource::<Trace>().settled.is_empty());
    assert_eq!(m.request_count(), 0);
    app.update();
    assert!(
        app.world().get::<DeliveredAs>(id).is_some()
            || !app.world().resource::<Trace>().settled.is_empty()
    );
    finish(&mut app);
    assert_eq!(app.world().resource::<Trace>().settled, ["pending-L"]);
    ordered(&sent(&m), &["pending-L"]);
}
#[test]
fn after08_reload_boundary() {
    use rig_basics::reload::{ReloadPlugin, ReloadStatus};
    use rig_harness::host::exit::ExitPlugin;
    #[derive(Default, Resource, Debug)]
    struct Timeline(Vec<&'static str>);
    let (mut app, a, m) = open(&MemoryStore::default(), disk(), |app| {
        app.add_plugins((ReloadPlugin, ExitPlugin))
            .init_resource::<Timeline>()
            .add_observer(|_: On<Exit>, mut events: ResMut<Timeline>| {
                events.0.push("reload requested")
            })
            .add_observer(|_: On<Add<DeliveredAs>>, mut events: ResMut<Timeline>| {
                events.0.push("delivered")
            })
            .add_observer(|_: On<Add<ActiveTurn>>, mut events: ResMut<Timeline>| {
                events.0.push("turn")
            })
            .add_observer(|_: On<Remove<ActiveTurn>>, mut events: ResMut<Timeline>| {
                events.0.push("ended")
            });
    });
    app.world_mut().trigger(Deliver::new(a, "reload-L", Steer));
    app.insert_resource(ReloadStatus::Ready);
    wait(&mut app, |app| app.should_exit().is_some());
    let timeline = &app.world().resource::<Timeline>().0;
    let at = |t: &str| timeline.iter().position(|x| *x == t);
    assert!(
        at("ended").is_some() && at("ended") < at("reload requested"),
        "{timeline:?}, calls {}",
        m.request_count()
    );
    assert_eq!(m.request_count(), 1);
    ordered(&history(&app, a), &["reload-L", "answer-Q"]);
}
#[test]
fn after09_turn_boundary() {
    let (mut app, a, m) = open(&MemoryStore::default(), disk(), |app| {
        app.add_observer(
            |e: On<Add<ActiveTurn>>,
             mut cmd: Commands,
             mut once: bevy_ecs::prelude::Local<bool>| {
                if !std::mem::replace(&mut *once, true) {
                    cmd.trigger(Deliver::new(e.entity, "carry-L @remote.txt", AfterCalls));
                }
            },
        );
    });
    send(&mut app, a, Incoming::new("start-L", Steer));
    finish(&mut app);
    assert_eq!(m.request_count(), 2);
    ordered(&sent(&m), &["start-L", "answer-Q", "carry-L"]);
    assert!(back(&app).is_empty());
}
#[test]
fn after10_gate_on_arrival() {
    let (mut app, a, m) = open(&MemoryStore::default(), disk(), |_| {});
    let id = app
        .world_mut()
        .spawn((Incoming::new("deny-file-L @remote.txt", Steer), ForAgent(a)))
        .id();
    app.world_mut().trigger(Deliver::new(a, "allowed-L", Steer));
    finish(&mut app);
    assert_eq!(m.request_count(), 1);
    assert!(
        app.world()
            .resource::<Trace>()
            .gated
            .iter()
            .any(|s| s.starts_with("deny-file-L"))
    );
    assert!(app.world().get::<DeliveredAs>(id).is_none());
    for s in [history(&app, a), sent(&m)] {
        ordered(&s, &["allowed-L"]);
        assert!(
            !s.contains("deny-file-L") && !s.contains("body-Q") && !s.contains("remote.txt"),
            "{s}"
        );
    }
}
#[test]
fn after11_fork_after_delivery() {
    let store = MemoryStore::default();
    let disk = disk();
    let (mut app, a, m) = open(&store, disk.clone(), |_| {});
    send(&mut app, a, Incoming::new("shared-L @remote.txt", Steer));
    finish(&mut app);
    assert_eq!(m.request_count(), 1);
    app.world_mut().spawn(ForkAgent::new(a, None));
    app.update();
    drop(app);
    let (mut app, _, m) = open(&store, disk, |_| {});
    finish(&mut app);
    assert_eq!(m.request_count(), 0);
    let w = app.world_mut();
    let agents: Vec<_> = w.query_filtered::<Entity, With<Agent>>().iter(w).collect();
    assert_eq!(agents.len(), 2);
    for a in agents {
        ordered(&history(&app, a), &["shared-L", "answer-Q"]);
        send(&mut app, a, Incoming::new("probe-L", Steer));
        finish(&mut app);
        ordered(&sent(&m), &["shared-L", "probe-L"]);
    }
}
