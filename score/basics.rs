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
#[test]
fn s07() {
    let store = MemoryStore::default();
    let (mut app, a) = busy(&store, Arc::default());
    send(&mut app, a, plugin("before-Z", Queue));
    drop(app);
    let (mut app, a, model) = open(&store, Arc::default(), |app| {
        app.add_systems(
            AgentPass,
            (|mut mail: Query<&mut Incoming>| {
                for mut m in &mut mail {
                    if m.text() == "before-Z" {
                        *m.text_mut() = "after-Z TOKEN=ExampleSentinel05555".into();
                    }
                }
            })
            .in_set(PrepareSystems::Edit),
        );
    });
    finish(&mut app);
    assert_eq!(model.request_count(), 0);
    send(&mut app, a, Incoming::new("probe-Z", Steer));
    finish(&mut app);
    for s in [raw(&store), history(&app, a), sent(&model)] {
        assert!(
            s.contains("after-Z TOKEN=") && !s.contains("ExampleSentinel05555"),
            "{s}"
        );
    }
    drop(app);
    let (mut app, a, _) = open(&store, Arc::default(), |_| {});
    finish(&mut app);
    ordered(&history(&app, a), &["after-Z", "probe-Z"]);
}
#[derive(Resource, Default)]
struct Reports(usize);
#[test]
fn s08() {
    let store = MemoryStore::default();
    let (mut app, a) = busy(&store, Arc::default());
    app.init_resource::<Reports>().add_observer(
        |e: On<Add<Settled>>,
         turns: Query<&ForAgent, With<TurnOutcome>>,
         mut cmd: Commands,
         mut count: ResMut<Reports>| {
            if let Ok(&ForAgent(a)) = turns.get(e.entity) {
                count.0 += 1;
                cmd.spawn((
                    plugin("deny-late-Z TOKEN=ExitSynthetic77333", Inform),
                    ForAgent(a),
                ));
            }
        },
    );
    app.world_mut().write_message(AppExit::Success);
    app.update();
    assert_eq!(app.world().resource::<Reports>().0, 1);
    drop(app);
    let log = raw(&store);
    assert!(!log.contains("ExitSynthetic77333"));
    let (mut app, b, m) = open(&store, Arc::default(), |_| {});
    finish(&mut app);
    assert!(!history(&app, b).contains("deny-late-Z"));
    assert_eq!(m.request_count(), 0);
    let _ = a;
}
#[test]
fn s09() {
    let store = MemoryStore::default();
    let disk = Arc::new(Disk::default());
    let (mut app, a, m) = open(&store, disk.clone(), |_| {});
    send(&mut app, a, Incoming::new("common-Z", Steer));
    finish(&mut app);
    assert_eq!(m.request_count(), 1);
    let key = app.world().get::<AgentId>(a).map(|id| id.0.clone());
    pair(&mut app, a, &disk);
    app.world_mut().spawn(ForkAgent::new(a, None));
    app.update();
    let w = app.world_mut();
    assert_eq!(w.query::<&AgentId>().iter(w).count(), 2);
    disk.released.store(true, Ordering::SeqCst);
    finish(&mut app);
    drop(app);
    let (mut app, _, m) = open(&store, disk, |_| {});
    finish(&mut app);
    assert_eq!(m.request_count(), 0);
    let w = app.world_mut();
    let saved: Vec<_> = w
        .query::<(Entity, &AgentId)>()
        .iter(w)
        .map(|(a, id)| (a, Some(id.0.clone()) == key))
        .collect();
    assert_eq!(saved.len(), 2);
    for (e, source) in saved {
        let h = history(&app, e);
        ordered(&h, &["common-Z"]);
        assert_eq!(h.matches("first-Q").count(), usize::from(source));
        assert_eq!(h.matches("second-Q").count(), usize::from(source));
    }
    assert!(back(&app).is_empty());
}
#[test]
fn s10() {
    let store = MemoryStore::default();
    let disk = Arc::new(Disk::default());
    let (mut app, a) = busy(&store, disk.clone());
    let skill =
        Incoming::new("skill-Z @remote.txt", Queue).with_author(Author::user().titled("skill"));
    send(&mut app, a, skill);
    disk.released.store(true, Ordering::SeqCst);
    wait(&mut app, |app| {
        app.world()
            .resource::<Trace>()
            .gated
            .iter()
            .any(|t| t.contains("skill-Z"))
    });
    app.update();
    assert_eq!(disk.reads.load(Ordering::SeqCst), 1);
    drop(app);
    let (mut app, a, m) = open(&store, disk.clone(), |_| {});
    finish(&mut app);
    assert_eq!(m.request_count(), 0);
    assert!(app.world().resource::<Trace>().gated.is_empty());
    assert_eq!(disk.reads.load(Ordering::SeqCst), 1);
    ordered(&history(&app, a), &["body-Q", "skill-Z"]);
    send(&mut app, a, Incoming::new("probe-Z", Steer));
    finish(&mut app);
    ordered(&sent(&m), &["body-Q", "skill-Z", "probe-Z"]);
}
#[test]
fn s11() {
    let store = MemoryStore::default();
    let disk = Arc::new(Disk::default());
    let (mut app, a, m) = open(&store, disk.clone(), |_| {});
    pair(&mut app, a, &disk);
    send(&mut app, a, plugin("watch-Z", Steer));
    app.update();
    let before = history(&app, a);
    disk.released.store(true, Ordering::SeqCst);
    finish(&mut app);
    assert!(
        !before.contains("watch-Z") && !before.contains("first-Q"),
        "{before}"
    );
    ordered(&sent(&m), &["body-Q", "first-Q", "second-Q", "watch-Z"]);
}
#[test]
fn s12() {
    let store = MemoryStore::default();
    let disk = Arc::new(Disk::default());
    let (mut app, a) = busy(&store, disk.clone());
    pair(&mut app, a, &disk);
    app.world_mut().write_message(AppExit::Success);
    app.update();
    let early = back(&app);
    disk.released.store(true, Ordering::SeqCst);
    drop(app);
    let (mut app, a, m) = open(&store, disk, |_| {});
    finish(&mut app);
    assert_eq!(m.request_count(), 0);
    ordered(&(early + &back(&app)), &["first-Q @remote.txt", "second-Q"]);
    assert!(!history(&app, a).contains("first-Q"));
    drop(app);
    let (mut app, _, m) = open(&store, Arc::default(), |_| {});
    finish(&mut app);
    assert!(back(&app).is_empty());
    assert_eq!(m.request_count(), 0);
}
