use DeliveryMode::*;
use rig_core::Model;
use rig_core::catalog::Catalog;
use rig_core::effect::{EffectKind, FamilyDescriptor, HandlerDescriptor, HandlerKey};
use rig_core::operation::Completion;
use rig_core::serve::adapters::ModelAdapter;
use rig_core::serve::{Dispatch, ErasedHandler, Reply, Serve};
use rig_core::test_utils::{MockRuntime, MockScript, MockStreamEvent};
use rig_ecs::effects::Handler;
use rig_ecs::prelude::*;
use rig_ecs::session_log::SessionStore;
use rig_memory::MemoryStore;
use std::time::{Duration, Instant};

type Mock = Model<MockScript, MockRuntime>;

struct Pending;
impl Serve for Pending {
    fn descriptor(&self) -> HandlerDescriptor {
        HandlerDescriptor {
            key: HandlerKey::from("waiting"),
            family: FamilyDescriptor::Custom {
                kind: "test:waiting".into(),
            },
            layers: Vec::new(),
        }
    }
    async fn serve(&self, _: EffectKind, _: Dispatch) -> Reply {
        Reply::Stream(Box::pin(futures::stream::pending()))
    }
}

#[derive(Default, Resource)]
struct Seen {
    edits: usize,
    records: Vec<MessageRecord>,
    back: Vec<String>,
    gate: Vec<String>,
    delivered: Vec<(String, bool, bool)>,
}
fn open(
    store: &MemoryStore,
    stall: bool,
    resume: bool,
    configure: impl FnOnce(&mut App),
) -> (App, Mock) {
    let model = Model::from_stream_turns((0..8).map(|n| {
        vec![
            MockStreamEvent::text(format!("reply-{n}")),
            MockStreamEvent::final_response_with_default_usage(),
        ]
    }));
    let spec = Catalog::builtin()
        .resolve("deepseek/deepseek-flash")
        .unwrap_or_else(|e| panic!("{e:?}"))
        .shared();
    let handler = if stall {
        Handler(ErasedHandler::new(Pending))
    } else {
        Handler(ErasedHandler::new(ModelAdapter::<Completion>::new(
            spec.reference(),
            model.clone(),
        )))
    };
    let connection = Connection { spec, handler };
    let mut app = App::new();
    app.add_plugins((TaskPoolPlugin::default(), AgentPlugin, SessionLogPlugin))
        .insert_resource(SessionStore::new(store.clone()))
        .init_resource::<Seen>()
        .add_observer(move |event: On<Add<Agent>>, mut cmd: Commands| {
            cmd.entity(event.entity).insert(connection.clone());
        })
        .add_observer(
            |event: On<Add<Settled>>,
             messages: Query<(&Incoming, Has<DeliveredIn>, Has<DeliveredAs>)>,
             mut seen: ResMut<Seen>| {
                if let Ok((m, turn, entry)) = messages.get(event.entity) {
                    seen.delivered.push((m.text().into(), turn, entry));
                }
            },
        )
        .add_systems(
            Last,
            |mut read: MessageReader<EffectRecorded>, mut seen: ResMut<Seen>| {
                seen.records
                    .extend(read.read().filter_map(|r| MessageRecord::read(&r.0.kind)));
            },
        )
        .add_systems(
            Last,
            |mut read: MessageReader<Recalled>, mut seen: ResMut<Seen>| {
                seen.back.extend(read.read().map(|r| r.text.clone()));
            },
        )
        .add_systems(
            AgentPass,
            (
                move |turns: Query<Entity, (With<TurnOf>, With<Restored>)>, mut cmd: Commands| {
                    if resume {
                        for t in &turns {
                            cmd.entity(t).insert(CarryOn);
                        }
                    }
                },
                |mut mail: Query<(&Incoming, &mut Decision), ReadyToStart>,
                 mut seen: ResMut<Seen>| {
                    for (m, mut d) in &mut mail {
                        seen.gate.push(m.text().into());
                        if m.text().starts_with("deny-") {
                            d.decide(Decider::plugin("policy"), Outcome::refused("no"));
                        } else if m.text().starts_with("take-") {
                            d.decide(Decider::plugin("front"), Outcome::custom(true));
                        }
                    }
                },
            )
                .in_set(Stage::Gate),
        );
    configure(&mut app);
    app.finish();
    app.update();
    (app, model)
}
fn agent(app: &mut App) -> Entity {
    let world = app.world_mut();
    world
        .query_filtered::<Entity, With<Agent>>()
        .single(world)
        .unwrap_or_else(|e| panic!("{e:?}"))
}
fn history(app: &App, a: Entity) -> String {
    format!(
        "{:?}",
        app.world().get::<Conversation>(a).map(|c| c.messages())
    )
}
fn requests(model: &Mock) -> Vec<String> {
    model
        .requests()
        .iter()
        .map(|r| serde_json::to_string(&r.chat_history).unwrap_or_default())
        .collect()
}
fn finish(app: &mut App) {
    let start = Instant::now();
    loop {
        app.update();
        let w = app.world_mut();
        if w.query::<&TurnOf>().iter(w).next().is_none() {
            break;
        }
        assert!(start.elapsed() < Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(2));
    }
    app.update();
}
fn send(app: &mut App, a: Entity, m: Incoming) -> Entity {
    let id = app.world_mut().spawn((m, ForAgent(a))).id();
    app.update();
    id
}
fn begin(app: &mut App, a: Entity) {
    send(app, a, Incoming::new("launch-X", Steer));
    assert!(app.world().get::<ActiveTurn>(a).is_some());
}
fn busy(store: &MemoryStore) -> (App, Entity) {
    let (mut app, _) = open(store, true, false, |_| {});
    let a = agent(&mut app);
    begin(&mut app, a);
    (app, a)
}
fn note(text: &str, mode: DeliveryMode) -> Incoming {
    Incoming::new(text, mode).with_author(Author::plugin("watch"))
}
fn assert_once(s: &str, items: &[&str]) {
    assert!(
        items.iter().all(|t| s.matches(t).count() == 1)
            && items.iter().map(|t| s.find(t)).is_sorted(),
        "{items:?}: {s}"
    );
}
fn edit(app: &mut App, old: &'static str, new: &'static str, mode: DeliveryMode) {
    app.add_systems(
        AgentPass,
        (move |mut mail: Query<&mut Incoming>, mut seen: ResMut<Seen>| {
            for mut m in &mut mail {
                if m.text() == old && (new != old || m.mode != mode) {
                    seen.edits += 1;
                    if new != old {
                        *m.text_mut() = new.into();
                    }
                    m.mode = mode;
                }
            }
        })
        .in_set(PrepareSystems::Edit),
    );
}
#[test]
fn p01_revision_survives_two_crashes() {
    let store = MemoryStore::default();
    let (mut app, a) = busy(&store);
    send(&mut app, a, note("old-X", Queue));
    drop(app);
    let (mut app, _) = open(&store, true, true, |app| edit(app, "old-X", "new-X", Queue));
    app.update();
    assert_eq!(app.world().resource::<Seen>().edits, 1);
    drop(app);
    let (mut app, model) = open(&store, false, true, |_| {});
    finish(&mut app);
    let sent = requests(&model);
    assert_eq!(sent.len(), 2, "{sent:?}");
    let all = sent.join("");
    assert_once(&all, &["reply-0", "new-X"]);
    assert!(!all.contains("old-X"));
}
#[test]
fn p02_mode_changes_without_text_changes() {
    let store = MemoryStore::default();
    let (mut app, a) = busy(&store);
    send(&mut app, a, note("mode-X", Queue));
    edit(&mut app, "mode-X", "mode-X", Inform);
    // A quiet agent pass can skip Prepare. Wake it with work the gate takes.
    app.world_mut()
        .trigger(Deliver::new(a, "take-wake", Inform));
    app.update();
    assert_eq!(app.world().resource::<Seen>().edits, 1);
    drop(app);
    let (mut app, model) = open(&store, false, true, |_| {});
    finish(&mut app);
    assert_eq!(model.request_count(), 1);
    let a = agent(&mut app);
    assert_once(&history(&app, a), &["mode-X"]);
}
#[test]
fn p03_exit_is_not_a_gate() {
    let store = MemoryStore::default();
    let (mut app, _) = open(&store, false, false, |_| {});
    let a = agent(&mut app);
    app.add_systems(
        PostUpdate,
        move |mut cmd: Commands, mut exit: MessageWriter<AppExit>| {
            cmd.spawn((note("deny-X", Steer), ForAgent(a)));
            exit.write(AppExit::Success);
        },
    );
    app.update();
    drop(app);
    let (mut app, model) = open(&store, false, false, |_| {});
    finish(&mut app);
    assert_eq!(model.request_count(), 0);
    let a = agent(&mut app);
    assert!(!history(&app, a).contains("deny-X"));
    send(&mut app, a, Incoming::new("probe-X", Steer));
    finish(&mut app);
    assert_eq!(model.request_count(), 1);
    assert!(!requests(&model).join("").contains("deny-X"));
}
#[test]
fn p04_stop_returns_waiting_input_once() {
    let store = MemoryStore::default();
    let (mut app, a) = busy(&store);
    for text in ["first-X", "second-X"] {
        send(&mut app, a, Incoming::new(text, Queue));
    }
    app.world_mut().trigger(StopTurn::new(a));
    finish(&mut app);
    assert_once(
        &app.world().resource::<Seen>().back.join(" "),
        &["first-X", "second-X"],
    );
    drop(app);
    let (mut app, model) = open(&store, false, false, |_| {});
    finish(&mut app);
    assert!(app.world().resource::<Seen>().back.is_empty());
    assert_eq!(model.request_count(), 0);
}
#[test]
fn p05_gate_takeover_and_delivery_receipts() {
    let store = MemoryStore::default();
    let (mut app, model) = open(&store, false, false, |_| {});
    let a = agent(&mut app);
    for text in ["take-X", "deny-X", "allow-X"] {
        app.world_mut().trigger(Deliver::new(a, text, Steer));
    }
    finish(&mut app);
    let seen = app.world().resource::<Seen>();
    assert_eq!(seen.delivered.len(), 3);
    assert!(seen.records.contains(&MessageRecord {
        text: "allow-X".into(),
        author: Author::user(),
        mode: Steer
    }));
    assert!(seen.delivered.contains(&("allow-X".into(), true, true)));
    assert!(
        seen.delivered
            .iter()
            .all(|(t, i, j)| t == "allow-X" || (!i && !j))
    );
    let sent = requests(&model).join("");
    assert_once(&sent, &["allow-X"]);
    assert!(!sent.contains("take-X") && !sent.contains("deny-X"));
}
#[test]
fn p06_restart_does_not_resume_by_itself() {
    let store = MemoryStore::default();
    let (mut app, a) = busy(&store);
    send(&mut app, a, note("report-X", AfterCalls));
    drop(app);
    let (mut app, model) = open(&store, false, false, |_| {});
    finish(&mut app);
    let a = agent(&mut app);
    assert_eq!(model.request_count(), 0);
    assert_once(&history(&app, a), &["report-X"]);
    assert!(app.world().resource::<Seen>().gate.is_empty());
}
