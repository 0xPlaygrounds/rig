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
use rig_memory::Store;
fn by_id(app: &mut App, id: &str) -> Entity {
    let w = app.world_mut();
    w.query::<(Entity, &AgentId)>()
        .iter(w)
        .find(|(_, n)| n.0 == id)
        .map(|(e, _)| e)
        .unwrap_or_else(|| panic!("missing {id}"))
}
fn label(app: &App, a: Entity) -> String {
    app.world()
        .get::<AgentId>(a)
        .map(|n| n.0.clone())
        .unwrap_or_default()
}
#[test]
fn s01() {
    for repeat in [false, true] {
        let store = MemoryStore::default();
        let (mut app, a) = busy(&store);
        let source = label(&app, a);
        let b = spawn_root(app.world_mut(), ()).id();
        let dest = label(&app, b);
        begin(&mut app, b);
        send(&mut app, a, note("route-J", Queue));
        send(&mut app, b, note("fixed-J", Queue));
        drop(app);
        let target = dest.clone();
        let (mut app, _) = open(&store, true, true, move |app| {
            app.add_systems(
                AgentPass,
                (move |mut cmd: Commands,
                       mail: Query<(Entity, &Incoming)>,
                       agents: Query<(Entity, &AgentId)>| {
                    for (e, m) in &mail {
                        if m.text() == "route-J" {
                            if let Some((b, _)) = agents.iter().find(|(_, id)| id.0 == target) {
                                cmd.entity(e).insert(ForAgent(b));
                            }
                        }
                    }
                })
                .in_set(PrepareSystems::Edit),
            );
        });
        app.update();
        drop(app);
        if repeat {
            let (mut app, _) = open(&store, true, true, |app| {
                edit(app, "route-J", "revision-J", AfterCalls)
            });
            app.update();
            drop(app);
        }
        let (mut app, model) = open(&store, false, true, |_| {});
        finish(&mut app);
        let a = by_id(&mut app, &source);
        let b = by_id(&mut app, &dest);
        let one = history(&app, a);
        let two = history(&app, b);
        assert!(!one.contains("-J"), "{one}");
        assert_once(&two, &["fixed-J"]);
        let expected = if repeat { "revision-J" } else { "route-J" };
        assert_once(&two, &[expected]);
        assert_eq!(two.matches("-J").count(), 2);
        assert_eq!(model.request_count(), if repeat { 4 } else { 3 });
        drop(app);
        let (mut app, model) = open(&store, false, false, |_| {});
        finish(&mut app);
        let b = by_id(&mut app, &dest);
        assert_eq!(history(&app, b).matches("-J").count(), 2);
        assert_eq!(model.request_count(), 0);
    }
}
#[test]
fn s02() {
    orphan(false);
}
#[test]
fn s16() {
    orphan(true);
}
fn orphan(retire: bool) {
    let store = MemoryStore::default();
    let (mut app, a) = busy(&store);
    let key = label(&app, a);
    let id = send(&mut app, a, note("gone-J", Queue));
    if retire {
        let b = spawn_root(app.world_mut(), ()).id();
        app.world_mut().entity_mut(id).insert(ForAgent(b));
        app.world_mut().trigger(Retire { entity: b });
    } else {
        app.world_mut().entity_mut(id).remove::<ForAgent>();
    }
    app.update();
    drop(app);
    let (mut app, model) = open(&store, false, true, |_| {});
    finish(&mut app);
    let a = by_id(&mut app, &key);
    assert!(!history(&app, a).contains("gone-J"));
    assert!(!requests(&model).join("").contains("gone-J"));
    assert!(app.world().resource::<Seen>().back.is_empty());
}
#[test]
fn s03() {
    replacement(false);
}
#[test]
fn s17() {
    replacement(true);
}
fn replacement(quit: bool) {
    let store = MemoryStore::default();
    let (mut app, a) = busy(&store);
    let old = send(&mut app, a, Incoming::new("obsolete-J", Queue));
    let new = app
        .world_mut()
        .spawn((Incoming::new("actual-J", Queue), ForAgent(a)))
        .id();
    app.world_mut().entity_mut(old).insert(SupersededBy(new));
    app.update();
    app.update();
    if quit {
        app.world_mut().write_message(AppExit::Success);
        app.update();
    }
    let before = app.world().resource::<Seen>().back.join(" ");
    drop(app);
    let (mut app, model) = open(&store, false, !quit, |_| {});
    finish(&mut app);
    let a = agent(&mut app);
    let output = format!(
        "{before} {} {}",
        history(&app, a),
        app.world().resource::<Seen>().back.join(" ")
    );
    assert!(!output.contains("obsolete-J"), "{output}");
    assert_once(&output, &["actual-J"]);
    assert!(!requests(&model).join("").contains("obsolete-J"));
}
#[test]
fn s04() {
    let store = MemoryStore::default();
    let (mut app, a) = busy(&store);
    let key = label(&app, a);
    send(&mut app, a, note("original-J", AfterCalls));
    app.world_mut().write_message(AppExit::Success);
    app.update();
    drop(app);
    let (mut app, model) = open(&store, false, false, |_| {});
    finish(&mut app);
    let a = by_id(&mut app, &key);
    assert_once(&history(&app, a), &["original-J"]);
    assert_eq!(model.request_count(), 0);
    assert!(app.world().resource::<Seen>().gate.is_empty());
    assert!(
        !app.world()
            .resource::<Seen>()
            .back
            .join(" ")
            .contains("original-J")
    );
}
const BEFORE_AFTER_CALLS: &str = r#"{"seq":0,"n":0,"t":1798415916078,"type":"header","format":"rig-session/4","log":"e6f2ac8d-e607-4d48-b5db-651bcac7ac78","lineage":5165806157764728218}
{"seq":1,"n":1,"t":1798415916084,"type":"state","key":"rig_ecs::agent::ToolAccess","value":"All"}
{"seq":2,"n":5,"t":1798415916104,"type":"push","entries":[{"message":{"role":"user","content":[{"type":"text","text":"legacy-start"}]},"id":0}]}
{"seq":3,"n":6,"t":1798415916105,"by":{"kind":"rig"},"type":"aside","id":0,"aside":{"kind":"rig.turn","after":0,"author":{"kind":"rig"},"value":{"index":0,"start":0}}}
{"seq":4,"n":7,"t":1798415916120,"by":{"kind":"rig"},"type":"aside","id":1,"aside":{"kind":"rig.inbox","after":0,"author":{"kind":"rig"},"value":{"author":{"kind":"user"},"literal":false,"mode":"queue","parts":[{"text":"legacy-later"}]}}}
{"seq":5,"n":8,"t":1798415916133,"by":{"kind":"rig"},"type":"aside","id":2,"aside":{"kind":"rig.inbox","after":0,"author":{"kind":"rig"},"value":{"author":{"kind":{"plugin":"fixture"}},"literal":false,"mode":"note","parts":[{"text":"legacy-info"}]}}}
{"seq":6,"n":9,"t":1798415916143,"by":{"kind":"rig"},"type":"aside","id":3,"aside":{"kind":"rig.inbox","after":0,"author":{"kind":"rig"},"value":{"author":{"kind":"user"},"literal":false,"mode":"steer","parts":[{"text":"legacy-now"}]}}}
"#;
#[test]
fn s05() {
    let store = MemoryStore::default();
    assert!(
        store
            .append_log(
                "e6f2ac8d-e607-4d48-b5db-651bcac7ac78",
                0,
                BEFORE_AFTER_CALLS.as_bytes()
            )
            .is_ok()
    );
    for run in 0..2 {
        let (mut app, model) = open(&store, false, false, |_| {});
        finish(&mut app);
        let a = agent(&mut app);
        let h = history(&app, a);
        let r = app.world().resource::<Seen>().back.join(" ");
        assert_eq!(model.request_count(), 0);
        assert_once(&h, &["legacy-start", "legacy-info"]);
        for t in ["legacy-later", "legacy-now"] {
            assert!(!h.contains(t));
            assert_eq!(r.matches(t).count(), usize::from(run == 0));
        }
    }
}
#[test]
fn s06() {
    let store = MemoryStore::default();
    let (mut app, a) = busy(&store);
    send(
        &mut app,
        a,
        Incoming::new("skill-J", Queue).with_author(Author::user().titled("skill")),
    );
    send(&mut app, a, Incoming::new("draft-J", Queue));
    drop(app);
    let (mut app, model) = open(&store, false, false, |_| {});
    finish(&mut app);
    let a = agent(&mut app);
    let h = history(&app, a);
    assert_once(&h, &["skill-J"]);
    assert!(!h.contains("draft-J"));
    let back = app.world().resource::<Seen>().back.join(" ");
    assert_once(&back, &["draft-J"]);
    assert!(!back.contains("skill-J"));
    assert_eq!(model.request_count(), 0);
}
#[test]
fn s18() {
    #[derive(Default, Resource)]
    struct Runs(usize);
    fn register(app: &mut App) {
        app.init_resource::<Runs>().add_command(
            "count",
            "Count",
            |In(_): In<NoArgs>, mut runs: ResMut<Runs>| runs.0 += 1,
        );
    }
    let store = MemoryStore::default();
    let (mut app, model) = open(&store, false, false, register);
    let a = agent(&mut app);
    app.add_systems(
        PostUpdate,
        move |mut cmd: Commands, mut exit: MessageWriter<AppExit>| {
            cmd.trigger(Deliver::new(a, "/count", Steer));
            exit.write(AppExit::Success);
        },
    );
    app.update();
    assert_eq!(app.world().resource::<Runs>().0, 0);
    assert_eq!(model.request_count(), 0);
    let early = app.world().resource::<Seen>().back.join(" ");
    drop(app);
    let (mut app, model) = open(&store, false, false, register);
    finish(&mut app);
    let a = agent(&mut app);
    assert_eq!(app.world().resource::<Runs>().0, 0);
    assert!(!history(&app, a).contains("/count"));
    assert_once(
        &(early + &app.world().resource::<Seen>().back.join(" ")),
        &["/count"],
    );
    send(&mut app, a, Incoming::new("/count", Steer));
    finish(&mut app);
    assert_eq!(app.world().resource::<Runs>().0, 1);
    assert_eq!(model.request_count(), 0);
}

#[test]
fn s19() {
    #[derive(Resource, Default)]
    struct CopyId(Option<String>);
    let store = MemoryStore::default();
    let (mut app, source) = busy(&store);
    let owner = label(&app, source);
    send(&mut app, source, note("source-only-Y", Queue));
    assert!(
        app.world()
            .resource::<Seen>()
            .gate
            .iter()
            .any(|t| t == "source-only-Y")
    );
    assert!(!history(&app, source).contains("source-only-Y"));
    // An open turn lies past the last forkable cut. Stop it cleanly and
    // request the fork at startup before the first gate pass settles mail.
    app.world_mut().write_message(AppExit::Success);
    app.update();
    assert!(!history(&app, source).contains("source-only-Y"));
    drop(app);
    let (mut app, model) = open(&store, false, false, |app| {
        app.init_resource::<CopyId>()
            .add_observer(
                |e: On<AgentForked>, ids: Query<&AgentId>, mut copy: ResMut<CopyId>| {
                    copy.0 = ids.get(e.fork).ok().map(|id| id.0.clone());
                },
            )
            .add_systems(
                PostStartup,
                |agents: Query<Entity, With<Agent>>, mut commands: Commands| {
                    for a in &agents {
                        commands.spawn(ForkAgent::new(a, None));
                    }
                },
            );
    });
    finish(&mut app);
    let copy = app
        .world()
        .resource::<CopyId>()
        .0
        .clone()
        .unwrap_or_else(|| panic!("fork failed"));
    assert_ne!(owner, copy);
    let source = by_id(&mut app, &owner);
    let fork = by_id(&mut app, &copy);
    assert_once(&history(&app, source), &["launch-X", "source-only-Y"]);
    assert_once(&history(&app, fork), &["launch-X"]);
    assert!(!history(&app, fork).contains("source-only-Y"));
    assert_eq!(model.request_count(), 0);
    drop(app);
    let (mut app, model) = open(&store, false, false, |_| {});
    finish(&mut app);
    let source = by_id(&mut app, &owner);
    let fork = by_id(&mut app, &copy);
    assert_eq!(model.request_count(), 0);
    let before = history(&app, fork);
    send(&mut app, fork, Incoming::new("fork-probe-Y", Steer));
    finish(&mut app);
    send(&mut app, source, Incoming::new("source-probe-Y", Steer));
    finish(&mut app);
    let sent = requests(&model);
    assert_eq!(sent.len(), 2);
    let first = sent.first().cloned().unwrap_or_default();
    let last = sent.last().cloned().unwrap_or_default();
    assert_once(&first, &["launch-X", "fork-probe-Y"]);
    assert_once(&last, &["launch-X", "source-only-Y", "source-probe-Y"]);
    assert!(
        !before.contains("source-only-Y") && !first.contains("source-only-Y"),
        "{before} / {first}"
    );
}
// Applicable only while ordinary incoming messages support gate holds.
#[test]
fn optional01() {
    #[derive(Resource, Default)]
    struct Blocked(Vec<Entity>);
    fn block(app: &mut App) {
        app.init_resource::<Blocked>().add_systems(
            AgentPass,
            (|mail: Query<(Entity, &Incoming), Without<Holds>>,
              mut commands: Commands,
              mut blocked: ResMut<Blocked>| {
                for (e, m) in &mail {
                    if m.text() == "draft-U" && blocked.0.is_empty() {
                        blocked.0.push(commands.spawn(HoldOf(e)).id());
                    }
                }
            })
            .in_set(Stage::Gate),
        );
    }
    let store = MemoryStore::default();
    let (mut app, m) = open(&store, false, false, block);
    let a = agent(&mut app);
    send(&mut app, a, Incoming::new("draft-U", Steer));
    app.update();
    assert_eq!(app.world().resource::<Blocked>().0.len(), 1);
    assert!(!history(&app, a).contains("draft-U"));
    assert_eq!(m.request_count(), 0);
    drop(app);
    let (mut app, m) = open(&store, false, false, block);
    let a = agent(&mut app);
    app.update();
    let hold = app.world().resource::<Blocked>().0.first().copied();
    // Loss of a still-preparing message on a crash is permitted. In
    // that case the restart cannot expose this state and gives no evidence.
    eprintln!("restored hold: {}", hold.is_some());
    send(&mut app, a, Incoming::new("next-U", Steer));
    finish(&mut app);
    let sent = requests(&m);
    assert!(
        !sent.join("").contains("draft-U") && !history(&app, a).contains("draft-U"),
        "{sent:?}"
    );
    assert_eq!(sent.len(), 1);
    assert_once(&sent.join(""), &["next-U"]);
    if let Some(e) = hold {
        app.world_mut().try_despawn(e);
        finish(&mut app);
        assert_once(&app.world().resource::<Seen>().back.join(" "), &["draft-U"]);
        assert_eq!(m.request_count(), 1);
    }
}
