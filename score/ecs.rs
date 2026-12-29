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
