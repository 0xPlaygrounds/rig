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
