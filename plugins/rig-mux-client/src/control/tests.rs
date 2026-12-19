use super::*;

#[test]
fn late_discovery_updates_the_open_picker_and_its_actions_together() {
    let mut app = App::new();
    let (tx, rx) = bounded(1);
    let route = Route {
        name: "host".into(),
        environment: "stable".into(),
        launcher: String::new(),
        directory: "/work".into(),
        remote: None,
    };
    let directory = Directory(vec![Environment {
        route,
        rows: vec![],
        listing: Some(rx),
        offline: false,
    }]);
    let workspace = Workspace::default();
    let menu = app.world_mut().spawn(listing(&workspace, &directory)).id();
    app.insert_resource(directory)
        .insert_resource(workspace)
        .add_systems(Update, collect);
    app.update();
    assert!(
        tx.send(Some(vec![("sibling".into(), "running".into())]))
            .is_ok()
    );
    app.update();
    let row = app
        .world()
        .get::<Picker>(menu)
        .and_then(|p| p.items.iter().position(|i| i.label.contains("sibling")));
    let target = row.and_then(|index| app.world().get::<Menu>(menu)?.0.get(index));
    assert!(
        matches!(target,Some(Action::Open(route,Some(id))) if id=="sibling" && route.environment=="stable")
    );
}
