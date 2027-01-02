use std::fs;

use rig_memory::MemoryStore;

use super::*;

fn listed(said: &Value, of: &str) -> Vec<String> {
    let items = said.get("items").and_then(Value::as_array).cloned();
    let text = |item: &Value| item.get(of).and_then(Value::as_str).map(str::to_owned);
    items.unwrap_or_default().iter().filter_map(text).collect()
}

/// Asks until the folder was looked through.
fn completes(world: &mut World, agent: Entity, text: &str) -> Value {
    for _ in 0..500 {
        let said = complete(world, agent, text);
        if said.get("more") == Some(&Value::Bool(false)) {
            return said;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    Value::Null
}

#[test]
fn a_file_is_found_by_a_part_of_its_name_from_where_the_agent_works() {
    let dir = tempfile::tempdir();
    let Ok(dir) = dir else {
        return assert!(dir.is_ok());
    };
    let root = dir.path().join("project");
    for (file, text) in [
        ("src/ink.rs", ""),
        ("docs/two words.md", ""),
        ("secret/ink.key", ""),
        (".gitignore", "secret/\n"),
    ] {
        let file = root.join(file);
        let made = file
            .parent()
            .is_some_and(|dir| fs::create_dir_all(dir).is_ok());
        assert!(made && fs::write(&file, text).is_ok());
    }
    assert!(fs::create_dir_all(root.join(".git")).is_ok());
    let mut world = World::new();
    world.insert_resource(ProjectRoot("/nowhere".into()));
    let agent = world.spawn(WorkDir(root)).id();

    let said = completes(&mut world, agent, "Zoë 🦊 see @ink");
    assert_eq!(
        listed(&said, "path"),
        ["src/ink.rs"],
        "not what git ignores: {said}"
    );
    assert_eq!(listed(&said, "text"), ["@src/ink.rs"]);
    assert_eq!(said.get("start"), Some(&json!(11)), "as a browser counts");
    let said = completes(&mut world, agent, "@two");
    assert_eq!(listed(&said, "text"), ["@\"docs/two words.md\""]);
    let said = completes(&mut world, agent, "@src");
    assert_eq!(said.pointer("/items/0/folder"), Some(&json!(true)));
    for none in ["", "ink", "me@ink.org", "@src/ink.rs is"] {
        assert!(
            listed(&completes(&mut world, agent, none), "path").is_empty(),
            "{none}"
        );
    }
}

#[test]
fn what_was_written_before_comes_once_and_the_newest_last() {
    let store = Arc::new(MemoryStore::default());
    let long = "x".repeat(LONG + 1);
    let lines = ["one", "two", "one", &long].map(|text| json!(text).to_string());
    let kept = format!("{}\nbroken\n{}\n", lines.join("\n"), json!("three\nlines"));
    assert!(rig_memory::Files::write_file(&*store, HISTORY, kept.as_bytes()).is_ok());
    let mut world = World::new();
    world.insert_resource(PluginData {
        session: store.clone(),
        project: store.clone(),
        user: store,
    });
    let said = writing(&mut world);
    assert_eq!(
        said.get("before"),
        Some(&json!(["two", "one", "three\nlines"]))
    );
}

#[test]
fn a_draft_that_was_thrown_away_is_the_newest_that_was_written() {
    let store = Arc::new(MemoryStore::default());
    let mut world = World::new();
    world.insert_resource(PluginData {
        session: store.clone(),
        project: store.clone(),
        user: store,
    });
    assert!(keep(&mut world, "never mind\n").is_ok());
    assert!(keep(&mut world, "two\nlines").is_ok());
    let said = writing(&mut world);
    assert_eq!(
        said.get("before"),
        Some(&json!(["never mind", "two\nlines"]))
    );
    // The terminal view has a history of its own, and its plugins.
    world.init_resource::<Messages<rig_tui::Sent>>();
    assert!(keep(&mut world, "for the view").is_ok());
    let mut sent = world.resource_mut::<Messages<rig_tui::Sent>>();
    let sent: Vec<_> = sent.drain().map(|sent| sent.0).collect();
    assert_eq!(sent, ["for the view"]);
    assert_eq!(writing(&mut world).get("before"), said.get("before"));
}

#[test]
fn each_agent_says_whose_it_is() {
    use rig_harness::rig_ecs::spawn::{AgentSpec, Origin, spawn};

    let (model, runs) = (crate::tests::calling("work"), Default::default());
    let mut running = crate::tests::Running::start(&MemoryStore::default(), &model, &runs);
    let top = running.entity();
    let world = running.world();
    let spec = AgentSpec {
        id: Some(AgentId("below".into())),
        ..AgentSpec::default()
    };
    assert!(spawn(world, Origin::ChildOf(top), spec).is_ok());
    let said = tree(world);
    let agents = said.get("agents").and_then(Value::as_array).cloned();
    let agents = agents.unwrap_or_default();
    let of = |name: Option<&str>| {
        let found = agents
            .iter()
            .find(|it| it.get("agent").and_then(Value::as_str) == name);
        found.and_then(|it| it.get("of").cloned())
    };
    let id = world.get::<AgentId>(top).map(|id| id.0.as_str());
    assert_eq!(of(id), Some(Value::Null), "{said}");
    assert_eq!(of(Some("below")), Some(json!(id)), "{said}");
}
