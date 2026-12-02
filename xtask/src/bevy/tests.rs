use super::*;
use serde_json::json;

fn metadata() -> Value {
    let requirement = format!("={BEVY_VERSION}");
    json!({"workspace_members":["agent_no_tokio"], "packages": [
        {"id":"agent_no_tokio", "name":"agent_no_tokio", "source":null, "dependencies":[{"name":"bevy_tasks", "source":CRATES_IO, "req":requirement}]},
        {"name":"bevy_tasks", "version":BEVY_VERSION, "source":CRATES_IO, "dependencies":[]},
        {"name":"local-fixture", "source":null, "dependencies":[]}
    ]})
}

#[test]
fn the_exact_pin_and_non_bevy_paths_are_allowed() {
    check(&metadata()).unwrap();
}

#[test]
fn bevy_git_path_and_alternate_registry_sources_fail() {
    for source in [
        Value::Null,
        json!("git+https://example.invalid/bevy"),
        json!("registry+https://example.invalid/index"),
    ] {
        let mut resolved = metadata();
        resolved["packages"][1]["source"] = source.clone();
        assert!(check(&resolved).is_err());
        let mut declared = metadata();
        declared["packages"][0]["dependencies"][0]["source"] = source;
        assert!(check(&declared).is_err());
    }
}

#[test]
fn missing_inventory_is_not_a_pass() {
    assert!(check(&json!({"packages":[]})).is_err());
    assert!(check(&json!({})).is_err());
}

#[test]
fn workspace_requirements_must_be_the_exact_bevy_pin() {
    for requirement in [
        "*",
        "^0.19.1",
        "^0.20.0",
        "=0.20.0",
        "=0.20.0-rc.2",
        "^0.20",
    ] {
        let mut declared = metadata();
        declared["packages"][0]["dependencies"][0]["req"] = json!(requirement);
        assert!(matches!(check(&declared), Err(Error::Requirement(..))));
    }
}

#[test]
fn the_bevy_crate_itself_is_held_to_the_pin() {
    let mut declared = metadata();
    declared["packages"][0]["dependencies"][0]["name"] = json!("bevy");
    check(&declared).unwrap();
    declared["packages"][0]["dependencies"][0]["req"] = json!("=0.20.0");
    assert!(matches!(check(&declared), Err(Error::Requirement(..))));
}

#[test]
fn transitive_requirements_need_not_match_the_workspace_pin() {
    let mut declared = metadata();
    declared["packages"][1]["dependencies"] = json!([
        {"name":"bevy_platform", "source":CRATES_IO, "req":"^0.20"}
    ]);
    check(&declared).unwrap();
}

fn graph(kind: Value) -> Value {
    let mut packages: Vec<Value> = BEVY_FREE
        .iter()
        .map(|name| json!({"id":name, "name":name}))
        .collect();
    packages.push(json!({"id":"bevy_ecs", "name":"bevy_ecs"}));
    let mut nodes: Vec<Value> = BEVY_FREE
        .iter()
        .map(|name| json!({"id":name, "deps":[]}))
        .collect();
    nodes[1]["deps"] = json!([{"pkg":"bevy_ecs", "dep_kinds":[{"kind":kind}]}]);
    nodes.push(json!({"id":"bevy_ecs", "deps":[]}));
    json!({"workspace_members":BEVY_FREE, "packages":packages, "resolve":{"nodes":nodes}})
}

#[test]
fn a_library_crate_may_reach_bevy_only_through_dev_or_build_edges() {
    check_free(&graph(json!("dev"))).unwrap();
    assert!(matches!(
        check_free(&graph(Value::Null)),
        Err(Error::Linked("rig-core", name)) if name == "bevy_ecs"
    ));
}
