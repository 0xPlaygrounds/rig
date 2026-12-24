use super::*;

#[test]
fn registry_names_have_one_owner() {
    let Ok(name) = "observe".try_into() else { return };
    let definition = ToolDefinition::new(name, "observe", serde_json::json!({}));
    let tool = |owner| VoiceTool { definition: definition.clone(), owner };
    let mut registry = VoiceToolRegistry::default();
    assert_eq!(registry.register(tool("first")), Ok(1));
    assert_eq!(registry.register(tool("first")), Ok(2));
    assert_eq!(registry.definitions().len(), 1);
    assert_eq!(registry.register(tool("second")), Err(NameTaken { name: "observe".into(), owner: "first" }));
    assert_eq!(registry.revision(), 2);
}

#[test]
fn lease_excludes_deadline() {
    let expires_at = Instant::now();
    let lease = VoiceVisualizer { expires_at };
    assert!(lease.active(expires_at - std::time::Duration::from_millis(1)));
    assert!(!lease.active(expires_at));
}
