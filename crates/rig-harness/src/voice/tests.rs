use super::*;

#[test]
fn registry_names_have_one_owner() {
    let Ok(name) = "observe".try_into() else {
        return;
    };
    let definition = ToolDefinition::new(name, "observe", serde_json::json!({}));
    let tool = |owner| VoiceTool {
        definition: definition.clone(),
        owner,
    };
    let mut registry = VoiceToolRegistry::default();
    assert_eq!(registry.register(tool("first")), Ok(1));
    assert_eq!(registry.register(tool("first")), Ok(2));
    assert_eq!(registry.definitions().len(), 1);
    assert_eq!(
        registry.register(tool("second")),
        Err(NameTaken {
            name: "observe".into(),
            owner: "first"
        })
    );
    assert_eq!(registry.revision(), 2);
}

#[test]
fn lease_excludes_deadline() {
    let expires_at = Instant::now();
    let lease = VoiceVisualizer { expires_at };
    assert!(lease.active(expires_at - std::time::Duration::from_millis(1)));
    assert!(!lease.active(expires_at));
}

#[test]
fn cancellation_releases_the_approval_and_notifies_its_worker() {
    use rig_ecs::stage::HoldOf;
    let mut world = World::new();
    let cancel = CallCancel::new(None);
    let worker = cancel.token();
    let call = world
        .spawn((
            VoiceCall {
                session_generation: 2,
                call_id: 1,
                name: "desktop_act".into(),
                arguments: serde_json::json!({}),
                stamp: StopStamp(0),
            },
            cancel,
        ))
        .id();
    let approval = world.spawn(HoldOf(call)).id();
    VoiceCall::cancel(&mut world, call, "test", "stopped");
    world.flush();
    assert!(worker.is_cancelled());
    assert!(world.get_entity(approval).is_err());
    assert!(
        world
            .get::<Decision>(call)
            .and_then(Decision::get)
            .is_some_and(|o| o.0.is_err())
    );
}
