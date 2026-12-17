use super::*;
use rig_core::message::{CallId, ToolName};

fn exchange(history: &mut History, text: &str) -> Option<u64> {
    let name = ToolName::new("lookup").ok()?;
    let call = AssistantContent::tool_call("reused", name.clone(), json!({}));
    let id = history.push(Msg::Assistant(AssistantMessage::new(vec![call])));
    history.push(Msg::tool_result(CallId::from_wire("reused"), name, text));
    Some(id.get())
}

#[test]
fn focus_is_a_reversible_request_edit_even_with_reused_wire_ids() {
    let mut history = History::new();
    let goal = history.push(Msg::user("goal"));
    let first = exchange(&mut history, "first").unwrap_or(u64::MAX);
    let second = exchange(&mut history, "second").unwrap_or(u64::MAX);
    let correction = history.push(Msg::user("correction"));
    let mut request = history.request_view();
    assert!(apply(&mut request, &[second], true));
    assert_eq!(request.messages().len(), 4);
    assert_eq!(request.id(0), Some(goal));
    assert_eq!(request.id(1).map(MessageId::get), Some(first));
    assert_eq!(request.id(3), Some(correction));
    assert!(pairing::validate(request.messages()).is_ok());
    let mut restored = history.request_view();
    assert!(apply(&mut restored, &[], true));
    assert_eq!(restored.messages().len(), 6);
    assert_eq!(restored.id(3).map(MessageId::get), Some(second));
}

#[test]
fn invalid_selection_cannot_apply_even_a_valid_subset() {
    let mut history = History::new();
    let user = history.push(Msg::user("keep"));
    let key = exchange(&mut history, "old").unwrap_or(u64::MAX);
    assert_ne!(key, u64::MAX);
    for invalid in [key, user.get(), u64::MAX] {
        let mut request = history.request_view();
        assert!(!apply(&mut request, &[key, invalid], true));
        assert_eq!(request.messages(), history.messages());
        assert!(request.unsaved().is_empty());
    }
}

#[derive(Resource, Default)]
struct LastFork(Option<Entity>);

fn fork(app: &mut App, request: ForkAgent) -> Option<Entity> {
    app.world_mut().spawn(request);
    app.update();
    app.world_mut().resource_mut::<LastFork>().0.take()
}

fn checkpoint_scenario() -> Option<(bool, bool, bool)> {
    use rig_ecs::session_log::{SessionLog, SessionStore};
    use rig_memory::MemoryStore;

    let store = MemoryStore::default();
    let mut app = App::new();
    app.add_plugins((AgentPlugin, SessionLogPlugin, FocusPlugin))
        .insert_resource(SessionStore::new(store.clone()))
        .init_resource::<LastFork>()
        .add_observer(|event: On<AgentForked>, mut last: ResMut<LastFork>| {
            last.0 = Some(event.fork);
        });
    app.finish();
    app.update();
    let parent = spawn_root(app.world_mut(), ()).id();
    let id = app.world().get::<AgentId>(parent)?.clone();
    let log = app.world().resource::<SessionLog>().clone();
    let lineage = {
        let mut c = app.world_mut().get_mut::<Conversation>(parent)?;
        c.extend([Msg::user("start"), Msg::assistant("ready")]);
        log.checkpoint(&id, &mut c).ok()?;
        c.lineage()
    };
    let seq = rig_memory::history(&store, &id.0).ok()?.last()?.0.seq;
    let hidden = {
        let mut c = app.world_mut().get_mut::<Conversation>(parent)?;
        c.push(Msg::user("parent"));
        let key = exchange(&mut c, "parent result")?;
        c.push(Msg::assistant("done"));
        key
    };
    app.world_mut()
        .get_mut::<Focus>(parent)?
        .hidden
        .push(hidden);
    app.update();
    let tip = fork(&mut app, ForkAgent::new(parent, None))?;
    let cut = fork(&mut app, ForkAgent::checkpoint(parent, lineage, seq))?;
    let reused = {
        let mut c = app.world_mut().get_mut::<Conversation>(cut)?;
        c.push(Msg::user("child"));
        exchange(&mut c, "unrelated result")?
    };
    let keeps = |agent| {
        app.world()
            .get::<Focus>(agent)
            .is_some_and(|f| f.hidden == [hidden])
    };
    let history = app.world().get::<Conversation>(cut)?;
    let mut request = history.request_view();
    let applied = apply(&mut request, &app.world().get::<Focus>(cut)?.hidden, true);
    Some((
        hidden == reused,
        keeps(parent) && keeps(tip),
        applied && request.messages() == history.messages(),
    ))
}

#[test]
fn a_checkpoint_fork_cannot_hide_new_results_that_reuse_parent_ids() {
    assert_eq!(checkpoint_scenario(), Some((true, true, true)));
}

rig_defaults_test_support::stages_ordered_test!(FocusPlugin);
