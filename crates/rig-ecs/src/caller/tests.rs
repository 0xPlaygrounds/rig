use std::pin::pin;

use bevy_app::TaskPoolPlugin;
use futures::FutureExt;
use serde_json::{Value, json};

use super::*;
use crate::AgentPlugin;
use crate::spawn::{spawn, spawn_root};
use crate::test_support::{find_agent as find, need, need_ok};
use crate::tools::{AppToolsExt, NoProgramTools, ToolCalled, ToolOptions};

/// Answers an `echo` call at once with its arguments.
fn echo(called: On<ToolCalled<Value>>, mut commands: Commands) {
    let echoed = Outcome::from(ToolResult::success(called.args.to_string().into()));
    commands.entity(called.call).insert_if_new(echoed);
}

/// A kernel app with the tool `echo`, started, its caller and an agent;
/// `None` when the kernel inserted no caller.
fn app() -> Option<(App, AgentCaller, AgentId)> {
    let mut app = App::new();
    app.add_plugins((TaskPoolPlugin::default(), AgentPlugin))
        .add_open_tool("echo", "Echoes.", ToolOptions::default(), echo)
        .add_program_tool("program", "Hosts a program.", ToolOptions::default(), echo);
    app.finish();
    let agent = spawn_root(app.world_mut(), ()).id();
    app.update();
    let caller = app.world().get_resource::<AgentCaller>().cloned()?;
    let id = app.world().get::<AgentId>(agent).cloned()?;
    Some((app, caller, id))
}

/// Runs frames until `work` answers, or gives up.
fn answered<T>(app: &mut App, work: impl Future<Output = T>) -> Option<T> {
    let mut work = pin!(work);
    for _ in 0..50 {
        if let Some(value) = work.as_mut().now_or_never() {
            return Some(value);
        }
        app.update();
    }
    None
}

#[test]
fn a_tool_call_runs_on_the_dispatch_path_and_answers_its_result() {
    let (mut app, caller, agent) = need!(app(), "the kernel inserts the caller");
    let result = answered(&mut app, caller.call_tool(agent, "echo", json!({ "a": 1 })));
    let text = match result {
        Some(Ok(result)) if result.is_success() => result.output().render(),
        other => format!("{other:?}"),
    };
    assert_eq!(text, r#"{"a":1}"#);
}

#[test]
fn each_refusal_is_its_own_typed_error() {
    let (mut app, caller, agent) = need!(app(), "the kernel inserts the caller");
    let stranger = AgentId("stranger".to_owned());
    let author = Author::agent(agent.0.clone(), None);
    let missing = answered(
        &mut app,
        caller.send(stranger.clone(), "Hi.".to_owned(), author.clone()),
    );
    assert_eq!(missing, Some(Err(CallerError::AgentNotFound(stranger))));
    let empty = answered(&mut app, caller.send(agent.clone(), " ".to_owned(), author));
    assert_eq!(empty, Some(Err(CallerError::EmptyMessage)));
    let request = RequestId("never".to_owned());
    let unsent = answered(&mut app, caller.reply(request.clone()));
    assert!(
        matches!(&unsent, Some(Err(CallerError::RequestNotFound(sent))) if *sent == request),
        "{unsent:?}"
    );
    let unnamed = answered(&mut app, caller.call_tool(agent, "", Value::Null));
    assert!(
        matches!(unnamed, Some(Err(CallerError::InvalidToolName(_)))),
        "{unnamed:?}"
    );
}

#[test]
fn a_child_error_is_a_result_but_parent_cancellation_closes_the_held_call() {
    use crate::stage::{AgentPass, HoldOf, ReadyToStart, Stage};

    let (mut app, caller, agent) = need!(app(), "the kernel inserts the caller");
    let hold = |calls: Query<Entity, (ReadyToStart, With<CallerCall>)>, mut commands: Commands| {
        for call in &calls {
            commands.spawn(HoldOf(call));
        }
    };
    app.add_systems(AgentPass, hold.in_set(Stage::Gate));
    let owner = app.world_mut().spawn_empty().id();
    let caller = caller.within(owner);
    let mut held = pin!(caller.call_tool(agent.clone(), "echo", json!({})));
    assert!(held.as_mut().now_or_never().is_none());
    let failed = answered(&mut app, caller.call_tool(agent, "missing", json!({})));
    assert!(matches!(failed, Some(Ok(result)) if !result.is_success()));
    let mut holds = app.world_mut().query::<&HoldOf>();
    assert_eq!(holds.iter(app.world()).count(), 1);
    assert!(held.as_mut().now_or_never().is_none());
    app.world_mut().entity_mut(owner).insert(Settled);
    app.world_mut().flush();
    assert!(matches!(
        held.now_or_never(),
        Some(Err(CallerError::Closed))
    ));
    assert_eq!(holds.iter(app.world()).count(), 0);
}

#[test]
fn a_handle_within_an_ended_call_does_nothing_and_one_of_a_gone_app_is_closed() {
    let (mut app, caller, agent) = need!(app(), "the kernel inserts the caller");
    let ended = app.world_mut().spawn_empty().id();
    app.world_mut().despawn(ended);
    let within = caller.within(ended);
    let refused = answered(
        &mut app,
        within.call_tool(agent.clone(), "echo", Value::Null),
    );
    assert!(
        matches!(refused, Some(Err(CallerError::CallEnded))),
        "{refused:?}"
    );
    let mut calls = app.world_mut().query::<&CallerCall>();
    assert_eq!(calls.iter(app.world()).count(), 0);
    drop(app);
    let closed = caller.call_tool(agent, "echo", Value::Null).now_or_never();
    assert!(
        matches!(closed, Some(Err(CallerError::Closed))),
        "{closed:?}"
    );
}

#[test]
fn a_call_still_queued_when_the_app_goes_is_closed() {
    let (app, caller, agent) = need!(app(), "the kernel inserts the caller");
    let mut queued = pin!(caller.call_tool(agent, "echo", Value::Null));
    assert!(
        queued.as_mut().now_or_never().is_none(),
        "the job is queued"
    );
    drop(app);
    let closed = queued.as_mut().now_or_never();
    assert!(
        matches!(closed, Some(Err(CallerError::Closed))),
        "{closed:?}"
    );
}

#[derive(Resource, Default)]
struct Deliveries(Vec<String>);

fn record_deliveries(app: &mut App) {
    app.init_resource::<Deliveries>().add_observer(
        |delivery: On<Deliver>, mut seen: ResMut<Deliveries>| {
            seen.0.push(delivery.message.text().to_owned());
        },
    );
}

#[test]
fn jobs_in_one_frame_see_earlier_spawns_and_receipts() {
    let (mut app, caller, parent) = need!(app(), "the kernel inserts the caller");
    record_deliveries(&mut app);
    let id = AgentId("queued-worker".into());
    let spec = AgentSpec {
        id: Some(id.clone()),
        ..AgentSpec::default()
    };
    let request = RequestId("same".into());
    let author = Author::agent(parent.clone(), Some(request.clone()));
    let mut spawn = pin!(caller.spawn_agent(spec, Some(parent)));
    let mut first = pin!(caller.send(id.clone(), "First".into(), author.clone()));
    let mut duplicate = pin!(caller.send(id.clone(), "Duplicate".into(), author));
    assert!(spawn.as_mut().now_or_never().is_none());
    assert!(first.as_mut().now_or_never().is_none());
    assert!(duplicate.as_mut().now_or_never().is_none());
    app.update();
    assert_eq!(spawn.now_or_never(), Some(Ok(id)));
    assert_eq!(first.now_or_never(), Some(Ok(request.clone())));
    assert_eq!(duplicate.now_or_never(), Some(Ok(request)));
    let mut receipts = app.world_mut().query::<&Receipt>();
    assert_eq!(receipts.iter(app.world()).count(), 1);
    assert_eq!(app.world().resource::<Deliveries>().0, ["First"]);
}

/// Let the test settle the turn after the caller's jobs have run.
fn pending_request(app: &mut App, caller: &AgentCaller, agent: &AgentId) -> (Entity, RequestId) {
    app.configure_sets(Update, AgentLoop.run_if(|| false));
    let entity = find(app.world_mut(), agent).unwrap_or(Entity::PLACEHOLDER);
    let request = RequestId("pending".into());
    let author = Author::agent(agent.clone(), Some(request.clone()));
    let sent = answered(app, caller.send(agent.clone(), "First".into(), author));
    assert_eq!(sent, Some(Ok(request.clone())));
    (entity, request)
}

fn settle(app: &mut App, agent: Entity) {
    let stopped = TurnOutcome::Stopped(crate::agent::Stop {
        cause: crate::prelude::StopCause::User,
        alone: false,
    });
    app.world_mut().spawn((ForAgent(agent), stopped, Settled));
    app.world_mut().flush();
}

#[test]
fn a_pending_reply_consumes_the_receipt() {
    let (mut app, caller, agent) = need!(app());
    let (entity, request) = pending_request(&mut app, &caller, &agent);
    let mut pending = pin!(caller.reply(request.clone()));
    assert!(pending.as_mut().now_or_never().is_none());
    app.update();
    settle(&mut app, entity);
    assert!(matches!(
        pending.now_or_never(),
        Some(Ok(TurnOutcome::Stopped(_)))
    ));
    let again = answered(&mut app, caller.reply(request.clone()));
    assert!(
        matches!(&again, Some(Err(CallerError::RequestNotFound(id))) if *id == request),
        "{again:?}"
    );
}

#[test]
fn the_first_live_waiter_gets_the_reply_and_releases_the_request_id() {
    let (mut app, caller, agent) = need!(app());
    record_deliveries(&mut app);
    let (entity, request) = pending_request(&mut app, &caller, &agent);
    let resend = |text: &str| {
        let author = Author::agent(agent.clone(), Some(request.clone()));
        caller.send(agent.clone(), text.to_owned(), author)
    };
    assert!(caller.reply(request.clone()).now_or_never().is_none());
    let mut first = pin!(caller.reply(request.clone()));
    let mut second = pin!(caller.reply(request.clone()));
    assert!(first.as_mut().now_or_never().is_none());
    assert!(second.as_mut().now_or_never().is_none());
    assert_eq!(
        answered(&mut app, resend("Duplicate")),
        Some(Ok(request.clone()))
    );
    settle(&mut app, entity);
    assert!(matches!(
        first.now_or_never(),
        Some(Ok(TurnOutcome::Stopped(_)))
    ));
    assert!(
        matches!(second.now_or_never(), Some(Err(CallerError::RequestNotFound(id))) if id == request)
    );
    assert_eq!(
        answered(&mut app, resend("Next")),
        Some(Ok(request.clone()))
    );
    assert_eq!(app.world().resource::<Deliveries>().0, ["First", "Next"]);
}

#[test]
fn dropping_a_pending_read_leaves_the_outcome_for_one_late_read() {
    let (mut app, caller, agent) = need!(app());
    let (entity, request) = pending_request(&mut app, &caller, &agent);
    {
        let mut dropped = pin!(caller.reply(request.clone()));
        assert!(dropped.as_mut().now_or_never().is_none());
        app.update();
    }
    settle(&mut app, entity);
    assert!(matches!(
        answered(&mut app, caller.reply(request.clone())),
        Some(Ok(TurnOutcome::Stopped(_)))
    ));
    assert!(
        matches!(answered(&mut app, caller.reply(request.clone())), Some(Err(CallerError::RequestNotFound(id))) if id == request)
    );
}

#[test]
fn a_dropped_late_read_still_consumes_the_stored_outcome_at_dispatch() {
    let (mut app, caller, agent) = need!(app());
    let (entity, request) = pending_request(&mut app, &caller, &agent);
    settle(&mut app, entity);
    assert!(caller.reply(request.clone()).now_or_never().is_none());
    assert!(
        matches!(answered(&mut app, caller.reply(request.clone())), Some(Err(CallerError::RequestNotFound(id))) if id == request)
    );
}

#[test]
fn ending_the_owner_closes_the_waiter_and_removes_the_receipt() {
    let (mut app, caller, agent) = need!(app());
    let owner = app.world_mut().spawn_empty().id();
    let (_, request) = pending_request(&mut app, &caller.within(owner), &agent);
    let mut pending = pin!(caller.reply(request.clone()));
    assert!(pending.as_mut().now_or_never().is_none());
    app.update();
    app.world_mut().entity_mut(owner).insert(Settled);
    app.world_mut().flush();
    assert!(matches!(
        pending.now_or_never(),
        Some(Err(CallerError::Closed))
    ));
    assert!(
        matches!(answered(&mut app, caller.reply(request.clone())), Some(Err(CallerError::RequestNotFound(id))) if id == request)
    );
}

#[test]
fn hosts_program_tools_cannot_be_called_directly_or_inherited_by_subagents() {
    let (mut app, caller, agent) = need!(app(), "the kernel inserts the caller");
    // Restrict the parent's current run to `echo` while keeping `ToolAccess::all()`
    // so we verify a scoped spawn does not turn a run-only filter into a saved loss.
    let parent_entity = need!(find(app.world_mut(), &agent), "parent agent exists");
    app.insert_resource(crate::agent::RunTools::new(["echo", "program"]));
    app.update();

    // Direct call to a HostsProgram tool is refused centrally by the kernel.
    let direct = answered(
        &mut app,
        caller.call_tool(agent.clone(), "program", Value::Null),
    );
    assert!(
        matches!(&direct, Some(Ok(result)) if !result.is_success() && result.output().render().contains("recursive code-mode")),
        "{direct:?}"
    );

    // A subagent spawned within an open program call gets `NoProgramTools`,
    // preserves `ToolAccess::keeps` across temporary `RunTools`, still receives
    // ordinary tools registered later, and is refused late-registered `HostsProgram`
    // tools even on ordinary (non-caller) model tool calls.
    app.add_observer(
        |added: On<Add<Agent>>, access: Query<Has<NoProgramTools>>| {
            assert_eq!(access.get(added.entity).ok(), Some(true), "scope at spawn");
        },
    );
    let open_call = app.world_mut().spawn_empty().id();
    let within = caller.within(open_call);
    let child_id = need_ok!(
        need!(answered(
            &mut app,
            within.spawn_agent(AgentSpec::default(), Some(agent.clone())),
        )),
        "spawn_agent succeeded"
    );
    let child_entity = need!(find(app.world_mut(), &child_id), "child exists");
    assert!(app.world().get::<NoProgramTools>(child_entity).is_some());
    let access = app.world().get::<crate::agent::ToolAccess>(child_entity);
    assert!(
        access.is_some_and(|access| access.keeps("late_tool")),
        "run-only filter must not narrow saved ToolAccess::keeps"
    );

    // Register both an ordinary tool and a program tool AFTER the child spawned.
    app.add_open_tool(
        "late_tool",
        "Late ordinary tool.",
        crate::tools::ToolOptions::default(),
        |called: On<crate::tools::ToolCalled<Value>>, mut commands: Commands| {
            commands
                .entity(called.call)
                .insert(Outcome::from(ToolResult::success("late ok".into())));
        },
    )
    .add_program_tool(
        "late_program",
        "Late program tool.",
        crate::tools::ToolOptions::default(),
        |called: On<crate::tools::ToolCalled<Value>>, mut commands: Commands| {
            commands
                .entity(called.call)
                .insert(Outcome::from(ToolResult::success("must not run".into())));
        },
    );
    // Remove RunTools restriction to verify saved access still allows `late_tool`.
    app.world_mut().remove_resource::<crate::agent::RunTools>();
    app.update();

    // Ordinary (non-caller) tool start on the child allows `late_tool` and refuses `late_program`.
    let make_call = |world: &mut World, name: &str| {
        let Ok(tool_name) = ToolName::new(name) else {
            return None;
        };
        let call = ToolCall::from_wire("c1", ToolFunction::new(tool_name, Value::Null));
        Some(
            world
                .spawn((
                    ToolRequest { call },
                    Effect::default(),
                    ForAgent(child_entity),
                ))
                .id(),
        )
    };
    let ok_call = make_call(app.world_mut(), "late_tool");
    let blocked_call = make_call(app.world_mut(), "late_program");
    app.update();
    assert!(
        ok_call.is_some_and(|e| app
            .world()
            .get::<Outcome>(e)
            .is_some_and(|o| o.tool_result().is_success())),
        "late ordinary tool should run for NoProgramTools child"
    );
    assert!(
        blocked_call.is_some_and(|e| app.world().get::<Outcome>(e).is_some_and(|o| !o
            .tool_result()
            .is_success()
            && o.tool_result()
                .output()
                .render()
                .contains("recursive code-mode"))),
        "late HostsProgram tool must be refused for NoProgramTools child"
    );

    // An agent spawned indirectly under a CallerCall effect tree (such as `task`
    // spawning `SpawnSubagent` with `ChildOf(called.call)`) also inherits
    // `NoProgramTools`, as does its grandchild.
    let caller_entity = app
        .world_mut()
        .spawn((Effect::default(), CallerCall(None)))
        .id();
    let task_entity = app
        .world_mut()
        .spawn((Effect::default(), ChildOf(caller_entity)))
        .id();
    let task_effect_id = app.world().get::<Effect>(task_entity).map(Effect::id);
    assert!(task_effect_id.is_some());
    let via_task = need_ok!(spawn(
        app.world_mut(),
        Origin::ChildOf(parent_entity),
        AgentSpec {
            under: task_effect_id,
            ..AgentSpec::default()
        },
    ));
    assert!(
        app.world().get::<NoProgramTools>(via_task).is_some(),
        "subagent spawned under CallerCall effect chain must get NoProgramTools"
    );
    let grandchild = need_ok!(spawn(
        app.world_mut(),
        Origin::ChildOf(via_task),
        AgentSpec::default(),
    ));
    assert!(
        app.world().get::<NoProgramTools>(grandchild).is_some(),
        "grandchild of NoProgramTools agent must inherit NoProgramTools"
    );
}

#[test]
fn a_spawn_deep_under_a_program_call_still_gets_no_program_tools() {
    let (mut app, _caller, agent) = need!(app(), "the kernel inserts the caller");
    let parent = need!(find(app.world_mut(), &agent), "parent agent exists");
    // A program call with a nested effect tree far deeper than any fixed
    // walk budget: the restriction depends on reaching the root, not on depth.
    let mut deepest = app
        .world_mut()
        .spawn((Effect::default(), CallerCall(None)))
        .id();
    for _ in 0..100 {
        deepest = app
            .world_mut()
            .spawn((Effect::default(), ChildOf(deepest)))
            .id();
    }
    let under = app.world().get::<Effect>(deepest).map(Effect::id);
    assert!(under.is_some());
    let spawned = need_ok!(spawn(
        app.world_mut(),
        Origin::ChildOf(parent),
        AgentSpec {
            under,
            ..AgentSpec::default()
        },
    ));
    assert!(
        app.world().get::<NoProgramTools>(spawned).is_some(),
        "an agent spawned 100 effects below a program call must not get program tools"
    );
}
