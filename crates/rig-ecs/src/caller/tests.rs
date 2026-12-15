use std::pin::pin;

use bevy_app::TaskPoolPlugin;
use futures::FutureExt;
use serde_json::{Value, json};

use super::*;
use crate::AgentPlugin;
use crate::spawn::spawn_root;
use crate::tools::{AppToolsExt, ToolCalled, ToolOptions};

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
    let started = app();
    assert!(started.is_some(), "the kernel inserts the caller");
    let Some((mut app, caller, agent)) = started else {
        return;
    };
    let result = answered(&mut app, caller.call_tool(agent, "echo", json!({ "a": 1 })));
    let text = match result {
        Some(Ok(result)) if result.is_success() => result.output().render(),
        other => format!("{other:?}"),
    };
    assert_eq!(text, r#"{"a":1}"#);
}

#[test]
fn each_refusal_is_its_own_typed_error() {
    let started = app();
    assert!(started.is_some(), "the kernel inserts the caller");
    let Some((mut app, caller, agent)) = started else {
        return;
    };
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
fn a_handle_within_an_ended_call_does_nothing_and_one_of_a_gone_app_is_closed() {
    let started = app();
    assert!(started.is_some(), "the kernel inserts the caller");
    let Some((mut app, caller, agent)) = started else {
        return;
    };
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
    let started = app();
    assert!(started.is_some(), "the kernel inserts the caller");
    let Some((app, caller, agent)) = started else {
        return;
    };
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

#[test]
fn hosts_program_tools_cannot_be_called_directly_or_inherited_by_subagents() {
    let started = app();
    assert!(started.is_some(), "the kernel inserts the caller");
    let Some((mut app, caller, agent)) = started else {
        return;
    };
    // Restrict the parent's current run to `echo` while keeping `ToolAccess::all()`
    // so we verify a scoped spawn does not turn a run-only filter into a saved loss.
    let parent_entity = find(app.world_mut(), &agent).ok();
    assert!(parent_entity.is_some(), "parent agent exists");
    let Some(parent_entity) = parent_entity else {
        return;
    };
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
    let child_id = answered(
        &mut app,
        within.spawn_agent(AgentSpec::default(), Some(agent.clone())),
    );
    assert!(matches!(child_id, Some(Ok(_))), "{child_id:?}");
    let Some(Ok(child_id)) = child_id else {
        return;
    };
    let child_entity = find(app.world_mut(), &child_id).ok();
    assert!(child_entity.is_some(), "child exists");
    let Some(child_entity) = child_entity else {
        return;
    };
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
        let entity = world
            .spawn((
                ToolRequest { call },
                Effect::default(),
                ForAgent(child_entity),
            ))
            .id();
        Some(entity)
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
    let via_task = spawn(
        app.world_mut(),
        Origin::ChildOf(parent_entity),
        AgentSpec {
            under: task_effect_id,
            ..AgentSpec::default()
        },
    );
    assert!(via_task.is_ok(), "{via_task:?}");
    let Ok(via_task) = via_task else { return };
    assert!(
        app.world().get::<NoProgramTools>(via_task).is_some(),
        "subagent spawned under CallerCall effect chain must get NoProgramTools"
    );
    let grandchild = spawn(
        app.world_mut(),
        Origin::ChildOf(via_task),
        AgentSpec::default(),
    );
    assert!(grandchild.is_ok(), "{grandchild:?}");
    let Ok(grandchild) = grandchild else { return };
    assert!(
        app.world().get::<NoProgramTools>(grandchild).is_some(),
        "grandchild of NoProgramTools agent must inherit NoProgramTools"
    );
}

#[test]
fn a_spawn_deep_under_a_program_call_still_gets_no_program_tools() {
    let started = app();
    assert!(started.is_some(), "the kernel inserts the caller");
    let Some((mut app, _caller, agent)) = started else {
        return;
    };
    let parent = find(app.world_mut(), &agent).ok();
    assert!(parent.is_some(), "parent agent exists");
    let Some(parent) = parent else { return };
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
    let spawned = spawn(
        app.world_mut(),
        Origin::ChildOf(parent),
        AgentSpec {
            under,
            ..AgentSpec::default()
        },
    );
    assert!(spawned.is_ok(), "{spawned:?}");
    let Ok(spawned) = spawned else { return };
    assert!(
        app.world().get::<NoProgramTools>(spawned).is_some(),
        "an agent spawned 100 effects below a program call must not get program tools"
    );
}
