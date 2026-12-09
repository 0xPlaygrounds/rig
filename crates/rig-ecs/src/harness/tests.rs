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

/// A kernel app with the tool `echo`, started, its harness and an agent;
/// `None` when the kernel inserted no harness.
fn app() -> Option<(App, Harness, AgentId)> {
    let mut app = App::new();
    app.add_plugins((TaskPoolPlugin::default(), AgentPlugin))
        .add_open_tool("echo", "Echoes.", ToolOptions::default(), echo);
    app.finish();
    let agent = spawn_root(app.world_mut(), ()).id();
    app.update();
    let harness = app.world().get_resource::<Harness>().cloned()?;
    let id = app.world().get::<AgentId>(agent).cloned()?;
    Some((app, harness, id))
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
    assert!(started.is_some(), "the kernel inserts the harness");
    let Some((mut app, harness, agent)) = started else {
        return;
    };
    let result = answered(
        &mut app,
        harness.call_tool(agent, "echo", json!({ "a": 1 })),
    );
    let text = match result {
        Some(Ok(result)) if result.is_success() => result.output().render(),
        other => format!("{other:?}"),
    };
    assert_eq!(text, r#"{"a":1}"#);
}

#[test]
fn each_refusal_is_its_own_typed_error() {
    let started = app();
    assert!(started.is_some(), "the kernel inserts the harness");
    let Some((mut app, harness, agent)) = started else {
        return;
    };
    let stranger = AgentId("stranger".to_owned());
    let author = Author::agent(agent.0.clone(), None);
    let missing = answered(
        &mut app,
        harness.send(stranger.clone(), "Hi.".to_owned(), author.clone()),
    );
    assert_eq!(missing, Some(Err(HarnessError::AgentNotFound(stranger))));
    let empty = answered(
        &mut app,
        harness.send(agent.clone(), " ".to_owned(), author),
    );
    assert_eq!(empty, Some(Err(HarnessError::EmptyMessage)));
    let request = RequestId("never".to_owned());
    let unsent = answered(&mut app, harness.reply(request.clone()));
    assert!(
        matches!(&unsent, Some(Err(HarnessError::RequestNotFound(sent))) if *sent == request),
        "{unsent:?}"
    );
    let unnamed = answered(&mut app, harness.call_tool(agent, "", Value::Null));
    assert!(
        matches!(unnamed, Some(Err(HarnessError::InvalidToolName(_)))),
        "{unnamed:?}"
    );
}

#[test]
fn a_handle_within_an_ended_call_does_nothing_and_one_of_a_gone_app_is_closed() {
    let started = app();
    assert!(started.is_some(), "the kernel inserts the harness");
    let Some((mut app, harness, agent)) = started else {
        return;
    };
    let ended = app.world_mut().spawn_empty().id();
    app.world_mut().despawn(ended);
    let within = harness.within(ended);
    let refused = answered(
        &mut app,
        within.call_tool(agent.clone(), "echo", Value::Null),
    );
    assert!(
        matches!(refused, Some(Err(HarnessError::CallEnded))),
        "{refused:?}"
    );
    let mut calls = app.world_mut().query::<&HarnessCall>();
    assert_eq!(calls.iter(app.world()).count(), 0);
    drop(app);
    let closed = harness.call_tool(agent, "echo", Value::Null).now_or_never();
    assert!(
        matches!(closed, Some(Err(HarnessError::Closed))),
        "{closed:?}"
    );
}

#[test]
fn a_call_still_queued_when_the_app_goes_is_closed() {
    let started = app();
    assert!(started.is_some(), "the kernel inserts the harness");
    let Some((app, harness, agent)) = started else {
        return;
    };
    let mut queued = pin!(harness.call_tool(agent, "echo", Value::Null));
    assert!(
        queued.as_mut().now_or_never().is_none(),
        "the job is queued"
    );
    drop(app);
    let closed = queued.as_mut().now_or_never();
    assert!(
        matches!(closed, Some(Err(HarnessError::Closed))),
        "{closed:?}"
    );
}
