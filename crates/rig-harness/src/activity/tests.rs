use rig_core::effect::EffectKind;
use rig_core::message::{ToolCall, ToolFunction, ToolName};
use rig_core::streaming::{Part, PartKind, StreamEvent};

use super::*;

macro_rules! need {
    ($value:expr) => {{
        let value = $value;
        assert!(value.is_some(), "expected `{}`", stringify!($value));
        let Some(value) = value else { return };
        value
    }};
}

fn tool_call(id: &str, name: &str, args: serde_json::Value) -> Option<ToolCall> {
    let function = ToolFunction::new(ToolName::new(name).ok()?, args);
    Some(ToolCall::from_wire(id, function))
}

/// The agent's status after a frame.
fn status(app: &mut App, agent: Entity) -> Option<ActivityStatus> {
    app.update();
    let activity = app.world().get::<Activity>(agent);
    activity.map(|activity| activity.status.clone())
}

fn partial(text: &str) -> Partial {
    Partial {
        text: text.to_owned(),
        ..Partial::default()
    }
}

fn turn_app() -> (App, Entity, Entity) {
    let mut app = App::new();
    app.add_plugins(ActivityPlugin);
    let world = app.world_mut();
    let agent = spawn_root(world, ()).id();
    let turn = world.spawn(TurnOf(agent)).id();
    (app, agent, turn)
}

#[test]
fn a_question_and_a_plugins_work_outside_the_turn_show() {
    let mut app = App::new();
    app.add_plugins((TaskPoolPlugin::default(), AgentPlugin, ActivityPlugin));
    let world = app.world_mut();
    let agent = spawn_root(world, ()).id();
    let review = EffectRequest {
        kind: EffectKind::Custom {
            kind: "review".into(),
            payload: serde_json::Value::Null,
        },
        handler: None,
    };
    let review = world
        .spawn((review, ForAgent(agent), Name::new("reviewing")))
        .id();
    let reviewing = Some(ActivityStatus::Busy("reviewing".to_owned()));
    assert_eq!(status(&mut app, agent), reviewing);

    let ask = Ask::yes_no("Keep the changes?");
    let ask = app.world_mut().spawn((ask, ForAgent(agent))).id();
    let asking = Some(ActivityStatus::Asking("Keep the changes?".to_owned()));
    assert_eq!(status(&mut app, agent), asking);

    let yes = Answer::choice("yes").outcome();
    app.world_mut()
        .entity_mut(ask)
        .insert(Outcome::answered(yes));
    assert_eq!(status(&mut app, agent), reviewing);
    app.world_mut()
        .entity_mut(review)
        .insert(Outcome::answered(Resolution::custom("done")));
    assert_eq!(status(&mut app, agent), Some(ActivityStatus::Idle));
}

#[test]
fn a_tool_calls_activity_names_its_holds_and_its_progress() {
    let (mut app, agent, turn) = turn_app();
    let world = app.world_mut();
    let call = need!(tool_call("c1", "edit", serde_json::json!({})));
    let call = world.spawn((ToolRequest { call }, CallOf(turn))).id();
    world.spawn((Name::new("waiting for lease on src/a.rs"), HoldOf(call)));
    world.spawn(HoldOf(call));
    app.update();
    let activity = app.world().get::<Activity>(agent);
    let held_by = activity
        .and_then(|activity| activity.tools.first())
        .map(|tool| &tool.held_by);
    let names = ["waiting for lease on src/a.rs", UNNAMED_HOLD].map(str::to_owned);
    assert_eq!(held_by, Some(&names.to_vec()));

    let progress = ToolProgress("12 of 40 files".to_owned());
    app.world_mut().entity_mut(call).insert(progress);
    app.update();
    let activity = app.world().get::<Activity>(agent);
    let progress = activity
        .and_then(|activity| activity.tools.first())
        .and_then(|tool| tool.progress.as_deref());
    assert_eq!(progress, Some("12 of 40 files"));
}

#[test]
fn an_inline_question_leaves_a_running_turn_its_status() {
    let mut app = App::new();
    app.add_plugins((TaskPoolPlugin::default(), AgentPlugin, ActivityPlugin));
    let world = app.world_mut();
    let agent = spawn_root(world, ()).id();
    let ask = Ask::yes_no("Try the next step?").inline();
    world.spawn((ask, ForAgent(agent)));
    let asking = Some(ActivityStatus::Asking("Try the next step?".to_owned()));
    assert_eq!(status(&mut app, agent), asking);

    app.world_mut().spawn(TurnOf(agent));
    assert_eq!(status(&mut app, agent), Some(ActivityStatus::Thinking));
}

#[test]
fn a_turn_is_writing_once_its_answer_streams() {
    let (mut app, agent, turn) = turn_app();
    let call = app
        .world_mut()
        .spawn((Partial::default(), CallOf(turn)))
        .id();
    assert_eq!(status(&mut app, agent), Some(ActivityStatus::Thinking));

    let reasoning = Partial {
        text: " \n".to_owned(),
        reasoning: "Weighing it.".to_owned(),
        calls: Vec::new(),
    };
    app.world_mut().entity_mut(call).insert(reasoning);
    assert_eq!(status(&mut app, agent), Some(ActivityStatus::Thinking));
    app.world_mut().entity_mut(call).insert(partial("Hello"));
    assert_eq!(status(&mut app, agent), Some(ActivityStatus::Writing));
    // A tool call streaming its arguments is written too, text or none.
    let write = need!(ToolName::new("write").ok());
    let mut writing = Partial::default();
    writing.follow(&StreamEvent::Start {
        part: Part::new(0),
        kind: PartKind::ToolCall,
        name: Some(write),
    });
    app.world_mut().entity_mut(call).insert(writing);
    assert_eq!(status(&mut app, agent), Some(ActivityStatus::Writing));

    // The next model call has written nothing yet.
    let world = app.world_mut();
    world.entity_mut(call).insert(Settled);
    let next = world.spawn((Partial::default(), CallOf(turn))).id();
    assert_eq!(status(&mut app, agent), Some(ActivityStatus::Thinking));

    // A tool running outranks an answer streaming beside it.
    app.world_mut()
        .entity_mut(next)
        .insert(partial("Reading it."));
    let request = need!(tool_call("c1", "read", serde_json::json!({})));
    app.world_mut()
        .spawn((ToolRequest { call: request }, CallOf(turn)));
    assert_eq!(status(&mut app, agent), Some(ActivityStatus::RunningTools));
}

#[test]
fn an_activity_names_its_tools_and_why_one_does_not_run_yet() {
    let tool = |name: &str, waiting, held_by: &[&str]| ToolActivity {
        name: name.to_owned(),
        waiting,
        held_by: held_by.iter().map(|&hold| hold.to_owned()).collect(),
        progress: None,
    };
    let mut activity = Activity {
        status: ActivityStatus::RunningTools,
        tools: vec![
            tool("read", false, &[]),
            tool("edit", true, &[]),
            tool("shell", false, &["approval"]),
        ],
    };
    assert_eq!(activity.to_string(), "read, queued · edit, held · shell");
    activity.status = ActivityStatus::Asking("Run it?".to_owned());
    assert_eq!(activity.to_string(), "asking: Run it?");
}
