use std::sync::mpsc::Receiver;

use rig_core::ProviderResponseError;
use rig_core::test_utils::{MockCompletionModel, MockError, MockStreamEvent};
use rig_harness_test_support::{
    Collected, Ended, MemoryStore, app_on, calls, collect, log_ended, reply, run_until, say,
    scripted_models,
};
use schemars::JsonSchema;

use super::*;
use crate::subagents::{SpawnSubagent, SubagentsPlugin};

const SETTINGS: &str = r#"
[subagent_fallback]
"claude-code/primary" = ["claude-code/absent", "claude-code/second", "grok-build/third"]
"claude-code/second" = ["claude-code/primary"]
"muse/changed" = ["muse/first", "muse/wrong", "muse/last"]
"#;

fn quota(refused: bool) -> Vec<MockStreamEvent> {
    let reply = ProviderResponseError::new(
        http::StatusCode::TOO_MANY_REQUESTS,
        r#"{"error":{"code":"quota_exceeded"}}"#,
    )
    .with_refusal(refused);
    vec![MockStreamEvent::Error(MockError::ProviderResponse(reply))]
}

#[derive(Resource, Default)]
struct Writes(Vec<String>);

#[derive(Deserialize, JsonSchema)]
struct WriteArgs {
    value: String,
}

fn write(called: On<ToolCalled<WriteArgs>>, mut writes: ResMut<Writes>, mut commands: Commands) {
    writes.0.push(called.args.value.clone());
    commands
        .entity(called.call)
        .insert_if_new(Outcome::from(ToolResult::success(
            format!("recorded {}", called.args.value).into(),
        )));
}

/// Runs the task and the parent's turn that takes its report.
fn task(models: Models) -> (App, Receiver<()>, Entity) {
    task_with(models, |_| {})
}

fn task_with(models: Models, configure: impl FnOnce(&mut App)) -> (App, Receiver<()>, Entity) {
    let (mut app, wakes) = app_on(&MemoryStore::default());
    app.insert_resource(models)
        .insert_resource(Settings::from_toml(SETTINGS))
        .add_plugins((AgentPlugin, SessionLogPlugin))
        .init_resource::<Writes>()
        .add_open_tool("write", "Write.", ToolOptions::default(), write)
        .init_resource::<Ended>()
        .add_observer(log_ended);
    configure(&mut app);
    collect::<Notice>(&mut app);
    rig_harness::load::<SubagentsPlugin>(&mut app, "rig-basics", "path plugins/rig-basics");
    let parent = spawn_root(app.world_mut(), ModelChoice("codex/parent".into())).id();
    app.finish();
    app.update();
    let request = SpawnSubagent {
        model: Some("claude-code/primary".into()),
        ..SpawnSubagent::task("Check", "Write and check.")
    };
    app.world_mut().spawn((request, ForAgent(parent)));
    run_until(&mut app, &wakes, |world| {
        world.resource::<Ended>().0.len() >= 2
    });
    (app, wakes, parent)
}

#[test]
fn quota_switches_only_the_remaining_calls_of_the_task_turn() {
    let lead = MockCompletionModel::from_stream_turns([reply("noted")]);
    let primary = MockCompletionModel::from_stream_turns([
        calls("one", "write", serde_json::json!({"value":"first"})),
        quota(false),
        reply("back"),
    ]);
    let second = MockCompletionModel::from_stream_turns([quota(false)]);
    let third = MockCompletionModel::from_stream_turns([
        calls("two", "write", serde_json::json!({"value":"second"})),
        reply("checked"),
    ]);
    let (mut app, wakes, parent) = task(scripted_models([
        ("codex/parent", &lead),
        ("claude-code/primary", &primary),
        ("claude-code/second", &second),
        ("grok-build/third", &third),
    ]));
    let world = app.world_mut();
    let child = world
        .query_filtered::<Entity, With<Subtask>>()
        .single(world);
    assert!(child.is_ok());
    let Ok(child) = child else { return };
    assert!(
        matches!(world.resource::<Ended>().0.first(), Some(TurnOutcome::Answered(answer)) if answer.final_answer().as_deref() == Some("checked"))
    );
    assert_eq!(world.resource::<Writes>().0, ["first", "second"]);
    for replacement in [&second, &third] {
        assert!(format!("{:?}", replacement.requests().first()).contains("recorded first"));
    }
    assert_eq!(primary.request_count(), 2);
    assert_eq!(second.request_count(), 1);
    assert_eq!(third.request_count(), 2);
    assert_eq!(lead.request_count(), 1);
    for agent in [parent, child] {
        assert!(
            world
                .resource::<Collected<Notice>>()
                .0
                .iter()
                .any(|notice| {
                    notice.agent == Some(agent)
                        && notice.text.contains("claude-code/second")
                        && notice.text.contains("grok-build/third")
                        && (agent != parent || matches!(notice.level, NoticeLevel::Warn))
                })
        );
    }
    say(&mut app, &wakes, child, "Again.");
    assert_eq!(primary.request_count(), 3);
    assert!(
        matches!(app.world().resource::<Ended>().0.last(), Some(TurnOutcome::Answered(answer)) if answer.final_answer().as_deref() == Some("back"))
    );
}

#[test]
fn even_a_quota_code_cannot_override_a_refusal() {
    let lead = MockCompletionModel::from_stream_turns([reply("noted")]);
    let primary = MockCompletionModel::from_stream_turns([quota(true)]);
    let other = MockCompletionModel::from_stream_turns([reply("unexpected")]);
    let (app, _, _) = task(scripted_models([
        ("codex/parent", &lead),
        ("claude-code/primary", &primary),
        ("claude-code/second", &other),
    ]));
    assert_eq!(primary.request_count(), 1);
    assert_eq!(other.request_count(), 0);
    assert!(
        matches!(app.world().resource::<Ended>().0.first(), Some(TurnOutcome::Failed(why)) if why.class() == FailureClass::Refusal)
    );
}

#[test]
fn only_explicit_bridge_routes_and_spent_quota_qualify() {
    for invalid in ["openai/api", "second", "claude-code/primary"] {
        let text = format!("[subagent_fallback]\n\"claude-code/primary\" = [{invalid:?}]");
        assert!(
            Settings::from_toml(&text)
                .get::<Routes>("subagent_fallback")
                .is_err()
        );
    }
    assert!(Routes::default().0.is_empty());
    let unknown = ErrorReport::new(ErrorKind::Provider, "quota exceeded");
    assert!(!exhausted(&unknown));
    let spent = unknown.with_code("quota_exceeded");
    assert!(exhausted(&spent));
    assert!(!exhausted(&spent.clone().with_retryable(true)));
    assert!(!exhausted(&spent.with_http_status(403)));
}

#[test]
fn changing_primary_does_not_splice_two_quota_routes() {
    let lead = MockCompletionModel::from_stream_turns([reply("noted")]);
    let primary = MockCompletionModel::from_stream_turns([quota(false)]);
    let second = MockCompletionModel::from_stream_turns([quota(false)]);
    let changed = MockCompletionModel::from_stream_turns([reply("changed")]);
    let wrong = MockCompletionModel::from_stream_turns([reply("wrong")]);
    let models = scripted_models([
        ("codex/parent", &lead),
        ("claude-code/primary", &primary),
        ("claude-code/second", &second),
        ("muse/changed", &changed),
        ("muse/last", &wrong),
    ]);
    let (app, _, _) = task_with(models, |app| {
        app.add_observer(
            |event: On<Add<SentTo>>, calls: Query<(&SentTo, &ForAgent)>, mut commands: Commands| {
                if let Ok((sent, of)) = calls.get(event.entity)
                    && sent.0.spec.reference() == "claude-code/second"
                {
                    commands
                        .entity(of.0)
                        .insert(ModelChoice("muse/changed".into()));
                }
            },
        );
    });
    assert_eq!(second.request_count(), 1);
    assert_eq!(wrong.request_count(), 0);
    assert!(matches!(
        app.world().resource::<Ended>().0.first(),
        Some(TurnOutcome::Failed(_))
    ));
}
