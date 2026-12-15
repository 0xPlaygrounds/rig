use super::*;
use crate::agent_picker::TeamFact;
use crate::review_desk::ReviewDeskPlugin;
use crate::workflow::{Limits, register_read_only};
use rig_harness_test_support::{ToolOutputs, log_tool_outputs};
use serde_json::Value;

fn review(tool: &str, args: Value, reports: &[&str]) -> (Session, Value) {
    let mut turns = vec![calls("review", tool, args)];
    turns.extend(reports.iter().map(|text| reply(text)));
    turns.push(reply("Integrated."));
    let model = Model::from_stream_turns(turns);
    let mut session = Session::with(&MemoryStore::default(), Some(&model), |app| {
        app.add_open_tool("read", "Read.", read_only(), look)
            .init_resource::<ToolOutputs>()
            .add_observer(log_tool_outputs)
            .add_plugins(ReviewDeskPlugin);
    });
    let parent = session.parent;
    session
        .app
        .world_mut()
        .trigger(Deliver::new(parent, "Check this.", DeliveryMode::Steer));
    run_until(&mut session.app, &session.wakes, |world| {
        world.resource::<ToolOutputs>().0.contains_key("review")
            && world.get::<ActiveTurn>(parent).is_none()
    });
    // The parent opens the action and integrates once. Each worker answers in one turn.
    let requests = model.requests();
    assert_eq!(requests.len(), reports.len() + 2);
    for request in requests.iter().skip(1).take(reports.len()) {
        let offered: Vec<_> = request
            .tools
            .iter()
            .map(|tool| tool.name.as_str())
            .collect();
        assert_eq!(offered, ["read"]);
    }
    let outputs = session.app.world().resource::<ToolOutputs>();
    let output = outputs
        .0
        .get("review")
        .map(String::as_str)
        .unwrap_or_default();
    let result = serde_json::from_str(output);
    assert!(result.is_ok(), "{output}");
    (session, result.unwrap_or_default())
}

const BASE: &str = r#"{"review_desk":"complete","text":"baseline detail"}"#;
const OK: &str = r#"{"review_desk":"complete","text":"checked"}"#;
const BLOCKED: &str = r#"{"review_desk":"blocked","text":"missing source"}"#;

#[test]
fn both_reviewers_get_the_claim_but_only_declared_readers_get_the_evidence() {
    for share in [false, true] {
        let args = json!({"question":"Read file.rs", "claim":"empty input succeeds", "share_baseline":share});
        let (mut session, result) = review("evidence_review", args, &[BASE, OK, OK]);
        assert_eq!(result.get("status"), Some(&json!("complete")));
        let workers = session.children(session.parent);
        assert_eq!(workers.len(), 3);
        let mut readers = HashSet::new();
        let mut source = None;
        for worker in workers {
            let world = session.app.world();
            let access = world.get::<ToolAccess>(worker);
            assert!(access.is_some_and(|a| a.allows("read")
                && !a.allows(MESSAGE)
                && !a.allows(WAIT)
                && !a.allows(TASK)));
            let messages = session.to(worker);
            assert_eq!(messages.len(), 1, "{messages:?}");
            let Some((_, _, brief)) = messages.first() else {
                return;
            };
            let role = world.get::<AgentTitle>(worker).map(|t| t.0.as_str());
            let collector = role == Some("Establish baseline");
            if collector {
                source = Some(worker);
            }
            let shared = !collector && (share || role == Some("Review contract"));
            if shared {
                readers.insert(worker);
            }
            assert_eq!(brief.contains("empty input succeeds"), !collector);
            assert_eq!(brief.contains("baseline detail"), shared);
        }
        let world = session.app.world_mut();
        let actual: HashSet<_> = world
            .query::<&TeamFact>()
            .iter(world)
            .filter(|fact| Some(fact.to) == source)
            .map(|fact| fact.from)
            .collect();
        assert_eq!(readers.len(), if share { 2 } else { 1 });
        assert_eq!(actual, readers);
    }
}

#[test]
fn failed_collectors_preserve_their_sibling_and_skip_both_reviews() {
    let args = json!({"question":"Read a", "comparison":"Read b", "claim":"both accept"});
    let (session, result) = review("evidence_review", args, &[BLOCKED, BASE]);
    assert_eq!(session.children(session.parent).len(), 2);
    assert_eq!(result.get("status"), Some(&json!("failed")));
    assert_eq!(
        result.get("not_started"),
        Some(&json!(["Review contract", "Challenge evidence"]))
    );
    let output = result.to_string();
    assert!(output.contains("baseline detail") && output.contains("missing source"));
}

#[test]
fn a_workflow_timeout_stops_its_dispatched_worker_without_stopping_the_parent() {
    #[derive(Clone, Deserialize, JsonSchema)]
    struct Args {}

    let model = Model::from_stream_turns([
        calls("review", "inspect", json!({})),
        reply("The review timed out."),
    ]);
    // Fire the deadline only once the worker is in a turn, with its model held.
    let (expire, deadline) = async_channel::bounded(1);
    let mut session = Session::with(&MemoryStore::default(), Some(&model), |app| {
        app.add_open_tool("read", "Read.", read_only(), look)
            .init_resource::<ToolOutputs>()
            .add_observer(log_tool_outputs)
            .init_resource::<Released>()
            .add_systems(AgentPass, hold_unreleased.in_set(Stage::Gate));
        register_read_only(
            app,
            "inspect",
            "Inspect.",
            Limits::new(1, 1),
            move |run, _: Args| {
                let deadline = deadline.clone();
                async move {
                    let record = run.record();
                    let result = bevy_tasks::futures_lite::future::or(
                        async {
                            let report = run.join("Inspect", "Read a.", (), &[]).await;
                            Ok(json!(report.is_ok()))
                        },
                        async {
                            let _ = deadline.recv().await;
                            Err(ToolExecutionError::timeout("Review timed out"))
                        },
                    )
                    .await;
                    record.finish(Some("inspect"), result)
                }
            },
        );
    });
    let parent = session.parent;
    let world = session.app.world_mut();
    world.resource_mut::<Released>().0 = Some(parent);
    world.trigger(Deliver::new(parent, "Check this.", DeliveryMode::Steer));
    run_until(&mut session.app, &session.wakes, |world| {
        world.get::<Spawned>(parent).is_some_and(|children| {
            children
                .iter()
                .any(|child| world.get::<ActiveTurn>(child).is_some())
        })
    });
    let worker = session.last_child(parent);
    assert!(expire.try_send(()).is_ok());
    run_until(&mut session.app, &session.wakes, |world| {
        world.resource::<ToolOutputs>().0.contains_key("review")
            && world.get::<ActiveTurn>(parent).is_none()
    });
    let world = session.app.world();
    let output = world.resource::<ToolOutputs>().0.get("review");
    let result = output.and_then(|text| serde_json::from_str::<Value>(text).ok());
    assert_eq!(
        result.as_ref().and_then(|v| v.get("error")),
        Some(&json!("Review timed out"))
    );
    assert_eq!(
        result.as_ref().and_then(|v| v.pointer("/blockers/0/kind")),
        Some(&json!("abandoned"))
    );
    assert!(world.get::<ActiveTurn>(worker).is_none());
    assert!(world.get::<lifecycle::StoppedEarly>(worker).is_some());
    assert!(matches!(
        world.get::<Lifecycle>(worker),
        Some(Lifecycle::Finished(_))
    ));
    assert_eq!(model.request_count(), 2);
}

#[test]
fn a_malformed_witness_never_starts_a_check() {
    let (session, result) = review(
        "trace_claim",
        json!({"question":"Find a trace"}),
        &["not a report"],
    );
    assert_eq!(session.children(session.parent).len(), 1);
    assert_eq!(result.get("not_started"), Some(&json!(["Check witness"])));
    assert!(result.to_string().contains("invalid_report"));
}

#[test]
fn a_blocked_check_retains_the_witness_it_received() {
    let (session, result) = review(
        "trace_claim",
        json!({"question":"Find a trace"}),
        &[BASE, BLOCKED],
    );
    assert_eq!(result.get("status"), Some(&json!("failed")));
    assert_eq!(session.children(session.parent).len(), 2);
    let check = session.last_child(session.parent);
    assert!(
        session
            .to(check)
            .iter()
            .any(|(_, _, brief)| brief.contains("baseline detail"))
    );
    assert_eq!(
        result.pointer("/reports/0/text"),
        Some(&json!("baseline detail"))
    );
    assert_eq!(
        result.pointer("/reports/1/missing/kind"),
        Some(&json!("blocked"))
    );
}

#[cfg(feature = "tui")]
#[test]
fn compact_only_matching_receipts_from_successful_actions() {
    use crate::workflow::presentation::accepted;

    for (reply, complete) in [(OK, true), (BLOCKED, false)] {
        let (session, result) = review(
            "trace_claim",
            json!({"question":"Find a trace"}),
            &[BASE, reply],
        );
        let request = result.pointer("/reports/0/request").and_then(Value::as_str);
        let chat = session.app.world().get::<Conversation>(session.parent);
        assert!(request.is_some() && chat.is_some(), "{result}");
        let Some((request, chat)) = request.zip(chat) else {
            return;
        };
        let names = &["trace_claim"];
        assert_eq!(accepted(names, chat, request, "baseline detail"), complete);
        assert!(!accepted(
            &["run_workflow"],
            chat,
            request,
            "baseline detail"
        ));
        assert!(!accepted(names, chat, request, "another report"));
        assert!(!accepted(names, chat, "unrelated", "baseline detail"));
    }
}
