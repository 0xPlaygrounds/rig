//! A run ending the effect corpus's endings matrix found unsettled.

use std::sync::{Arc, Mutex};

use rig_core::Model;

use crate::agent::{AgentBuilder, HookAction, SettledOutcome};
use crate::completion::PromptError;
use crate::test_utils::harness::{FnHook, drive_surface};

/// A blocking run a hook stops settles: the fold drains the engine after
/// the error it yields, so `on_run_settled` sees the error.
#[tokio::test]
async fn a_blocking_run_a_hook_stops_settles_with_the_error() {
    let seen = Arc::new(Mutex::new(None));
    let seen_hook = seen.clone();
    let agent = AgentBuilder::new(Model::text("never asked"))
        .add_hook(FnHook::on_run_start(|_, _| {
            HookAction::stop("stopped at start")
        }))
        .add_hook(FnHook::on_run_settled(move |_, event| {
            let s = match event.outcome {
                SettledOutcome::Response(r) => format!("response:{}", r.output()),
                SettledOutcome::Error(reason) => format!("error:{reason}"),
            };
            *seen_hook.lock().expect("settled") = Some(s);
        }))
        .build();
    let error = agent.prompt("go").await.expect_err("stopped");
    assert!(
        matches!(error, PromptError::Cancelled { ref reason, .. } if reason == "stopped at start")
    );
    let seen = seen.lock().expect("settled").clone();
    assert!(
        seen.as_deref()
            .is_some_and(|s| s.starts_with("error:") && s.ends_with("stopped at start")),
        "{seen:?}"
    );
}

mod slow_stream {}

/// The hook must expose actual committed state on both error surfaces.
#[tokio::test]
async fn capped_reasoning_settlement_exposes_only_the_committed_prompt() {
    use rig_core::completion::{FinishReason, Usage};
    use rig_core::message::{AssistantContent, Message, Reasoning};
    use rig_core::operation::Finish;
    use rig_core::test_utils::{MockStreamEvent, MockTurn, mock_final};

    for streamed in [false, true] {
        let model = if streamed {
            Model::from_stream_turns([[
                MockStreamEvent::reasoning("unfinished reasoning"),
                MockStreamEvent::FinalResponse(Finish {
                    reason: Some(FinishReason::Length),
                    ..mock_final(Usage::default())
                }),
            ]])
        } else {
            Model::from_turns([MockTurn::from_content(AssistantContent::Reasoning(
                Reasoning::new("unfinished reasoning"),
            ))
            .with_finish_reason(FinishReason::Length)])
        };
        let captured: Arc<Mutex<Option<Vec<Message>>>> = Arc::new(Mutex::new(None));
        let captured_hook = captured.clone();
        let agent = AgentBuilder::new(model)
            .add_hook(FnHook::on_run_settled(move |_, event| {
                let SettledOutcome::Error(error) = event.outcome else {
                    panic!("the reasoning-only capped turn fails");
                };
                assert!(error.contains(&FinishReason::Length.no_answer_message()));
                let prev = captured_hook.lock().expect("history").replace(
                    event
                        .messages
                        .expect("the run was constructed")
                        .iter()
                        .map(|m| Message::clone(m))
                        .collect(),
                );
                assert!(prev.is_none(), "exactly one settlement");
            }))
            .build();
        drive_surface(streamed, agent.prompt("solve this"))
            .await
            .expect_err("capped reasoning has no answer");
        assert_eq!(
            captured.lock().expect("history").as_deref(),
            Some([Message::user("solve this")].as_slice())
        );
    }
}
