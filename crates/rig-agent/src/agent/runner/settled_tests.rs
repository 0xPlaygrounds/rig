//! A run ending the effect corpus's endings matrix found unsettled.

use std::sync::{Arc, Mutex};

use rig_core::Model;

use crate::agent::{
    AgentBuilder, AgentHook, HookAction, HookContext, RunSettled, RunStart, SettledOutcome,
};
use crate::completion::{Message, PromptError};

struct StopAtStart;
impl AgentHook for StopAtStart {
    async fn on_run_start(&self, _ctx: &HookContext, _event: RunStart<'_>) -> HookAction<Message> {
        HookAction::stop("stopped at start")
    }
}

#[derive(Clone, Default)]
struct Settled(Arc<Mutex<Option<String>>>);
impl AgentHook for Settled {
    async fn on_run_settled(&self, _ctx: &HookContext, event: RunSettled<'_>) {
        let seen = match event.outcome {
            SettledOutcome::Response(response) => format!("response:{}", response.output()),
            SettledOutcome::Error(reason) => format!("error:{reason}"),
        };
        let previous = self.0.lock().expect("settled").replace(seen);
        assert!(previous.is_none(), "only one settlement");
    }
}

/// A blocking run a hook stops settles: the fold drains the engine after
/// the error it yields, so `on_run_settled` sees the error. (It used to
/// return at the yield and drop the engine before the hook fired.)
#[tokio::test]
async fn a_blocking_run_a_hook_stops_settles_with_the_error() {
    let settled = Settled::default();
    let agent = AgentBuilder::new(Model::text("never asked"))
        .add_hook(StopAtStart)
        .add_hook(settled.clone())
        .build();
    let error = agent.prompt("go").await.expect_err("stopped");
    assert!(
        matches!(error, PromptError::Cancelled { ref reason, .. } if reason == "stopped at start")
    );
    let seen = settled.0.lock().expect("settled").clone();
    assert!(
        seen.as_deref()
            .is_some_and(|seen| seen.starts_with("error:") && seen.ends_with("stopped at start")),
        "{seen:?}"
    );
}

#[tokio::test]
async fn a_rejected_submission_settles_as_an_error_without_saving_the_answer() {
    #[derive(Debug, schemars::JsonSchema)]
    struct Address {
        #[schemars(rename = "value")]
        _value: String,
    }
    impl<'de> serde::Deserialize<'de> for Address {
        fn deserialize<D: serde::Deserializer<'de>>(reader: D) -> Result<Self, D::Error> {
            let value = serde_json::Value::deserialize(reader)?;
            Err(serde::de::Error::custom(value))
        }
    }
    let store = rig_memory::MemoryStore::default();
    let settled = Settled::default();
    let model = Model::from_turns([crate::test_utils::MockTurn::tool_call(
        "id",
        "submit",
        serde_json::json!({"value":"rejected-address"}),
    )]);
    let result = AgentBuilder::new(model)
        .memory(store.clone())
        .add_hook(settled.clone())
        .extractor::<Address>()
        .extract("address")
        .await;
    assert!(
        matches!(
            result,
            Err(crate::completion::StructuredOutputError::Deserialization { ref error, .. }) if error.to_string().contains("rejected-address")
        ),
        "{result:?}"
    );
    let reason = settled
        .0
        .lock()
        .expect("settled")
        .clone()
        .expect("one settlement");
    assert!(reason.starts_with("error:") && !reason.contains("rejected-address"));
    assert!(
        rig_memory::load(&store, "agent")
            .expect("memory")
            .messages()
            .is_empty()
    );
}

mod slow_stream {}

#[derive(Clone, Default)]
struct CommittedHistory(Arc<Mutex<Option<Vec<rig_core::message::Message>>>>);

impl AgentHook for CommittedHistory {
    async fn on_run_settled(&self, _ctx: &HookContext, event: RunSettled<'_>) {
        let SettledOutcome::Error(error) = event.outcome else {
            panic!("the reasoning-only capped turn fails");
        };
        assert!(error.contains(&rig_core::completion::FinishReason::Length.no_answer_message()));
        let previous = self.0.lock().expect("history").replace(
            event
                .messages
                .expect("the run was constructed")
                .iter()
                .map(|message| rig_core::completion::Message::clone(message))
                .collect(),
        );
        assert!(previous.is_none(), "exactly one settlement");
    }
}

/// The hook must expose actual committed state on both error surfaces.
/// A controlled model pins the no-answer decision independently of whether
/// a live provider happens to spend its small cap entirely on reasoning;
/// the six-wire capped cassette cells use the same settlement field.
#[tokio::test]
async fn capped_reasoning_settlement_exposes_only_the_committed_prompt() {
    use futures::StreamExt;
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
        let captured = CommittedHistory::default();
        let agent = AgentBuilder::new(model).add_hook(captured.clone()).build();
        if streamed {
            let mut stream = agent.prompt("solve this").stream();
            let mut failed = false;
            while let Some(item) = stream.next().await {
                if item.is_err() {
                    failed = true;
                    break;
                }
            }
            assert!(failed);
        } else {
            agent
                .prompt("solve this")
                .await
                .expect_err("capped reasoning has no answer");
        }
        assert_eq!(
            captured.0.lock().expect("history").as_deref(),
            Some([Message::user("solve this")].as_slice())
        );
    }
}
