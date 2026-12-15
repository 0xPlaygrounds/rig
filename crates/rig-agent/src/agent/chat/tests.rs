use std::sync::{Arc, OnceLock};

use rig_core::{
    Model,
    completion::Usage,
    message::Message,
    test_utils::{MockStreamEvent, MockTurn},
};
use rig_memory::{MemoryStore, Store};
use tokio::sync::Notify;

use crate::{
    Agent, AgentBuilder, AgentHook, HookContext,
    agent::{HookAction, RunSettled, RunStart},
    completion::StructuredOutputError,
};

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct Address {
    value: std::net::IpAddr,
}

#[tokio::test]
async fn only_decoded_exchanges_survive_and_the_store_is_not_used() {
    let store = MemoryStore::default();
    let usage = Usage::new().total_tokens(13);
    let model = Model::from_turns([
        MockTurn::text(r#"{"value":"invalid"}"#),
        MockTurn::text(r#"{"value":"127.0.0.1"}"#).with_usage(usage),
        MockTurn::error("offline"),
    ]);
    let mut chat = AgentBuilder::new(model.clone())
        .max_output_retries(0)
        .memory(store.clone())
        // A read of this invalid log would fail before reaching the model.
        .conversation("invalid/log")
        .build_chat();
    drop(chat.prompt("unpolled"));
    assert_eq!(model.request_count(), 0);
    assert!(matches!(
        chat.prompt_typed::<Address>("first").await,
        Err(StructuredOutputError::Deserialization { .. })
    ));
    assert!(chat.history.is_empty());
    let typed = chat
        .prompt_typed::<Address>("second")
        .await
        .expect("a valid address");
    assert!(chat.prompt("third").await.is_err());
    assert!(typed.output.value.is_loopback());
    assert_eq!(typed.usage, usage);
    assert_eq!(typed.completion_calls.len(), 1);
    assert_eq!(chat.history.len(), 2);
    assert_eq!(
        chat.history.first().map(AsRef::as_ref),
        Some(&Message::user("second"))
    );
    assert_eq!(
        model
            .requests()
            .iter()
            .map(|request| request.chat_history.len())
            .collect::<Vec<_>>(),
        [1, 1, 3]
    );
    assert!(store.logs().expect("logs").is_empty());
}

struct SharedPrompt(Arc<OnceLock<Arc<Message>>>);

impl AgentHook for SharedPrompt {
    async fn on_run_start(&self, _: &HookContext, event: RunStart<'_>) -> HookAction<Message> {
        if let Some(previous) = self.0.get() {
            assert!(Arc::ptr_eq(
                previous,
                event.history.first().expect("shared prompt")
            ));
            HookAction::Continue
        } else {
            HookAction::Apply(Message::user("rewritten"))
        }
    }
}

#[tokio::test]
async fn shares_committed_messages_and_switches_agents_without_losing_the_receipt() {
    let first = Arc::default();
    let mut chat = AgentBuilder::new(Model::from_turns([
        MockTurn::text("one"),
        MockTurn::text("two"),
    ]))
    .add_hook(SharedPrompt(Arc::clone(&first)))
    .build_chat();
    let reply = chat.prompt("original").await.expect("first turn");
    first
        .set(chat.history.first().expect("prompt").clone())
        .expect("first turn");
    chat.prompt("more").await.expect("second turn");
    let stream = Model::from_stream_turns([
        [
            MockStreamEvent::text("discard"),
            MockStreamEvent::error("offline"),
        ],
        [
            MockStreamEvent::text("keep"),
            MockStreamEvent::final_response_with_total_tokens(7),
        ],
    ]);
    let mut chat = chat.delegate(Agent::new(stream.clone()));
    let mut seen = String::new();
    assert!(
        chat.stream_text("failed", |s| seen.push_str(s))
            .await
            .is_err()
    );
    let last = chat
        .stream_text("last", |s| seen.push_str(s))
        .await
        .expect("complete");
    assert_eq!(seen, "discardkeep");
    assert_eq!(last.usage.total_tokens, Some(7));
    assert_eq!(last.completion_calls.len(), 1);
    assert_eq!(last.output, "keep");
    assert_eq!(reply.output, "one");
    let requests = stream.requests();
    let sent = &requests.last().expect("last request").chat_history;
    assert_eq!(sent.len(), 5);
    assert_eq!(
        sent.first().map(AsRef::as_ref),
        Some(&Message::user("rewritten"))
    );
    assert_eq!(chat.into_messages().len(), 6);
}

struct HoldSettlement(Arc<Notify>);

impl AgentHook for HoldSettlement {
    async fn on_run_settled(&self, _: &HookContext, _: RunSettled<'_>) {
        self.0.notify_one();
        std::future::pending::<()>().await;
    }
}

#[tokio::test]
async fn dropping_during_settlement_does_not_commit_visible_text() {
    let model = Model::from_stream_turns([[
        MockStreamEvent::text("visible"),
        MockStreamEvent::final_response_with_default_usage(),
    ]]);
    let gate = Arc::new(Notify::new());
    let mut chat = AgentBuilder::new(model)
        .add_hook(HoldSettlement(gate.clone()))
        .build_chat();
    let mut seen = String::new();
    tokio::select! {
        _ = gate.notified() => {},
        _ = chat.stream_text("drop", |s| seen.push_str(s)) => panic!("settlement was not held"),
    }
    assert_eq!(seen, "visible");
    assert!(chat.history.is_empty());
}
