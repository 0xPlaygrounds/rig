//! Every agent surface sends through the model, so the request boundary
//! rejects an empty turn before the provider sees it: on an awaited run, a
//! streamed run and an extraction alike.

use serde_json::json;

use crate::{
    agent::{AgentBuilder, DispatchAction},
    completion::Message,
    test_utils::harness::{FnHook, drain_stream},
    test_utils::{MockStreamEvent, MockTurn},
};
use rig_core::Model;

fn parsed(message: serde_json::Value) -> Message {
    serde_json::from_value(message).expect("an empty list parses")
}

#[tokio::test]
async fn a_streamed_run_rejects_each_empty_piece_before_the_provider() {
    let cases = [
        (
            Message::user("hello"),
            Vec::new(),
            true,
            "request has an empty chat history",
        ),
        (
            parsed(json!({"role": "user", "content": []})),
            Vec::new(),
            false,
            "user message at index 0 has no content",
        ),
        (
            Message::user("hello"),
            vec![parsed(
                json!({"role": "assistant", "id": null, "content": []}),
            )],
            false,
            "assistant message at index 0 has no content",
        ),
    ];
    for (prompt, history, clear, expected) in cases {
        let model = Model::from_stream_turns([[
            MockStreamEvent::text("unreachable"),
            MockStreamEvent::final_response(crate::completion::Usage::default()),
        ]]);
        let agent = AgentBuilder::new(model.clone()).build();
        let mut runner = agent.prompt(prompt).history(history);
        if clear {
            runner = runner.add_hook(FnHook::on_dispatch(|_, event| match event.kind {
                rig_core::effect::EffectKind::Completion { request, stream } => {
                    let mut request = request.clone();
                    std::sync::Arc::make_mut(&mut request).chat_history.clear();
                    DispatchAction::Patch(rig_core::effect::EffectKind::Completion {
                        request,
                        stream: *stream,
                    })
                }
                _ => DispatchAction::Proceed,
            }));
        }
        let error = drain_stream(runner.stream()).await.expect_err();
        assert!(error.to_string().contains(expected), "{error}");
        assert_eq!(model.request_count(), 0, "{expected}");
    }
}

#[tokio::test]
async fn an_extraction_rejects_empty_input_before_the_provider() {
    let model = Model::from_turns([MockTurn::text("unreachable")]);
    let extractor = AgentBuilder::new(model.clone()).extractor::<serde_json::Value>();
    let error = extractor
        .extract(parsed(json!({"role": "user", "content": []})))
        .await
        .expect_err("the extraction fails");
    assert!(error.to_string().contains("has no content"), "{error}");
    assert_eq!(model.request_count(), 0);
}
