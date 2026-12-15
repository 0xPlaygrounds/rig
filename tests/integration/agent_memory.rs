#![allow(clippy::expect_used)]

use futures::StreamExt;
use rig::agent::MultiTurnStreamItem;
use rig::completion::{Message, Usage};
use rig::memory::{MemoryStore, load};
use rig::message::{AssistantContent, CallId, UserContent};
use rig::streaming::{Item, StreamEvent};
use rig::test_utils::{MockAddTool, MockStreamEvent, MockTurn};
use rig::{AgentBuilder, Model};
use serde_json::json;

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct Sum {
    total: u32,
}

#[tokio::test]
async fn a_stream_resumes_the_tool_exchange_and_accepted_typed_answer() {
    let store = MemoryStore::default();
    let accepted = r#"{"total":7}"#;
    let model = Model::from_turns([
        MockTurn::tool_call("sum", "add", json!({"x": 3, "y": 4})),
        MockTurn::text("Seven"),
        MockTurn::text(accepted),
    ]);
    let agent = AgentBuilder::new(model.clone())
        .tool(MockAddTool)
        .default_max_turns(2)
        .memory(store.clone())
        .conversation("math")
        .build();
    agent.prompt("Add 3 and 4").await.expect("tool run");
    let sum = agent.prompt("As JSON").typed::<Sum>().await.expect("sum");
    assert_eq!(sum.output.total, 7);

    let streaming = Model::from_stream_turns([[
        MockStreamEvent::text("Odd"),
        MockStreamEvent::final_response(Usage::default()),
    ]]);
    let reader = AgentBuilder::new(streaming.clone())
        .tool(MockAddTool)
        .memory(store.clone())
        .build();
    let mut stream = reader.prompt("Parity?").conversation("math").stream();
    let mut answer = None;
    while let Some(item) = stream.next().await {
        if let MultiTurnStreamItem::FinalResponse(response) = item.expect("stream item") {
            answer = Some(response);
        }
    }
    assert_eq!(answer.expect("final response").output(), "Odd");

    let requests = streaming.requests();
    let history = &requests.first().expect("stream request").chat_history;
    let messages: Vec<&Message> = history.iter().map(AsRef::as_ref).collect();
    let [ask, call, result, reply, typed, value, parity]: [&Message; 7] =
        messages.try_into().expect("two exchanges and a prompt");
    assert_eq!(ask, &Message::user("Add 3 and 4"));
    let id = CallId::from_wire("sum");
    assert!(matches!(call, Message::Assistant(turn)
        if matches!(turn.content.as_slice(), [AssistantContent::ToolCall(tool)]
            if tool.id == id && tool.function.name == "add")));
    assert!(matches!(result, Message::User { content }
        if matches!(content.as_slice(), [UserContent::ToolResult(output)]
            if output.call == id && !output.is_error
                && output.content.first().and_then(|part| part.as_json()) == Some(&json!(7)))));
    assert!(matches!(reply, Message::Assistant(turn) if turn.text() == "Seven"));
    assert_eq!(typed, &Message::user("As JSON"));
    assert!(matches!(value, Message::Assistant(turn) if turn.text() == accepted));
    assert_eq!(parity, &Message::user("Parity?"));
    let buffered = model.requests();
    for (request, len) in buffered.iter().zip([1, 3, 5]) {
        assert_eq!(request.chat_history, history.get(..len).expect("prefix"));
    }
    assert_eq!(buffered.len(), 3);
    let saved = load(&store, "math").expect("saved conversation");
    let (last, previous) = saved.messages().split_last().expect("streamed turn");
    assert_eq!(previous, history.as_slice());
    assert!(matches!(last.as_ref(), Message::Assistant(turn) if turn.text() == "Odd"));

    // Without tools, only the outgoing request flattens the pair to text.
    let plain = Model::text("Yes");
    rig::Agent::new(plain.clone())
        .prompt("Still odd?")
        .memory(store.clone())
        .conversation("math")
        .await
        .expect("tool-free continuation");
    let requests = plain.requests();
    let sent = &requests.first().expect("tool-free request").chat_history;
    assert!(
        matches!(sent.get(1).map(AsRef::as_ref), Some(Message::Assistant(turn))
        if turn.tool_calls().next().is_none() && turn.text().contains("add"))
    );
    let result = sent
        .get(2)
        .and_then(|message| message.rag_text())
        .expect("text result");
    assert!(result.contains("add") && result.contains('7'));
    let after = load(&store, "math").expect("original tool history");
    assert!(after.messages().starts_with(saved.messages()));
}

#[tokio::test]
async fn an_error_after_visible_text_preserves_the_previous_conversation() {
    let store = MemoryStore::default();
    let writer = AgentBuilder::new(Model::text("Kept"))
        .memory(store.clone())
        .build();
    writer
        .prompt("First")
        .conversation("chat")
        .await
        .expect("seed");
    let before = load(&store, "chat").expect("seed conversation");
    assert_eq!(before.messages().len(), 2);

    let model = Model::from_stream_turns([[
        MockStreamEvent::text("Partial"),
        MockStreamEvent::error("interrupted"),
    ]]);
    let reader = AgentBuilder::new(model).memory(store.clone()).build();
    let mut stream = reader.prompt("Next").conversation("chat").stream();
    let mut visible = String::new();
    let mut failed = false;
    while let Some(item) = stream.next().await {
        match item {
            Ok(MultiTurnStreamItem::StreamAssistantItem(Item::Event(StreamEvent::Text {
                text,
                ..
            }))) => visible.push_str(&text),
            Err(_) => {
                assert_eq!(visible, "Partial");
                failed = true;
            }
            _ => {}
        }
    }
    assert!(failed, "missing stream error");
    let after = load(&store, "chat").expect("conversation after failure");
    assert_eq!(after.messages(), before.messages());
}
