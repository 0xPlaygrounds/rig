use serde_json::{Value, json};

use super::tests::{
    FLASH_3 as MODEL, FLASH_25, completed_with, config, delta, frame, input_of, start, stop, tool,
    tool_result_msg, wire,
};
use super::{InteractionResume, Interactions};
use crate::completion::{CompletionRequest, CompletionResponse, ReplayTarget, ToolDefinition};
use crate::message::{
    AssistantContent, AssistantMessage, CallId, DocumentSourceKind, Image, ImageMediaType, Message,
    Origin, StopReason, ToolCall, ToolFunction, ToolName, ToolResultContent, UserContent,
};
use crate::providers::gemini::{GeminiConfig, completion::GenerateContent};
use crate::test_utils::history::{assert_restated_agrees, decode};
use crate::wire::{Mode, WireFrame};

fn resource(steps: Vec<Value>, status: &str) -> WireFrame {
    frame(json!({"id": "int_1", "model": MODEL, "status": status, "steps": steps}))
}

fn whole(steps: Vec<Value>, status: &str) -> CompletionResponse {
    decode(&wire(MODEL), Mode::Unary, [resource(steps, status)]).expect("the resource decodes")
}

fn tools_of(history: &[std::sync::Arc<Message>]) -> Vec<std::sync::Arc<ToolDefinition>> {
    let mut names: Vec<String> = Vec::new();
    for message in history {
        let named: Vec<String> = match &**message {
            Message::Assistant(turn) => turn
                .tool_calls()
                .map(|c| c.function.name.to_string())
                .collect(),
            Message::User { content } => content
                .iter()
                .filter_map(|p| match p {
                    UserContent::ToolResult(r) => Some(r.name.to_string()),
                    _ => None,
                })
                .collect(),
            Message::System { .. } => Vec::new(),
        };
        for name in named {
            if !names.contains(&name) {
                names.push(name);
            }
        }
    }
    names.iter().map(|name| tool(name).into()).collect()
}

fn sent(target: &Interactions, mut history: Vec<Message>) -> Vec<Value> {
    history.push(Message::user("next"));
    let mut request = CompletionRequest::from(history);
    request.tools = tools_of(&request.chat_history);
    input_of(target, request)
}

fn replayed_to(target: &Interactions, response: &CompletionResponse) -> Vec<Value> {
    let steps = sent(
        target,
        vec![Message::user("q"), response.message().expect("a turn")],
    );
    let count = steps.len();
    steps
        .into_iter()
        .skip(1)
        .take(count.saturating_sub(2))
        .collect()
}

fn text_step(text: &str) -> Value {
    json!({"type": "model_output", "content": [{"type": "text", "text": text}]})
}

fn image_item() -> Value {
    json!({"type": "image", "data": "aW1n", "mime_type": "image/png"})
}

fn audio_item() -> Value {
    json!({"type": "audio", "data": "YXVk", "mime_type": "audio/wav"})
}

fn mixed_step() -> Value {
    json!({"type": "model_output", "content": [{"type": "text", "text": "Here it is."}, image_item(), audio_item()]})
}

fn calling(name: &str) -> Message {
    let call = ToolCall::new(
        CallId::from_wire("c_1"),
        ToolFunction::new(ToolName::new(name).expect("name"), json!({})),
    );
    let mut turn = AssistantMessage::new(vec![AssistantContent::ToolCall(call)]);
    turn.origin = Some(Origin::new("other.api", "other", "other-model"));
    turn.stop = Some(StopReason::ToolUse);
    Message::Assistant(turn)
}

#[test]
fn a_mixed_output_reaches_another_model_as_its_canonical_blocks() {
    let response = whole(vec![mixed_step()], "completed");
    assert_eq!(
        replayed_to(&wire(FLASH_25), &response),
        [
            text_step("Here it is."),
            json!({"type": "model_output", "content": [image_item()]})
        ]
    );
}

#[test]
fn a_streamed_mixed_output_agrees_with_the_whole() {
    assert_restated_agrees(
        &wire(MODEL),
        [resource(vec![mixed_step()], "completed")],
        [
            start(0, json!({"type": "model_output"})),
            delta(0, json!({"type": "text", "text": "Here "})),
            delta(0, json!({"type": "text", "text": "it is."})),
            delta(0, image_item()),
            delta(0, audio_item()),
            stop(0),
            completed_with(json!({"id": "int_1", "model": MODEL, "status": "completed"})),
        ],
    );
}

#[test]
fn a_resumed_turn_replays_to_its_model_as_the_same_model() {
    let thought = json!({"type": "thought", "signature": "c2lnX3Jlc3VtZQ=="});
    let output = text_step("done");
    let resume = InteractionResume::new(config(), "int_1");
    let streamed = vec![
        frame(
            json!({"event_type": "interaction.created", "interaction": {"id": "int_1", "model": MODEL, "status": "in_progress"}}),
        ),
        start(0, thought.clone()),
        stop(0),
        start(1, output.clone()),
        stop(1),
        completed_with(json!({"id": "int_1", "status": "completed"})),
    ];
    for (mode, frames) in [
        (
            Mode::Unary,
            vec![resource(vec![thought.clone(), output.clone()], "completed")],
        ),
        (Mode::Streaming, streamed),
    ] {
        let response = decode(&resume, mode, frames).expect("the resumed reply decodes");
        assert_eq!(response.origin.model, MODEL, "{mode:?}");
        assert_eq!(
            replayed_to(&wire(MODEL), &response),
            [thought.clone(), output.clone()],
            "{mode:?}"
        );
    }
}

#[test]
fn unexpected_fields_never_fail_the_reply() {
    let document = json!({
        "id": "int_1", "model": MODEL, "status": "completed",
        "usage": {"total_input_tokens": "10", "total_output_tokens": 5, "total_thought_tokens": [1]},
        "tools": [{"type": "x_rig_tool"}],
        "response_modalities": ["x_rig_modality"],
        "steps": [
            {"type": "file_search_result", "result": [{"title": 1}]},
            {"type": "function_call", "id": "c_1", "name": 5},
            text_step("done"),
        ],
    });
    for (mode, f) in [
        (Mode::Unary, frame(document.clone())),
        (Mode::Streaming, completed_with(document.clone())),
    ] {
        let response = decode(&wire(MODEL), mode, [f]).expect("the reply decodes");
        assert_eq!(
            (
                response.usage.input_tokens,
                response.usage.output_tokens,
                response.usage.reasoning_tokens
            ),
            (Some(10), Some(5), None)
        );
        assert_eq!(response.stop(), StopReason::Stop);
    }
    let response = whole(
        document["steps"].as_array().cloned().unwrap_or_default(),
        "completed",
    );
    assert!(
        matches!(response.choice.as_slice(), [AssistantContent::Opaque(o), AssistantContent::Text(t)] if o.replay && t.text == "done"),
        "{:?}",
        response.choice
    );
}

#[test]
fn results_continuing_a_stored_interaction_are_sent() {
    let result = tool_result_msg("c_1", "add", vec![ToolResultContent::text("18")]);
    for (params, sent_result) in [
        (Some(json!({"previous_interaction_id": "int_0"})), true),
        (None, false),
    ] {
        let mut request = CompletionRequest::from(vec![result.clone(), Message::user("next")]);
        request.additional_params = params;
        request.tools = vec![tool("add").into()];
        let steps = input_of(&wire(MODEL), request);
        assert_eq!(
            steps.iter().any(|s| s["type"] == "function_result"),
            sent_result,
            "{steps:?}"
        );
    }
}

#[test]
fn a_multi_part_result_reaches_gemini_2_as_one_string() {
    let image = ToolResultContent::Image(Image {
        data: DocumentSourceKind::base64("aW1n"),
        media_type: Some(ImageMediaType::PNG),
        ..Image::default()
    });
    for content in [
        vec![
            ToolResultContent::text("line one"),
            ToolResultContent::text("line two"),
        ],
        vec![ToolResultContent::text("line one"), image],
    ] {
        let steps = sent(
            &wire(FLASH_25),
            vec![
                Message::user("q"),
                calling("read"),
                tool_result_msg("c_1", "read", content),
            ],
        );
        let step = steps
            .iter()
            .find(|s| s["type"] == "function_result")
            .expect("the result is sent");
        assert!(
            step["result"]
                .as_str()
                .is_some_and(|t| t.starts_with("line one")),
            "{step}"
        );
    }
}

#[test]
fn every_gemini_wire_classifies_a_model_alike() {
    let rest = GenerateContent::new(GeminiConfig::new("k"), MODEL);
    for model in [
        "gemini-flash-latest",
        "models/gemini-2.5-flash",
        MODEL,
        "claude-sonnet-4",
    ] {
        assert_eq!(wire(model).accepts(model), rest.accepts(model), "{model}");
    }
    assert!(
        !wire("models/gemini-2.5-flash")
            .accepts("models/gemini-2.5-flash")
            .tool_result_images
    );
}

#[test]
fn a_stored_continuation_keeps_its_results_without_declared_tools() {
    let mut request = CompletionRequest::from(vec![tool_result_msg(
        "c_1",
        "add",
        vec![ToolResultContent::text("18")],
    )]);
    request.additional_params = Some(json!({"previous_interaction_id": "int_0"}));
    assert_eq!(
        input_of(&wire(MODEL), request),
        [json!({"type": "function_result", "name": "add", "call_id": "c_1", "result": "18"})]
    );
}
