//! Shared test fixtures and builders for OpenAI Responses and Chat wire tests.

use serde_json::{Value, json};

use crate::providers::openai::OpenAIConfig;
use crate::providers::openai::responses_api::wire::Responses;
use crate::wire::WireFrame;

pub(in crate::providers::openai) fn responses_wire(model: &str) -> Responses {
    OpenAIConfig::new("test-key").responses(model)
}

pub(in crate::providers::openai) fn frames(events: &[Value]) -> Vec<WireFrame> {
    events
        .iter()
        .map(|event| WireFrame::Text(event.to_string()))
        .collect()
}

pub(in crate::providers::openai) fn sample_response(status: &str) -> Value {
    json!({
        "id": "resp_123",
        "object": "response",
        "created_at": 0,
        "status": status,
        "model": "gpt-5.4",
        "output": [],
        "tools": [],
    })
}

pub(in crate::providers::openai) fn item_done(
    output_index: u64,
    sequence: u64,
    item: Value,
) -> Value {
    json!({
        "type": "response.output_item.done",
        "output_index": output_index,
        "sequence_number": sequence,
        "item": item,
    })
}

pub(in crate::providers::openai) fn completed_with(sequence: u64, output: Value) -> Value {
    let mut response = sample_response("completed");
    response["output"] = output;
    json!({
        "type": "response.completed",
        "sequence_number": sequence,
        "response": response,
    })
}

pub(in crate::providers::openai) fn output_message(id: &str, text: &str) -> Value {
    json!({
        "type": "message",
        "id": id,
        "role": "assistant",
        "status": "completed",
        "content": [{ "type": "output_text", "annotations": [], "logprobs": [], "text": text }],
    })
}

pub(in crate::providers::openai) fn output_reasoning(id: &str, summaries: &[&str]) -> Value {
    json!({
        "type": "reasoning",
        "id": id,
        "summary": summaries
            .iter()
            .map(|text| json!({ "type": "summary_text", "text": text }))
            .collect::<Vec<_>>(),
        "encrypted_content": format!("ciphertext-of-{id}"),
    })
}

pub(in crate::providers::openai) fn output_function_call(
    id: &str,
    call_id: &str,
    name: &str,
    arguments: &str,
) -> Value {
    json!({
        "type": "function_call",
        "id": id,
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
        "status": "completed",
    })
}

pub(in crate::providers::openai) fn added_call(
    index: usize,
    id: &str,
    call_id: &str,
    name: &str,
) -> Value {
    json!({
        "type": "response.output_item.added",
        "output_index": index,
        "item": {"type": "function_call", "id": id, "call_id": call_id, "name": name, "arguments": ""},
    })
}

pub(in crate::providers::openai) fn argument_delta(index: usize, delta: &str) -> Value {
    json!({
        "type": "response.function_call_arguments.delta",
        "output_index": index,
        "delta": delta,
    })
}

pub(in crate::providers::openai) fn done_call(
    index: usize,
    id: &str,
    call_id: &str,
    name: &str,
    arguments: &str,
) -> Value {
    json!({
        "type": "response.output_item.done",
        "output_index": index,
        "item": output_function_call(id, call_id, name, arguments),
    })
}
