//! Decoder tests. Each states a reply shape Ollama's `/api/chat` documents
//! (`docs/api.md`) or one the inline `<think>` split must survive; the
//! recorded replies are pinned by the `ollama` cassettes.

use super::*;
use crate::completion::{CompletionRequest, CompletionResponse};
use crate::message::AssistantContent;
use crate::operation::Completion;
use crate::providers::ollama::OllamaConfig;
use crate::session::{Input, Machine};
use crate::streaming::{Item, PartKind, StreamEvent};
use crate::wire::{Call, Mode, Operation, Wire};
use serde_json::json;

const MODEL: &str = "llama3.2";

fn frames(records: &[Value]) -> Vec<WireFrame> {
    records
        .iter()
        .map(|r| WireFrame::Text(r.to_string()))
        .collect()
}

fn record(model: &str, message: Value) -> Value {
    json!({"model": model, "created_at": "2026-10-05T00:00:00Z", "message": message, "done": false})
}

fn asst(content: &str) -> Value {
    json!({"role": "assistant", "content": content})
}

fn chunk(content: &str) -> Value {
    record(MODEL, asst(content))
}

fn chunk_for(model: &str, content: &str) -> Value {
    record(model, asst(content))
}

fn think_chunk(model: &str, thinking: &str) -> Value {
    record(
        model,
        json!({"role": "assistant", "content": "", "thinking": thinking}),
    )
}

fn done(model: &str, reason: &str) -> Value {
    json!({
        "model": model, "created_at": "2026-10-05T00:00:00Z",
        "message": {"role": "assistant", "content": ""},
        "done": true, "done_reason": reason,
        "total_duration": 100, "prompt_eval_count": 12, "prompt_eval_cached_count": 4, "eval_count": 7,
    })
}

fn whole(model: &str, message: Value, reason: &str) -> Value {
    let mut reply = done(model, reason);
    reply["message"] = message;
    reply
}

fn decode(model: &str, mode: Mode, records: &[Value]) -> Result<CompletionResponse, ProviderError> {
    let wire = OllamaConfig::new().native_completion(model);
    crate::test_utils::history::decode(&wire, mode, frames(records))
}

fn decode_ok(model: &str, mode: Mode, records: &[Value]) -> CompletionResponse {
    decode(model, mode, records).expect("the reply decodes")
}

fn blocks(response: &CompletionResponse) -> Vec<(&'static str, String)> {
    response
        .choice
        .iter()
        .filter_map(|block| match block {
            AssistantContent::Text(text) => Some(("text", text.text.clone())),
            AssistantContent::Reasoning(r) => Some(("reasoning", r.text.clone())),
            _ => None,
        })
        .collect()
}

fn events_after_each(model: &str, records: &[Value]) -> Vec<Vec<StreamEvent>> {
    stepped(model, 0, records)
}

fn stepped(model: &str, seed: u128, records: &[Value]) -> Vec<Vec<StreamEvent>> {
    let wire = OllamaConfig::new().native_completion(model);
    let describe = wire.describe();
    let fold = Completion::fold(
        &CompletionRequest::new("hi"),
        &mut Call::new(&describe, Mode::Streaming),
    )
    .seeded(seed);
    let mut reply = crate::driver::Reply::new(fold, wire.decoder(), Some(wire.reassembler()));
    let mut out = crate::session::Tx::default();
    let mut seen = Vec::new();
    let mut taken = Vec::new();
    for frame in frames(records) {
        let turn = reply.step(
            std::time::Duration::ZERO,
            Input::Frame(crate::link::Sole, frame),
            &mut out,
        );
        assert!(turn.is_ok(), "the record decodes: {turn:?}");
        while let Some(crate::streaming::Taken::Item(item)) = reply
            .state
            .take_next(crate::wire::reply::Disposition::Observe, || {
                out.events.pop_front()
            })
        {
            if let Ok(Item::Event(event)) = item {
                taken.push(event);
            }
        }
        seen.push(taken.clone());
    }
    seen
}

fn streamed(events: &[StreamEvent]) -> (String, String) {
    let (mut text, mut reasoning) = (String::new(), String::new());
    for event in events {
        match event {
            StreamEvent::Text { text: f, .. } => text.push_str(f),
            StreamEvent::Reasoning { text: f, .. } => reasoning.push_str(f),
            _ => {}
        }
    }
    (text, reasoning)
}

fn rebuilt(records: &[Value]) -> Value {
    crate::wire::document::rebuild(
        &ChatDecoder::default(),
        document::ChatResponse::default(),
        frames(records),
    )
}

#[test]
fn a_line_is_a_record_unknown_or_corrupt() {
    let decoder = ChatDecoder::default();
    let line = |text: &str| decoder.classify(WireFrame::Text(text.to_owned()));
    assert!(matches!(
        line(&chunk("hi").to_string()),
        WireEvent::Known(_)
    ));
    assert!(matches!(line("{not json"), WireEvent::Corrupt(_)));
    assert!(matches!(line(r#"{"done": 42}"#), WireEvent::Known(_)));
    assert!(matches!(
        line(r#"{"status": "ok"}"#),
        WireEvent::Unknown { .. }
    ));
    assert!(matches!(line("[1]"), WireEvent::Unknown { .. }));
    let mistyped = decode(MODEL, Mode::Streaming, &[json!({"done": 42, "message": 7})]);
    assert!(
        matches!(mistyped, Err(ProviderError::Truncated)),
        "{mistyped:?}"
    );
}

#[test]
fn ndjson_records_stream_into_one_answer() {
    let records = [chunk("The sky "), chunk("is blue."), done(MODEL, "stop")];
    let response = decode_ok(MODEL, Mode::Streaming, &records);
    assert_eq!(blocks(&response), [("text", "The sky is blue.".to_owned())]);
    assert_eq!(response.finish_reason(), Some(FinishReason::Stop));
    assert_eq!(
        (
            response.usage.input_tokens,
            response.usage.output_tokens,
            response.usage.total_tokens,
            response.usage.cached_input_tokens
        ),
        (Some(12), Some(7), Some(19), Some(4))
    );
    assert_eq!(response.model(), Some(MODEL));
    assert_eq!(response.raw, whole(MODEL, asst("The sky is blue."), "stop"));
}

#[test]
fn thinking_is_reasoning() {
    let records = [
        think_chunk(MODEL, "Rayleigh "),
        think_chunk(MODEL, "scattering."),
        chunk("Blue."),
        done(MODEL, "stop"),
    ];
    let response = decode_ok(MODEL, Mode::Streaming, &records);
    assert_eq!(
        blocks(&response),
        [
            ("reasoning", "Rayleigh scattering.".to_owned()),
            ("text", "Blue.".to_owned())
        ]
    );
}

#[test]
fn a_reply_stepped_twice_from_one_seed_emits_the_same_events_and_call_ids() {
    let call = |city: &str| json!({"function": {"name": "weather", "arguments": {"city": city}}});
    let records = [
        record(
            MODEL,
            json!({"role": "assistant", "content": "", "tool_calls": [call("Paris"), call("Rome")]}),
        ),
        done(MODEL, "stop"),
    ];
    let ids = |events: &[StreamEvent]| -> Vec<String> {
        events
            .iter()
            .filter_map(|e| match e {
                StreamEvent::End {
                    content: AssistantContent::ToolCall(c),
                    ..
                } => Some(c.id.wire().into_owned()),
                _ => None,
            })
            .collect()
    };
    let first = stepped(MODEL, 7, &records).pop().unwrap_or_default();
    let again = stepped(MODEL, 7, &records).pop().unwrap_or_default();
    let other = stepped(MODEL, 1 << 90, &records).pop().unwrap_or_default();
    assert_eq!(first, again);
    let issued = ids(&first);
    assert_eq!(issued.len(), 2);
    assert_ne!(issued.first(), issued.last());
    assert!(ids(&other).iter().all(|id| !issued.contains(id)));
}

#[test]
fn ndjson_tool_calls_stream_through_the_writer() {
    let call = |id: &str, city: &str| json!({"id": id, "function": {"index": 0, "name": "weather", "arguments": {"city": city}}});
    let records = [
        record(
            MODEL,
            json!({"role": "assistant", "content": "", "tool_calls": [call("call_a", "Paris")]}),
        ),
        record(
            MODEL,
            json!({"role": "assistant", "content": "", "tool_calls": [call("call_b", "Rome")]}),
        ),
        done(MODEL, "stop"),
    ];
    let response = decode_ok(MODEL, Mode::Streaming, &records);
    let calls: Vec<_> = response.tool_calls().collect();
    assert_eq!(calls.len(), 2);
    assert_eq!(
        (calls[0].id.wire().as_ref(), calls[1].id.wire().as_ref()),
        ("call_a", "call_b")
    );
    assert_eq!(calls[0].function.name.as_str(), "weather");
    assert_eq!(
        calls[1].function.arguments.get("city"),
        Some(&json!("Rome"))
    );
    assert_eq!(response.finish_reason(), Some(FinishReason::ToolCalls));

    let first = &events_after_each(MODEL, &records)[0];
    assert!(first.iter().any(|e| matches!(e, StreamEvent::Start { kind: PartKind::ToolCall, name: Some(n), .. } if n.as_str() == "weather")));
    assert!(first.iter().any(
        |e| matches!(e, StreamEvent::Arguments { json, .. } if json == r#"{"city":"Paris"}"#)
    ));
}

#[test]
fn a_call_does_not_override_an_explicit_finish_reason() {
    let message = json!({"role": "assistant", "tool_calls": [{"function": {"name": "lookup"}}]});
    for (reason, expected) in [
        ("tool_calls", FinishReason::ToolCalls),
        ("length", FinishReason::Length),
        ("TOOL_CALLS", FinishReason::Other("TOOL_CALLS".into())),
    ] {
        let records = [record(MODEL, message.clone()), done(MODEL, reason)];
        let reply = decode_ok(MODEL, Mode::Streaming, &records);
        assert_eq!(reply.finish_reason(), Some(expected));
        assert_eq!(reply.tool_calls().count(), 1);
        assert_eq!(reply.usage.total_tokens, Some(19));
    }
}

#[test]
fn call_arguments_as_text_or_absent() {
    let reply = whole(
        MODEL,
        json!({"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "a", "arguments": "{\"x\":1}"}},
            {"function": {"name": "b"}},
            {"function": {"arguments": {}}},
        ]}),
        "stop",
    );
    let response = decode_ok(MODEL, Mode::Unary, &[reply]);
    let calls: Vec<_> = response.tool_calls().collect();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].function.arguments.get("x"), Some(&json!(1)));
    assert!(calls[1].function.arguments.is_empty());

    let reply = whole(
        MODEL,
        json!({"role": "assistant", "tool_calls": ["call"]}),
        "stop",
    );
    assert_eq!(
        decode_ok(MODEL, Mode::Unary, &[reply]).tool_calls().count(),
        0
    );
}

#[test]
fn done_reason_is_the_finish_reason() {
    for (reason, expected) in [
        ("stop", FinishReason::Stop),
        ("tool_calls", FinishReason::ToolCalls),
        ("length", FinishReason::Length),
        ("unload", FinishReason::Other("unload".to_owned())),
    ] {
        let reply = whole(MODEL, asst("partial"), reason);
        let response = decode_ok(MODEL, Mode::Unary, &[reply]);
        assert_eq!(response.finish_reason(), Some(expected), "{reason}");
        assert_eq!(response.tool_calls().count(), 0);
    }
}

#[test]
fn an_error_record_fails_and_a_cut_stream_is_truncated() {
    let error = decode(
        MODEL,
        Mode::Streaming,
        &[
            chunk("par"),
            json!({"error": "model runner has unexpectedly stopped"}),
        ],
    )
    .expect_err("the error fails the reply");
    assert!(
        !error.to_string().contains("unexpectedly stopped")
            && error
                .provider_response_body()
                .is_some_and(|body| body.contains("unexpectedly stopped")),
        "{error}"
    );

    let cut = decode(MODEL, Mode::Streaming, &[chunk("par")]).expect_err("no done record");
    assert!(matches!(cut, ProviderError::Truncated), "{cut:?}");
}

#[test]
fn inline_think_splits_the_same_whole_and_streamed() {
    let qwen = "qwen3:4b";
    let cases: [(&str, &str, &str, &[(&str, &str)]); 9] = [
        (
            "terminated",
            MODEL,
            "<think>private</think>\n\nThe answer.",
            &[("reasoning", "private"), ("text", "The answer.")],
        ),
        (
            "after leading whitespace",
            MODEL,
            "\n <think>\nprivate\n</think>\nThe answer.",
            &[("reasoning", "private"), ("text", "The answer.")],
        ),
        (
            "unterminated is reasoning",
            MODEL,
            "<think>never closed",
            &[("reasoning", "never closed")],
        ),
        (
            "absent",
            MODEL,
            "Just an answer.",
            &[("text", "Just an answer.")],
        ),
        (
            "missing opening tag stays text",
            qwen,
            "private\n</think>\n\nThe answer.",
            &[("text", "private\n</think>\n\nThe answer.")],
        ),
        (
            "not at start stays text",
            MODEL,
            "Use <think>x</think> tags.",
            &[("text", "Use <think>x</think> tags.")],
        ),
        (
            "empty block leaves answer",
            MODEL,
            "<think>\n\n</think>\n\nThe answer.",
            &[("text", "The answer.")],
        ),
        (
            "partial close tag is reasoning",
            MODEL,
            "<think>a </th b</think>c",
            &[("reasoning", "a </th b"), ("text", "c")],
        ),
        (
            "prefix of opening tag is text",
            MODEL,
            "<thin ice",
            &[("text", "<thin ice")],
        ),
    ];
    for (case, model, content, expected) in cases {
        let expected: Vec<(&str, String)> =
            expected.iter().map(|&(k, t)| (k, t.to_owned())).collect();
        let reply = whole(model, asst(content), "stop");
        assert_eq!(
            blocks(&decode_ok(model, Mode::Unary, &[reply])),
            expected,
            "{case}, whole"
        );

        let mut records: Vec<Value> = content
            .chars()
            .map(|ch| chunk_for(model, &ch.to_string()))
            .collect();
        records.push(done(model, "stop"));
        assert_eq!(
            blocks(&decode_ok(model, Mode::Streaming, &records)),
            expected,
            "{case}, streamed"
        );
    }
}

#[test]
fn native_thinking_turns_the_split_off() {
    let content = "<think>shown</think> as written";
    let expected = [
        ("reasoning", "native".to_owned()),
        ("text", content.to_owned()),
    ];
    let reply = whole(
        "qwen3:4b",
        json!({"role": "assistant", "content": content, "thinking": "native"}),
        "stop",
    );
    assert_eq!(
        blocks(&decode_ok("qwen3:4b", Mode::Unary, &[reply])),
        expected
    );

    let records = [
        think_chunk("qwen3:4b", "native"),
        chunk_for("qwen3:4b", "<think>shown"),
        chunk_for("qwen3:4b", "</think> as written"),
        done("qwen3:4b", "stop"),
    ];
    assert_eq!(
        blocks(&decode_ok("qwen3:4b", Mode::Streaming, &records)),
        expected
    );
    assert_eq!(
        streamed(&events_after_each("qwen3:4b", &records)[1]).0,
        "<think>shown"
    );
}

#[test]
fn a_reply_without_a_think_tag_streams_record_by_record() {
    let coder = "qwen3-coder:30b";
    let records = [
        chunk_for(coder, "def"),
        chunk_for(coder, " add"),
        chunk_for(coder, "(a, b):"),
        done(coder, "stop"),
    ];
    let events = events_after_each(coder, &records);
    assert_eq!(streamed(&events[0]), ("def".to_owned(), String::new()));
    assert_eq!(streamed(&events[1]).0, "def add");
    assert_eq!(streamed(&events[2]).0, "def add(a, b):");
}

#[test]
fn reasoning_streams_before_the_block_closes() {
    let records = [
        chunk("<thi"),
        chunk("nk>step one"),
        chunk(", step two"),
        chunk("</think>"),
        chunk("\n\n"),
        chunk("Done."),
        done(MODEL, "stop"),
    ];
    let events = events_after_each(MODEL, &records);
    assert_eq!(streamed(&events[0]), (String::new(), String::new()));
    assert_eq!(streamed(&events[1]), (String::new(), "step one".to_owned()));
    assert_eq!(
        streamed(&events[2]),
        (String::new(), "step one, step two".to_owned())
    );
    assert_eq!(streamed(&events[4]).0, "");
    assert_eq!(streamed(&events[5]).0, "Done.");
}

#[test]
fn a_close_tag_split_across_records_is_found() {
    let records = [
        chunk("<think>plan</th"),
        chunk("ink>Answer"),
        done(MODEL, "stop"),
    ];
    let events = events_after_each(MODEL, &records);
    assert_eq!(streamed(&events[0]), (String::new(), "plan".to_owned()));
    assert_eq!(
        streamed(&events[1]),
        ("Answer".to_owned(), "plan".to_owned())
    );
    assert_eq!(
        blocks(&decode_ok(MODEL, Mode::Streaming, &records)),
        [
            ("reasoning", "plan".to_owned()),
            ("text", "Answer".to_owned())
        ]
    );
}

#[test]
fn an_unterminated_block_is_reasoning_and_a_call_ends_the_text() {
    let records = [chunk("<think>"), chunk("the answer"), done(MODEL, "length")];
    assert_eq!(
        streamed(&events_after_each(MODEL, &records)[1]),
        (String::new(), "the answer".to_owned())
    );
    assert_eq!(
        blocks(&decode_ok(MODEL, Mode::Streaming, &records)),
        [("reasoning", "the answer".to_owned())]
    );

    let records = [
        chunk_for("qwen3:4b", "Calling."),
        record(
            "qwen3:4b",
            json!({"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "function": {"name": "lookup", "arguments": {}}}]}),
        ),
        done("qwen3:4b", "stop"),
    ];
    assert_eq!(
        streamed(&events_after_each("qwen3:4b", &records)[0]).0,
        "Calling."
    );
    let response = decode_ok("qwen3:4b", Mode::Streaming, &records);
    assert_eq!(blocks(&response), [("text", "Calling.".to_owned())]);
    assert_eq!(response.tool_calls().count(), 1);
}

#[test]
fn a_stream_rebuilds_the_unary_body() {
    let logprob = |token: &str| json!({"token": token, "logprob": -0.25});
    let mut first = think_chunk(MODEL, "Add ");
    first["logprobs"] = json!([logprob("Add")]);
    let mut second = think_chunk(MODEL, "them.");
    second["logprobs"] = json!([logprob("them")]);
    let call =
        |id: &str| json!({"id": id, "function": {"name": "add", "arguments": {"a": 2, "b": 3}}});
    let records = [
        first,
        second,
        record(
            MODEL,
            json!({"role": "assistant", "content": "", "tool_calls": [call("call_1")]}),
        ),
        record(
            MODEL,
            json!({"role": "assistant", "content": "Adding", "tool_calls": [call("call_2")]}),
        ),
        chunk(" now."),
        done(MODEL, "stop"),
    ];
    let mut expected = whole(
        MODEL,
        json!({"role": "assistant", "content": "Adding now.", "thinking": "Add them.", "tool_calls": [call("call_1"), call("call_2")]}),
        "stop",
    );
    expected["logprobs"] = json!([logprob("Add"), logprob("them")]);
    assert_eq!(rebuilt(&records), expected);
    assert_eq!(decode_ok(MODEL, Mode::Streaming, &records).raw, expected);
}

#[test]
fn a_failed_or_cut_stream_rebuilds_what_arrived() {
    let started = chunk("par");
    let failed = json!({"error": "model runner has unexpectedly stopped"});
    let mut expected = started.clone();
    expected["error"] = failed["error"].clone();
    assert_eq!(rebuilt(&[started.clone(), failed]), expected);
    assert_eq!(rebuilt(std::slice::from_ref(&started)), started);
    assert_eq!(rebuilt(&[]), Value::Null);
}

#[test]
fn usage_counts_that_overflow_fail_the_reply() {
    let mut last = done(MODEL, "stop");
    last["prompt_eval_count"] = json!(u64::MAX);
    let failed = decode(MODEL, Mode::Streaming, &[last]).map(|r| r.usage);
    assert!(
        failed
            .as_ref()
            .is_err_and(|e| e.to_string().contains("overflow")),
        "{failed:?}"
    );
}
