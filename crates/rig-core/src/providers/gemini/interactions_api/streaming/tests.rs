use serde_json::json;

use super::super::tests::{
    completed_with, config, delta, frame, input_of, start, stop, tool, wire as wire_for,
};
use super::super::{InteractionResume, Interactions};
use super::*;
use crate::completion::{CompletionRequest, CompletionResponse};
use crate::message::{AssistantContent, Message};
use crate::streaming::{Item, StreamEvent};
use crate::test_utils::history::{assert_every_variant, assert_restated_agrees, decode};
use crate::wire::Mode;

fn wire() -> Interactions {
    wire_for("gemini-2.5-pro")
}

fn whole(steps: Vec<Value>) -> WireFrame {
    frame(json!({"id": "int_1", "status": "completed", "steps": steps}))
}

fn completed() -> WireFrame {
    completed_with(json!({"id": "int_1", "status": "completed"}))
}

fn replayed(response: &CompletionResponse) -> Vec<Value> {
    let turn = response.message().expect("a turn");
    let tools = match &turn {
        Message::Assistant(t) => t
            .tool_calls()
            .map(|c| tool(c.function.name.as_str()).into())
            .collect(),
        _ => Vec::new(),
    };
    let mut request = CompletionRequest::from(vec![Message::user("hello"), turn]);
    request.tools = tools;
    let mut steps = input_of(&wire(), request);
    steps.remove(0);
    steps.retain(|step| step["type"] != "function_result");
    steps
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ContentKind {
    Text,
    Image,
    Other,
}

fn content_kind(content: &Value) -> ContentKind {
    match content.get("type").and_then(Value::as_str) {
        Some("text") => ContentKind::Text,
        Some("image") => ContentKind::Image,
        _ => ContentKind::Other,
    }
}

#[cfg(not(target_family = "wasm"))]
fn sse_bytes(frames: &[&str]) -> bytes::Bytes {
    bytes::Bytes::from(
        frames
            .iter()
            .map(|e| format!("data: {e}\n\n"))
            .collect::<String>(),
    )
}

#[cfg(not(target_family = "wasm"))]
async fn drive_frames(
    frames: &[&str],
) -> (
    Vec<Result<Item<StreamEvent>, ProviderError>>,
    Result<CompletionResponse, ProviderError>,
) {
    use futures::StreamExt;

    let model = crate::driver::Model::new(
        wire(),
        crate::test_utils::MockStreamingClient {
            sse_bytes: sse_bytes(frames),
        },
    );
    let mut stream = model
        .stream(CompletionRequest::new("hello"))
        .expect("stream should open");
    let mut items = Vec::new();
    while let Some(item) = stream.next().await {
        items.push(item);
    }
    (items, stream.finish().await)
}

#[cfg(not(target_family = "wasm"))]
fn texts_of(items: &[Result<Item<StreamEvent>, ProviderError>]) -> Vec<&str> {
    items
        .iter()
        .filter_map(|item| match item {
            Ok(Item::Event(StreamEvent::Text { text, .. })) => Some(text.as_str()),
            _ => None,
        })
        .collect()
}

#[cfg(not(target_family = "wasm"))]
#[tokio::test]
async fn provider_error_event_ends_the_stream_without_draining_later_frames() {
    let (items, outcome) = drive_frames(&[
        r#"{"event_type":"step.delta","index":0,"delta":{"type":"text","text":"hi"}}"#,
        r#"{"event_type":"error","error":{"code":"internal","message":"boom"}}"#,
        r#"{"event_type":"step.delta","index":0,"delta":{"type":"text","text":"dead"}}"#,
        r#"{"event_type":"something.future","payload":{"x":1}}"#,
        r#"{"event_type":"interaction.completed","interaction":{"id":"int_1","status":"completed"}}"#,
    ])
    .await;
    let error_position = items
        .iter()
        .position(Result::is_err)
        .expect("provider error reaches consumer");
    assert_eq!(error_position, items.len() - 1, "got {items:?}");
    assert_eq!(texts_of(&items), ["hi"]);
    assert!(outcome.is_err());
}

#[cfg(not(target_family = "wasm"))]
#[tokio::test]
async fn resume_points_yield_cursors() -> anyhow::Result<()> {
    use futures::StreamExt;

    let (items, outcome) = drive_frames(&[
        r#"{"event_type":"interaction.created","interaction":{"id":"int_1","agent":"deep-research-preview-04-2026","status":"in_progress"}}"#,
        r#"{"event_type":"step.start","index":0,"step":{"type":"model_output"}}"#,
        r#"{"event_type":"step.delta","event_id":"e2","index":0,"delta":{"type":"text","text":"hi"}}"#,
        r#"{"event_type":"step.stop","index":0}"#,
        r#"{"event_type":"interaction.completed","interaction":{"id":"int_1","status":"completed"}}"#,
    ])
    .await;
    let cursors: Vec<_> = items
        .iter()
        .filter_map(|i| i.as_ref().ok().and_then(StreamCursor::of))
        .collect();
    let cursor = |event_id: Option<&str>| StreamCursor {
        interaction_id: Some("int_1".to_owned()),
        event_id: event_id.map(str::to_owned),
    };
    anyhow::ensure!(cursors == [cursor(None), cursor(Some("e2"))], "{cursors:?}");
    let other = Item::<StreamEvent>::Unknown(crate::streaming::UnknownPayload::new(
        json!({"type": "other", "event_id": "e9"}),
    ));
    anyhow::ensure!(
        StreamCursor::of(&other).is_none(),
        "only a cursor reads as one"
    );
    anyhow::ensure!(texts_of(&items) == ["hi"]);
    anyhow::ensure!(outcome.is_ok(), "{outcome:?}");

    let resumed = crate::driver::Model::new(
        InteractionResume::new(config(), "int_1").after_event("e2"),
        crate::test_utils::MockStreamingClient {
            sse_bytes: sse_bytes(&[
                r#"{"event_type":"step.delta","event_id":"e5","index":1,"delta":{"type":"text","text":" again"}}"#,
                r#"{"event_type":"step.stop","index":1}"#,
                r#"{"event_type":"interaction.completed","interaction":{"id":"int_1","status":"completed"}}"#,
            ]),
        },
    );
    let mut stream = resumed.stream(CompletionRequest::new("hello"))?;
    let mut cursors = Vec::new();
    while let Some(item) = stream.next().await {
        cursors.extend(StreamCursor::of(&item?));
    }
    anyhow::ensure!(cursors == [cursor(Some("e5"))], "{cursors:?}");
    let response = stream.finish().await?;
    let text: String = response
        .choice
        .iter()
        .filter_map(|c| match c {
            AssistantContent::Text(t) => Some(t.text.as_str()),
            _ => None,
        })
        .collect();
    anyhow::ensure!(text == " again", "the open step continues: {text:?}");
    Ok(())
}

#[cfg(not(target_family = "wasm"))]
#[tokio::test]
async fn an_in_band_error_with_a_status_code_is_classified_like_the_rest_stream()
-> anyhow::Result<()> {
    for code in [429_u16, 503] {
        let frame = json!({
            "event_type": "error",
            "error": { "code": code, "message": "The model is overloaded.", "status": "UNAVAILABLE" }
        })
        .to_string();
        let (items, _) = drive_frames(&[frame.as_str()]).await;
        let errors: Vec<_> = items.into_iter().filter_map(Result::err).collect();
        anyhow::ensure!(errors.len() == 1, "one terminal failure: {errors:?}");
        anyhow::ensure!(
            errors.first().is_some_and(ProviderError::is_retryable),
            "code {code} must be retryable: {errors:?}"
        );
    }
    Ok(())
}

#[test]
fn a_whole_interaction_and_its_stream_agree() {
    let thought = json!({"type": "thought", "signature": "sig", "summary": [{"type": "text", "text": "plan"}]});
    let search = json!({"type": "google_search_call", "id": "call_1", "signature": "s", "arguments": {"queries": ["euro 2024"]}, "search_type": "web_search"});
    let output = json!({"type": "model_output", "content": [{"type": "text", "text": "Spain won.", "annotations": [{"start_index": 0, "end_index": 5, "source": "https://example.com"}]}]});
    assert_restated_agrees(
        &wire(),
        [whole(vec![thought, search.clone(), output])],
        [
            start(0, json!({"type": "thought"})),
            delta(
                0,
                json!({"type": "thought_summary", "content": {"type": "text", "text": "plan"}}),
            ),
            delta(0, json!({"type": "thought_signature", "signature": "sig"})),
            stop(0),
            start(
                1,
                json!({"type": "google_search_call", "id": "call_1", "signature": ""}),
            ),
            delta(1, search),
            stop(1),
            start(2, json!({"type": "model_output"})),
            delta(
                2,
                json!({"type": "text", "text": "Spain", "annotations": [{"start_index": 0, "end_index": 5, "source": "https://example.com"}]}),
            ),
            delta(2, json!({"type": "text", "text": " won."})),
            stop(2),
            completed(),
        ],
    );
}

#[test]
fn a_delta_populates_a_missing_or_malformed_content_list() {
    let text = json!({"type": "text", "text": "answer"});
    for step in [
        json!({"type": "model_output", "id": "step"}),
        json!({"type": "model_output", "id": "step", "content": false}),
    ] {
        assert_restated_agrees(
            &wire(),
            [whole(vec![
                json!({"type": "model_output", "id": "step", "content": [text]}),
            ])],
            [start(0, step), delta(0, text.clone()), stop(0), completed()],
        );
    }
}

#[test]
fn a_thought_start_with_its_summary_agrees_with_the_whole() {
    let thought = json!({"type": "thought", "signature": "sig", "summary": [{"type": "text", "text": "plan"}]});
    assert_restated_agrees(
        &wire(),
        [whole(vec![thought.clone()])],
        [start(0, thought), stop(0), completed()],
    );
}

#[test]
fn every_content_kind_decodes() {
    #[deny(clippy::wildcard_enum_match_arm)]
    fn variant_index(kind: ContentKind) -> usize {
        match kind {
            ContentKind::Text => 0,
            ContentKind::Image => 1,
            ContentKind::Other => 2,
        }
    }
    let samples = [
        json!({"type": "text", "text": "hello"}),
        json!({"type": "image", "uri": "https://example.com/a.png", "mime_type": "image/png"}),
        json!({"type": "image", "mime_type": "image/png"}),
        json!({"type": "audio", "data": "YQ==", "mime_type": "audio/wav"}),
        json!({"type": "video", "uri": "https://example.com/a.mp4"}),
        json!({"type": "document", "data": "YQ==", "mime_type": "application/pdf"}),
        json!({"type": "x_rig_invented"}),
    ];
    assert_every_variant(&samples, |item| variant_index(content_kind(item)), 3);
    for item in &samples {
        let step = json!({"type": "model_output", "content": [item]});
        let response =
            decode(&wire(), Mode::Unary, [whole(vec![step.clone()])]).expect("sample decodes");
        let block = response.choice.first();
        let expected = match (content_kind(item), item.get("uri").or(item.get("data"))) {
            (ContentKind::Text, _) => matches!(block, Some(AssistantContent::Text(_))),
            (ContentKind::Image, Some(_)) => matches!(block, Some(AssistantContent::Image(_))),
            (ContentKind::Image, None) | (ContentKind::Other, _) => {
                matches!(block, Some(AssistantContent::Opaque(o)) if o.replay && o.item == step)
            }
        };
        assert!(expected, "{item} decoded to {block:?}");
        assert_eq!(replayed(&response), [step]);
    }
}

#[test]
fn a_tagged_frame_never_passes_for_a_whole_interaction() {
    let raw = r#"{"event_type":"step.stop","status":"completed"}"#;
    let event = InteractionsDecoder::default().classify(WireFrame::Text(raw.to_owned()));
    assert!(matches!(
        event,
        WireEvent::Known(InteractionsEvent(ref value)) if value.str("event_type") == Some("step.stop")
    ));
    assert!(
        decode(
            &wire(),
            Mode::Streaming,
            [frame(
                json!({"event_type": "step.stop", "status": "completed"})
            )]
        )
        .is_err()
    );
}

#[test]
fn classify_covers_corrupt_unknown_and_non_object_frames() {
    let classify =
        |raw: &str| InteractionsDecoder::default().classify(WireFrame::Text(raw.to_owned()));
    assert!(matches!(
        classify(r#"{"event_type":"something.future","x":1}"#),
        WireEvent::Unknown { ref event_type, .. } if event_type == "something.future"
    ));
    for non_object in ["null", "[]", "42", r#""[DONE]""#] {
        assert!(
            matches!(classify(non_object), WireEvent::Unknown { .. }),
            "non-object {non_object} must be Unknown"
        );
    }
    for non_string in [
        r#"{"event_type":null}"#,
        r#"{"event_type":42,"status":"completed"}"#,
    ] {
        assert!(
            matches!(
                classify(non_string),
                WireEvent::Corrupt(ref err) if err.to_string().contains("`event_type` is not a string")
            ),
            "non-string {non_string} must say event_type is not a string"
        );
    }
    assert!(matches!(
        classify(r#"{"other":1}"#),
        WireEvent::Corrupt(ref err) if err.to_string().contains("the payload names no `event_type`")
    ));
    for corrupt in [
        r#"{"event_type":"step.stop","event_type":"ping"}"#,
        r#"{"event_type":"step.delta","note":"\ud800"}"#,
        r#"{"event_type":"something.future","note":"\ud800"}"#,
        "{bad",
    ] {
        assert!(
            matches!(classify(corrupt), WireEvent::Corrupt(_)),
            "corrupt {corrupt} must be Corrupt"
        );
    }
}

#[test]
fn annotations_cite_their_text_item_in_both_modes() {
    let text = "Spain won 2\u{2013}1 in Berlin.";
    let at = |part: &str| text.find(part).expect("the text holds it");
    let annotation = |part: &str, fields: Value| {
        let mut a = json!({"start_index": at(part), "end_index": at(part) + part.len()});
        if let (Some(map), Value::Object(fields)) = (a.as_object_mut(), fields) {
            map.extend(fields);
        }
        a
    };
    let annotations = json!([
        annotation(
            "in Berlin.",
            json!({"type": "url_citation", "url": "https://example.com", "title": "example.com"})
        ),
        annotation(
            "Spain won",
            json!({"type": "file_citation", "document_uri": "files/report", "file_name": "report.pdf", "page_number": 3})
        ),
        annotation(
            "Berlin",
            json!({"type": "place_citation", "place_id": "places/berlin", "name": "Berlin"})
        ),
        annotation("Spain", json!({"type": "word_info"})),
    ]);
    let output = json!({"type": "model_output", "content": [{"type": "text", "text": text, "annotations": annotations}]});
    let streamed = [
        start(0, json!({"type": "model_output"})),
        delta(0, json!({"type": "text", "text": &text[..at("1 in")]})),
        delta(0, json!({"type": "text", "text": &text[at("1 in")..]})),
        delta(
            0,
            json!({"type": "text_annotation_delta", "annotations": annotations}),
        ),
        stop(0),
        completed(),
    ];
    assert_restated_agrees(&wire(), [whole(vec![output.clone()])], streamed.clone());
    let response = decode(&wire(), Mode::Streaming, streamed).expect("the stream decodes");
    let [AssistantContent::Text(block)] = response.choice.as_slice() else {
        panic!("one text block: {:?}", response.choice);
    };
    let cited: Vec<_> = block
        .citations()
        .iter()
        .map(|c| (block.cited(c), c.sources.clone()))
        .collect();
    assert_eq!(
        cited,
        [
            (
                Some("in Berlin."),
                vec![
                    Source::new(SourceLocation::Url {
                        url: "https://example.com".to_owned()
                    })
                    .title("example.com")
                ]
            ),
            (
                Some("Spain won"),
                vec![
                    Source::new(SourceLocation::Document {
                        index: None,
                        id: Some("files/report".to_owned()),
                        within: Some(DocumentRange::Pages(3..4))
                    })
                    .title("report.pdf")
                ]
            ),
            (
                Some("Berlin"),
                vec![
                    Source::new(SourceLocation::Document {
                        index: None,
                        id: Some("places/berlin".to_owned()),
                        within: None
                    })
                    .title("Berlin")
                ]
            ),
        ]
    );
    assert_eq!(replayed(&response), [output]);
}

#[test]
fn a_call_reads_arguments_a_delta_sends_as_json_or_omits() {
    let frames = [
        start(
            0,
            json!({"type": "function_call", "id": "c1", "name": "add", "arguments": {}}),
        ),
        delta(0, json!({"type": "arguments_delta", "arguments": null})),
        delta(
            0,
            json!({"type": "arguments_delta", "arguments": {"x": 17}}),
        ),
        stop(0),
        completed(),
    ];
    let response = decode(&wire(), Mode::Streaming, frames).expect("the stream decodes");
    let args: Vec<_> = response
        .tool_calls()
        .map(|c| Value::Object(c.function.arguments.clone()))
        .collect();
    assert_eq!(args, [json!({"x": 17})]);
}

#[test]
fn usage_counts_that_overflow_are_an_error() {
    for usage in [
        json!({"total_input_tokens": u64::MAX, "total_tool_use_tokens": 1}),
        json!({"total_output_tokens": u64::MAX, "total_thought_tokens": 1}),
        json!({"total_input_tokens": u64::MAX, "total_output_tokens": 1}),
    ] {
        let failed = usage_of(&usage);
        assert!(
            failed
                .as_ref()
                .is_err_and(|e| e.to_string().contains("overflow")),
            "{failed:?}"
        );
    }
    assert_eq!(
        usage_of(&json!({"total_input_tokens": 2, "total_output_tokens": 3}))
            .map(|u| u.total_tokens)
            .ok(),
        Some(Some(5))
    );
}
