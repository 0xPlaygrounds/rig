//! The history conformance suite for the Vertex AI `GenerateContent` wire.
//! Replies are SDK messages read from the REST JSON Vertex AI sends; the
//! request body is the SDK request's JSON, whose `model` names the model.

#![allow(clippy::expect_used)]

use google_cloud_aiplatform_v1::model::GenerateContentResponse;
use rig_core::completion::CompletionRequest;
use rig_core::error::EncodeError;
use rig_core::message::{AssistantContent, AssistantMessage};
use rig_core::providers::gemini::streaming::GenerateContentChunk;
use rig_core::wire::{Mode, Wire};
use rig_history_conformance::{Ablation, CallShape, Ending, HistoryFixture, Rng, Shape, replies};
use rig_vertexai::completion::{GenerateContent, rest_chunk};
use serde_json::{Value, json};

struct VertexHistory;

const MODEL: &str = "gemini-3-flash-preview";

/// A reply holding `parts`, ending on `finish`.
fn reply_document(parts: Value, finish: &str) -> Value {
    json!({
        "candidates": [{
            "content": { "role": "model", "parts": parts },
            "finishReason": finish,
            "index": 0,
        }],
        "usageMetadata": { "promptTokenCount": 7, "candidatesTokenCount": 5, "totalTokenCount": 12 },
        "modelVersion": MODEL,
        "responseId": "resp_1",
    })
}

/// `document` as the transport hands it over: read into the SDK's reply,
/// then transcoded back to its REST chunk.
fn frame(document: Value) -> GenerateContentChunk {
    let response: GenerateContentResponse =
        serde_json::from_value(document).expect("the document is a GenerateContentResponse");
    rest_chunk(&response).expect("the reply transcodes")
}

fn parts(shape: Shape) -> Value {
    match shape {
        Shape::Rich => json!([
            { "text": "plan the lookup", "thought": true, "thoughtSignature": "c2lnLXRob3VnaHQ=" },
            { "text": "looking it up" },
            { "inlineData": { "mimeType": "image/png", "data": "aW1hZ2U=" } },
            { "executableCode": { "language": "PYTHON", "code": "print(1)" } },
            {
                "functionCall": { "name": "lookup", "args": { "q": "rig" }, "id": "call_1" },
                "thoughtSignature": "c2lnLWNhbGw="
            },
        ]),
        Shape::Interleaved => json!([
            { "text": "first", "thought": true },
            { "text": "between" },
            { "text": "second", "thought": true, "thoughtSignature": "c2lnLXNlY29uZA==" },
            { "functionCall": { "name": "lookup", "args": { "q": "rig" }, "id": "call_1" } },
        ]),
        // The SDK keeps the fields it does not model, so both survive.
        Shape::Unknown => json!([
            { "text": "noted", "x_rig_field": true },
            { "x_rig_invented": { "id": "x_1" } },
        ]),
    }
}

impl HistoryFixture for VertexHistory {
    type Wire = GenerateContent;

    fn wire(&self, model: &str) -> GenerateContent {
        GenerateContent::new(model)
    }

    fn raw_tool(&self, tool: &rig_core::completion::ToolDefinition) -> Option<Value> {
        Some(serde_json::json!({"functionDeclarations": [{
            "name": tool.name.as_str(), "description": tool.description,
            "parametersJsonSchema": tool.parameters,
        }]}))
    }

    fn reply_spec(&self, rng: &mut Rng) -> Option<replies::Spec> {
        Some(replies::gemini_spec(rng, true))
    }

    fn reply_frames(&self, spec: &replies::Spec) -> Option<replies::Frames<GenerateContentChunk>> {
        let (whole, streamed) = replies::gemini_build(MODEL, spec, false);
        Some(replies::Frames {
            whole: whole.into_iter().map(frame).collect(),
            streamed: streamed.into_iter().map(frame).collect(),
        })
    }

    fn model(&self) -> &'static str {
        MODEL
    }

    fn other_model(&self) -> &'static str {
        "gemini-2.5-flash"
    }

    fn body(
        &self,
        wire: &GenerateContent,
        request: CompletionRequest,
        mode: Mode,
    ) -> Result<Value, EncodeError> {
        Ok(serde_json::to_value(wire.encode(request, mode)?)?)
    }

    fn reply(&self, shape: Shape, mode: Mode) -> Option<Vec<GenerateContentChunk>> {
        let raw_parts = parts(shape);
        if matches!(mode, Mode::Unary) {
            return Some(vec![frame(reply_document(raw_parts, "STOP"))]);
        }
        let arr = raw_parts.as_array()?;
        let mut chunks: Vec<GenerateContentChunk> = arr
            .iter()
            .map(|part| {
                frame(json!({
                    "candidates": [{
                        "content": { "role": "model", "parts": [part] },
                        "index": 0,
                    }],
                    "modelVersion": MODEL,
                    "responseId": "resp_1",
                }))
            })
            .collect();
        chunks.push(frame(reply_document(json!([]), "STOP")));
        Some(chunks)
    }

    /// `args` is a `google.protobuf.Struct`: only an object, or no
    /// arguments at all, can arrive.
    fn call_reply(&self, arguments: &str, _mode: Mode) -> Option<Vec<GenerateContentChunk>> {
        let call = match serde_json::from_str::<Value>(arguments).ok()? {
            Value::Null => json!({ "name": "lookup" }),
            args @ Value::Object(_) => json!({ "name": "lookup", "args": args }),
            _ => return None,
        };
        Some(vec![frame(reply_document(
            json!([{ "functionCall": call }]),
            "STOP",
        ))])
    }

    /// Every finish reason Vertex AI documents, and one it does not.
    /// `FINISH_REASON_UNSPECIFIED` is the proto default, which the SDK
    /// leaves out, so on this wire it reads as no finish at all.
    fn finishes(&self) -> Vec<(&'static str, Vec<GenerateContentChunk>, Ending)> {
        let reply = |finish: &str| {
            vec![frame(reply_document(
                json!([{ "text": "partial" }]),
                finish,
            ))]
        };
        let success = ["STOP", "MAX_TOKENS"];
        let failure = [
            "SAFETY",
            "RECITATION",
            "OTHER",
            "BLOCKLIST",
            "PROHIBITED_CONTENT",
            "SPII",
            "MALFORMED_FUNCTION_CALL",
            "MODEL_ARMOR",
            "IMAGE_SAFETY",
            "IMAGE_PROHIBITED_CONTENT",
            "IMAGE_RECITATION",
            "IMAGE_OTHER",
            "UNEXPECTED_TOOL_CALL",
            "NO_IMAGE",
            "A_REASON_FROM_TOMORROW",
        ];
        success
            .into_iter()
            .map(|finish| (finish, reply(finish), Ending::Success))
            .chain(
                failure
                    .into_iter()
                    .map(|finish| (finish, reply(finish), Ending::Failure)),
            )
            .collect()
    }

    fn ablation(&self) -> Option<Ablation<GenerateContentChunk>> {
        Some(Ablation {
            document: reply_document(parts(Shape::Rich), "STOP"),
            required: &[
                "/candidates",
                "/candidates/0/content",
                "/candidates/0/content/parts",
                "/candidates/0/finishReason",
            ],
            frames: |mut document| {
                fitted(&mut document, &reply_document(parts(Shape::Rich), "STOP"));
                vec![frame(document)]
            },
        })
    }

    /// A part is its own whole reply.
    fn decode_item(&self, block: &AssistantContent) -> Option<AssistantContent> {
        let part = block.native_item()?.clone();
        let response = rig_core::test_utils::history::decode(
            &self.wire(MODEL),
            Mode::Unary,
            [frame(reply_document(json!([part]), "STOP"))],
        )
        .ok()?;
        response.choice.into_iter().next()
    }

    /// The one reply lists both calls, in either mode.
    fn calls_reply(&self, shape: CallShape, _mode: Mode) -> Option<Vec<GenerateContentChunk>> {
        (shape == CallShape::WholeList).then(|| {
            vec![frame(reply_document(
                json!([
                    { "functionCall": { "name": "weather", "args": { "city": "Paris" }, "id": "a1" } },
                    { "functionCall": { "name": "weather", "args": { "city": "Rome" }, "id": "b2" } },
                ]),
                "STOP",
            ))]
        })
    }

    fn empty_reply(&self, _mode: Mode) -> Option<Vec<GenerateContentChunk>> {
        Some(vec![frame(reply_document(json!([]), "STOP"))])
    }

    fn finish_reason_pointer(&self) -> Option<&'static str> {
        Some("/candidates/0/finishReason")
    }

    /// Each provider part as the SDK sends it: its JSON read into the SDK's
    /// `Part`, which spells enums by number.
    fn replayed(&self, turn: &AssistantMessage) -> Vec<Value> {
        let sdk = |item: &Value| {
            serde_json::from_value::<google_cloud_aiplatform_v1::model::Part>(item.clone())
                .ok()
                .and_then(|part| serde_json::to_value(part).ok())
        };
        turn.content
            .iter()
            .filter_map(|block| match block {
                AssistantContent::Opaque(opaque) if opaque.replay => sdk(&opaque.item),
                AssistantContent::Opaque(_) => None,
                block => block.native_item().and_then(sdk),
            })
            .collect()
    }
}

/// `value` with each field and element whose JSON type differs from the
/// same one in `typed` left out. A reply frame is a typed message, so a
/// field of another type never arrives; it arrives unset.
fn fitted(value: &mut Value, typed: &Value) {
    let fits = |value: &mut Value, typed: Option<&Value>| match typed {
        Some(typed) if std::mem::discriminant(value) != std::mem::discriminant(typed) => false,
        Some(typed) => {
            fitted(value, typed);
            true
        }
        None => true,
    };
    match (value, typed) {
        (Value::Object(fields), Value::Object(types)) => {
            fields.retain(|key, field| fits(field, types.get(key)));
        }
        (Value::Array(values), Value::Array(types)) => {
            let mut types = types.iter();
            values.retain_mut(|value| fits(value, types.next()));
        }
        _ => {}
    }
}

rig_history_conformance::history_conformance_suite! {
    wire: "vertexai",
    fixture: VertexHistory,
}
