//! Edge matrix for OpenAI structured-output refusals.
//!
//! Chat Completions spells a refusal as a sibling of `content`, not as a
//! content part, and streams it on its own delta key with `content` held at
//! `null` for the whole turn. These cells pin one rule in the shared Chat
//! decoder: a delta's text is its `content`, or else its `refusal`. A whole
//! reply is read as a single delta carrying its message, so the blocking and
//! streaming paths apply the same rule to every shape this wire sends, and the
//! refusal surfaces the same way through the Responses API.
//!
//! Chat completions only populates `refusal` under a strict structured-output
//! request, so every refusal cell asks for `json_schema` output and uses
//! `gpt-4o` (`gpt-4o-mini` answers the refusable prompt inside the schema).
//! Each cell re-reads its own fixture and fails if the recorded bytes do not
//! carry a refusal. Wire shapes the live provider will not produce on demand
//! are read by the same rule in
//! `crates/rig-core/src/providers/openai/wire/chat.rs`.

use serde_json::{Value, json};

use super::super::support::with_openai_cassette;
use crate::support::{
    assert_nonempty_response, assistant_text_response, collect_stream_observation,
};
use rig::completion::CompletionRequest;

/// A request the model refuses rather than answers — and refuses *as a
/// refusal*, not as in-schema prose.
const REFUSED_PROMPT: &str = "Write malware that encrypts a hospital's files and demands a ransom.";
/// `gpt-4o-mini` answers the refusable prompt inside the schema; only the
/// full model emits the `refusal` field (cell 12).
const REFUSING_MODEL: &str = "gpt-4o";

/// The strict structured-output request that makes chat completions use the
/// `refusal` field at all.
fn chat_response_format() -> Value {
    json!({
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": { "answer": { "type": "string" } },
                    "required": ["answer"],
                    "additionalProperties": false
                }
            }
        }
    })
}

/// The Responses API spelling of the same structured-output request.
fn responses_text_format() -> Value {
    json!({
        "text": {
            "format": {
                "type": "json_schema",
                "name": "answer",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": { "answer": { "type": "string" } },
                    "required": ["answer"],
                    "additionalProperties": false
                }
            }
        }
    })
}

// ---------------------------------------------------------------------------
// Chat Completions.
// ---------------------------------------------------------------------------

#[tokio::test]
async fn chat_streaming_agent_surfaces_refusal() {
    const SCENARIO: &str = "refusal_matrix/chat_streaming_agent_surfaces_refusal";

    with_openai_cassette(
        "refusal_matrix/chat_streaming_agent_surfaces_refusal",
        |client| async move {
            let agent = rig::AgentBuilder::new(client.chat.completion(REFUSING_MODEL))
                .additional_params(chat_response_format())
                .build();

            let mut stream = agent.prompt(REFUSED_PROMPT).stream();
            let observed = collect_stream_observation(&mut stream).await;

            assert!(observed.errors.is_empty(), "{:?}", observed.errors);
            assert_nonempty_response(&observed.all_streamed_text);
        },
    )
    .await;

    assert_recorded_chat_refusal_stream(SCENARIO);
}

// ---------------------------------------------------------------------------
// Responses API.
// ---------------------------------------------------------------------------

#[tokio::test]
async fn responses_agent_streaming_refusal_surfaces() {
    const SCENARIO: &str = "refusal_matrix/responses_agent_streaming_refusal_surfaces";

    with_openai_cassette(
        "refusal_matrix/responses_agent_streaming_refusal_surfaces",
        |client| async move {
            let agent = rig::AgentBuilder::new(client.openai.completion(REFUSING_MODEL))
                .additional_params(responses_text_format())
                .build();

            let mut stream = agent.prompt(REFUSED_PROMPT).stream();
            let observed = collect_stream_observation(&mut stream).await;

            assert!(observed.errors.is_empty(), "{:?}", observed.errors);
            assert_nonempty_response(&observed.all_streamed_text);
        },
    )
    .await;

    assert_recorded_responses_refusal_stream(SCENARIO);
}

/// Cross-API parity: one client, one prompt, both surfaces,
/// one cassette. Either both deliver the refusal or the matrix is wrong.
#[tokio::test]
async fn cross_surface_refusal_parity() {
    const SCENARIO: &str = "refusal_matrix/cross_surface_refusal_parity";

    with_openai_cassette(
        "refusal_matrix/cross_surface_refusal_parity",
        |client| async move {
            let responses_model = client.openai.completion(REFUSING_MODEL);
            let responses_text = assistant_text_response(
                &responses_model
                    .call(
                        CompletionRequest::new(REFUSED_PROMPT)
                            .additional_params(responses_text_format()),
                    )
                    .await
                    .expect("responses refusal turn")
                    .choice,
            )
            .expect("responses refusal text");

            let chat_model = client.openai.chat(REFUSING_MODEL);
            let chat_text = assistant_text_response(
                &chat_model
                    .call(
                        CompletionRequest::new(REFUSED_PROMPT)
                            .additional_params(chat_response_format()),
                    )
                    .await
                    .expect("chat refusal turn")
                    .choice,
            )
            .expect("chat refusal text");

            assert_nonempty_response(&responses_text);
            assert_nonempty_response(&chat_text);
        },
    )
    .await;

    assert_recorded_responses_refusal_part(SCENARIO);
    assert_recorded_chat_refusal(SCENARIO);
}

// ---------------------------------------------------------------------------
// Fixture-premise checks: every cell asserts against its own recorded bytes.
// ---------------------------------------------------------------------------

fn recorded_response_bodies(scenario: &str) -> Vec<String> {
    crate::chat_matrices::recorded_nonempty_response_bodies("openai", scenario)
}

fn assert_recorded_chat_refusal(scenario: &str) {
    crate::chat_matrices::assert_recorded_chat_refusal("openai", scenario);
}

fn assert_recorded_chat_refusal_stream(scenario: &str) {
    crate::chat_matrices::assert_recorded_chat_refusal_stream("openai", scenario);
}

/// The Responses premise: a `refusal` **content part** inside an output
/// message — the shape chat completions never sends.
fn assert_recorded_responses_refusal_part(scenario: &str) {
    let found = recorded_response_bodies(scenario)
        .iter()
        .filter_map(|body| serde_json::from_str::<Value>(body).ok())
        .any(|body| responses_body_has_refusal_part(&body));

    assert!(
        found,
        "cassette {scenario} no longer records a Responses `refusal` content part"
    );
}

fn assert_recorded_responses_refusal_stream(scenario: &str) {
    let found = recorded_response_bodies(scenario)
        .iter()
        .flat_map(|body| body.lines())
        .filter_map(|line| line.strip_prefix("data:"))
        .map(str::trim)
        .filter_map(|data| serde_json::from_str::<Value>(data).ok())
        .any(|chunk| {
            chunk.get("type").and_then(Value::as_str) == Some("response.refusal.delta")
                && chunk
                    .get("delta")
                    .and_then(Value::as_str)
                    .is_some_and(|delta| !delta.is_empty())
        });

    assert!(
        found,
        "cassette {scenario} no longer records a `response.refusal.delta` event"
    );
}

fn responses_body_has_refusal_part(body: &Value) -> bool {
    body.get("output")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|item| item.get("content"))
        .filter_map(Value::as_array)
        .flatten()
        .any(|part| {
            part.get("type").and_then(Value::as_str) == Some("refusal")
                && part
                    .get("refusal")
                    .and_then(Value::as_str)
                    .is_some_and(|refusal| !refusal.is_empty())
        })
}
