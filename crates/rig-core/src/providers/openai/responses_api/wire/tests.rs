//! The Responses wire, driven from recorded bytes.
//!
//! The bodies are read out of the cassettes rather than copied into this
//! file, so a recorded turn and the assertion about it cannot drift. The
//! cassettes are read-only here.

use super::*;
use crate::completion::CompletionRequest;
use crate::message::{self, Message};
use crate::providers::chatgpt::DIALECT as CHATGPT;
use crate::providers::xai::DIALECT as XAI;
use crate::test_utils::json_body;
use crate::test_utils::{MockStreamingClient, RecordingHttpClient};
use crate::wire::Mode;
use bytes::Bytes;
use futures::StreamExt;

// ── the cassettes, as bytes ─────────────────────────────────────────────

/// One recorded interaction's reply body, read out of a cassette.
///
/// The format is one or more `when:`/`then:` documents; the reply body is
/// either a single-quoted scalar (a JSON body, with `''` for a quote) or a
/// `|+` literal block (an SSE body). Parsed here rather than with a YAML
/// dependency, and never written.
fn cassette_body(path: &str) -> String {
    let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../rig-cassette/fixtures/cassettes")
        .join(path);
    let text = std::fs::read_to_string(&file)
        .unwrap_or_else(|error| panic!("{} should be readable: {error}", file.display()));
    let reply = text
        .split_once("\nthen:")
        .unwrap_or_else(|| panic!("{} should record a reply", file.display()))
        .1;
    let body = reply
        .split_once("  body: ")
        .unwrap_or_else(|| panic!("{} should record a reply body", file.display()))
        .1;
    match body.strip_prefix("|+\n") {
        // A literal block: four-space-indented lines up to the first line
        // that is neither blank nor indented.
        Some(block) => {
            let mut out = String::new();
            for line in block.lines() {
                match line.strip_prefix("    ") {
                    Some(line) => out.push_str(line),
                    None if line.trim().is_empty() => {}
                    None => break,
                }
                out.push('\n');
            }
            out
        }
        // A single-quoted scalar on one line.
        None => body
            .lines()
            .next()
            .unwrap_or_default()
            .trim()
            .trim_start_matches('\'')
            .trim_end_matches('\'')
            .replace("''", "'"),
    }
}

/// The unary body of the turn a recorded SSE body streams: the response
/// object the provider itself restates on `response.completed`, which is
/// byte-for-byte the shape its unary endpoint answers with.
fn terminal_response_body(sse: &str) -> String {
    let event = sse
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter_map(|data| serde_json::from_str::<serde_json::Value>(data).ok())
        .find(|event| {
            matches!(
                event.get("type").and_then(serde_json::Value::as_str),
                Some("response.completed") | Some("response.incomplete")
            )
        })
        .expect("the recorded stream ends with a terminal response event");
    event
        .get("response")
        .expect("a terminal event carries its response object")
        .to_string()
}

fn prompt() -> CompletionRequest {
    CompletionRequest::new("say hi")
}

/// Fold a recorded unary body through the wire, as `Model::call`
/// does.
async fn folded_unary(wire: Responses, body: &str) -> completion::CompletionResponse {
    crate::driver::Model::new(wire, RecordingHttpClient::new(Bytes::from(body.to_owned())))
        .call(prompt())
        .await
        .expect("the recorded body folds")
}

/// Fold a recorded SSE body through the wire, as `Model::stream`
/// does, draining every event first.
async fn folded_stream(wire: Responses, body: &str) -> completion::CompletionResponse {
    let bound = crate::driver::Model::new(
        wire,
        MockStreamingClient {
            sse_bytes: Bytes::from(body.to_owned()),
        },
    );
    let mut response = bound.stream(prompt()).expect("the stream opens");
    while response.next().await.is_some() {}
    response
        .finish()
        .await
        .expect("the stream produced a terminal record")
}

fn openai() -> Responses {
    OpenAIConfig::new("test-key").responses("gpt-4o")
}

// ── the property the model exists for ───────────────────────────────────

/// A folded reasoning item records its encrypted content as its blob.
#[tokio::test]
async fn a_reasoning_item_records_its_encrypted_content_as_its_blob() {
    let body = serde_json::json!({
        "id": "resp_1", "object": "response", "created_at": 0, "status": "completed",
        "model": "gpt-4o",
        "output": [
            {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc"},
            {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
             "content": [{"type": "output_text", "text": "hi", "annotations": []}]}
        ],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}
    });
    let response = folded_unary(openai(), &body.to_string()).await;
    let blob = response.choice.iter().find_map(|block| match block {
        message::AssistantContent::Reasoning(reasoning) => reasoning.native.as_ref(),
        _ => None,
    });
    let blob = blob.and_then(message::Native::reasoning_blob);
    assert_eq!(
        blob.map(|blob| (blob.key, blob.value)),
        Some(("/encrypted_content", "enc"))
    );
}

/// The recorded stream of one turn and that same turn's unary body — the
/// response object its `response.completed` event restates — fold to one
/// answer.
#[tokio::test]
async fn a_unary_body_and_the_stream_of_the_same_turn_fold_alike() {
    let sse = cassette_body("openai/response_identity/responses_streaming_carries_identity.yaml");
    let unary = terminal_response_body(&sse);

    let buffered = folded_unary(openai(), &unary).await;
    let streamed = folded_stream(openai(), &sse).await;

    assert_eq!(buffered.choice, streamed.choice);
    assert_eq!(buffered.usage, streamed.usage);
    assert_eq!(buffered.finish_reason(), streamed.finish_reason());
    assert_eq!(buffered.model(), streamed.model());
    assert_eq!(buffered.response_id(), streamed.response_id());
    assert_eq!(
        text_of(&buffered),
        Some("stream identity probe".to_owned()),
        "the recorded turn's text must survive both paths"
    );
}

/// A recorded tool turn: the call the provider restates in its unary body is
/// the call its stream assembles from fragments.
#[tokio::test]
async fn a_unary_tool_turn_and_its_stream_fold_alike() {
    let sse = cassette_body("openai/streaming_grammar/tool_then_followup_text.yaml");
    let unary = terminal_response_body(&sse);

    let buffered = folded_unary(openai(), &unary).await;
    let streamed = folded_stream(openai(), &sse).await;

    assert_eq!(buffered.choice, streamed.choice);
    assert_eq!(buffered.usage, streamed.usage);
    assert_eq!(buffered.finish_reason(), streamed.finish_reason());
    assert!(
        buffered
            .choice
            .iter()
            .any(|content| matches!(content, message::AssistantContent::ToolCall(_))),
        "the recorded turn calls a tool: {:?}",
        buffered.choice
    );
}

/// ChatGPT answers a unary request with a replayed event stream, so the same
/// recorded bytes go through `call` and through `stream`; both fold to the
/// same turn.
#[tokio::test]
async fn a_chatgpt_replayed_body_folds_the_same_unary_and_streamed() {
    let sse = cassette_body("chatgpt/codex_tool_args/zero_argument_tool_call_nonstreaming.yaml");
    let wire = OpenAIConfig::with_key(&CHATGPT, "test-token").responses("gpt-5.4");

    let buffered = folded_unary(wire.clone(), &sse).await;
    let streamed = folded_stream(wire, &sse).await;

    assert_eq!(buffered.choice, streamed.choice);
    assert_eq!(buffered.usage, streamed.usage);
    assert_eq!(buffered.finish_reason(), streamed.finish_reason());
    assert_eq!(buffered.provider(), "chatgpt");
    assert!(
        buffered
            .choice
            .iter()
            .any(|content| matches!(content, message::AssistantContent::ToolCall(_))),
        "the recorded turn calls a tool: {:?}",
        buffered.choice
    );
}

fn text_of(response: &completion::CompletionResponse) -> Option<String> {
    response.choice.iter().find_map(|content| match content {
        message::AssistantContent::Text(text) => Some(text.text.clone()),
        _ => None,
    })
}

// ── what each dialect sends ─────────────────────────────────────────────

/// One request's body, for a turn other than the bare [`prompt`].
fn encoded_body_of(wire: &Responses, request: CompletionRequest, mode: Mode) -> serde_json::Value {
    let encoded = wire.encode(request, mode).expect("the request encodes");
    json_body(&encoded.request)
}

/// [`encoded_body_of`] for `request` prepared as the driver prepares it.
fn prepared_body_of(wire: &Responses, request: CompletionRequest) -> serde_json::Value {
    let request = <crate::operation::Completion as crate::wire::Operation>::prepare(
        request,
        &wire.describe(),
    )
    .expect("the request prepares");
    encoded_body_of(wire, request, Mode::Unary)
}

/// The bare [`prompt`] with a history of its own.
fn turn(chat_history: Vec<Message>) -> CompletionRequest {
    CompletionRequest {
        chat_history: chat_history.into_iter().map(Into::into).collect(),
        ..prompt()
    }
}

fn chatgpt() -> Responses {
    OpenAIConfig::with_key(&CHATGPT, "test-token").responses("gpt-5.4")
}

/// The gateway's own instructions lead, the caller's follow: a backend that
/// expects instructions of its own gets them ahead of the turn's preamble
/// rather than instead of it.
#[test]
fn the_chatgpt_dialect_merges_its_instructions_ahead_of_the_callers() {
    let body = encoded_body_of(
        &chatgpt(),
        turn(vec![
            Message::system("Respond tersely."),
            Message::user("say hi"),
        ]),
        Mode::Unary,
    );

    assert_eq!(
        body.get("instructions").and_then(serde_json::Value::as_str),
        Some("You are ChatGPT, a helpful AI assistant.\n\nRespond tersely.")
    );
}

/// ...and they are not stated twice when the caller's preamble already
/// carries them, which is what a replayed conversation's history looks like.
#[test]
fn the_chatgpt_dialect_does_not_repeat_instructions_the_caller_already_carries() {
    let carried = "You are ChatGPT, a helpful AI assistant.\n\nRespond tersely.";
    let body = encoded_body_of(
        &chatgpt(),
        turn(vec![Message::system(carried), Message::user("say hi")]),
        Mode::Unary,
    );

    assert_eq!(
        body.get("instructions").and_then(serde_json::Value::as_str),
        Some(carried)
    );
}

fn xai() -> Responses {
    OpenAIConfig::with_key(&XAI, "test-key").responses("grok-4")
}

/// xAI's endpoint lives under `/v1` and rejects top-level `instructions`, so
/// every system message — the leading run and the mid-conversation ones —
/// stays in `input` where it was, and the turn's documents follow the
/// preamble as the shared history conversion places them.
#[test]
fn the_xai_dialect_keeps_every_system_message_in_input() {
    let wire = xai();
    let encoded = wire
        .encode(prompt(), Mode::Unary)
        .expect("the request encodes");
    assert_eq!(encoded.request.uri(), "https://api.x.ai/v1/responses");

    let body = prepared_body_of(
        &wire,
        CompletionRequest {
            documents: vec![crate::completion::Document {
                id: "doc_1".to_owned(),
                text: "Definition of glarb-glarb: an ancient tool.".to_owned(),
                additional_props: Default::default(),
            }],
            ..turn(vec![
                Message::system("System prompt"),
                Message::assistant("Earlier assistant turn"),
                Message::system("Mid-conversation instruction"),
                Message::user("What is glarb-glarb?"),
            ])
        },
    );

    assert_eq!(body.get("instructions"), None, "{body}");
    let input = body["input"].as_array().expect("input is an array");
    let roles: Vec<_> = input
        .iter()
        .map(|item| item["role"].as_str().unwrap_or_default())
        .collect();
    assert_eq!(
        roles,
        ["system", "user", "assistant", "system", "user"],
        "{body}"
    );
    assert_eq!(
        input
            .iter()
            .filter(|item| item.to_string().contains("<file id: doc_1>"))
            .count(),
        1,
        "the document rides one user item, after the preamble: {body}"
    );
    assert!(input[1].to_string().contains("<file id: doc_1>"), "{body}");
}

/// A success carrying the provider's error envelope instead of a response is
/// the provider's failure, not a decode defect — on the dialects that answer
/// that way.
#[tokio::test]
async fn an_error_envelope_on_a_success_fails_the_xai_call() {
    let error = crate::driver::Model::new(
        xai(),
        RecordingHttpClient::new(Bytes::from_static(
            br#"{"error":{"message":"no capacity","code":"overloaded"}}"#,
        )),
    )
    .call(prompt())
    .await
    .expect_err("an error envelope fails the call");

    assert!(
        !error.to_string().contains("no capacity")
            && error
                .provider_response_body()
                .is_some_and(|body| body.contains("no capacity")),
        "the provider's own message must survive: {error}"
    );
}

/// What each dialect's encoder carries: images as data or URLs, image file
/// ids only where the endpoint keeps files and its `input_image` takes them,
/// documents as files or text, and no audio, video or assistant image.
#[test]
fn each_dialect_encodes_what_its_endpoint_reads() {
    use crate::completion::{Media, Place, ReplayTarget};
    use crate::message::{
        Audio, AudioMediaType, DocumentContent, DocumentMediaType, DocumentSourceKind as Source,
        Image, ImageMediaType, Video, VideoMediaType,
    };
    let image = |data: Source, media_type: Option<ImageMediaType>| Image {
        data,
        media_type,
        ..Image::default()
    };
    let document = |data: Source, media_type: Option<DocumentMediaType>| DocumentContent {
        data: data.into(),
        media_type,
        additional_params: None,
    };
    let png = image(Source::base64("iVBORw0KGgo="), Some(ImageMediaType::PNG));
    let untyped = image(Source::base64("AAAA"), None);
    let url = image(Source::url("https://example.com/a.png"), None);
    let image_file = image(Source::file_id("file-image"), None);
    let pdf = document(Source::base64("JVBERi0="), Some(DocumentMediaType::PDF));
    let pdf_url = document(Source::url("https://example.com/a.pdf"), None);
    let text = DocumentContent {
        data: crate::message::DocumentData::Text("plain".into()),
        media_type: Some(DocumentMediaType::TXT),
        additional_params: None,
    };
    let csv = document(Source::base64("YSxi"), Some(DocumentMediaType::CSV));
    let document_file = document(Source::file_id("file-document"), None);
    let audio = Audio {
        data: Source::base64("SUQz"),
        media_type: Some(AudioMediaType::MP3),
    };
    let video = Video {
        data: Source::url("https://example.com/a.mp4"),
        media_type: Some(VideoMediaType::MP4),
        additional_params: None,
    };
    let copilot = Responses::new(
        OpenAIConfig::with_key(&crate::providers::copilot::wire::DIALECT, "key"),
        "gpt-5.3-codex",
    );
    // (dialect, image file ids, document file ids)
    for (wire, image_files, document_files) in [
        (openai(), true, true),
        (xai(), false, true),
        (chatgpt(), false, false),
        (copilot, false, false),
    ] {
        let name = wire.provider.dialect.name;
        let model = wire.model.clone();
        let encodes = |media| wire.encodes(&model, media);
        for place in [Place::User, Place::ToolResult] {
            assert!(encodes(Media::Image(&png, place)), "{name}: data");
            assert!(encodes(Media::Image(&url, place)), "{name}: URL");
            assert_eq!(
                encodes(Media::Image(&image_file, place)),
                image_files,
                "{name}: image file id"
            );
            assert!(!encodes(Media::Image(&untyped, place)), "{name}: untyped");
        }
        assert!(!encodes(Media::Image(&png, Place::Assistant)), "{name}");
        assert!(!encodes(Media::Audio(&audio)), "{name}: audio");
        assert!(!encodes(Media::Video(&video)), "{name}: video");
        assert!(encodes(Media::Document(&pdf)), "{name}: PDF data");
        assert!(encodes(Media::Document(&pdf_url)), "{name}: file URL");
        assert!(encodes(Media::Document(&text)), "{name}: text");
        assert!(
            !encodes(Media::Document(&csv)),
            "{name}: text data goes as its text"
        );
        assert_eq!(
            encodes(Media::Document(&document_file)),
            document_files,
            "{name}: document file id"
        );
    }
}

mod provider_options;

/// The model the ChatGPT wire sends is the one
/// [`requested_model`](crate::providers::chatgpt::requested_model) reads,
/// however the request names it, so the account check sees what is sent.
#[test]
fn the_chatgpt_body_sends_the_model_requested_model_reads() {
    use serde_json::json;
    let wire = OpenAIConfig::with_key(&CHATGPT, "test-token").responses("gpt-6.1-sol");
    let options = |options: serde_json::Value| {
        let mut request = prompt();
        request.provider_options = serde_json::from_value(options).expect("the options read");
        request
    };
    let terra = json!({ "/model": "gpt-6.1-terra" });
    let luna = json!({ "/model": "gpt-6-luna" });
    let requests = [
        prompt(),
        prompt().additional_params(json!({ "model": "gpt-6.1-terra" })),
        options(json!({ "chatgpt": { "openai.responses": terra } })),
        options(json!({ "chatgpt": { "*": terra } })),
        options(json!({ "chatgpt": { "*": luna, "openai.responses": terra } })),
        options(json!({ "chatgpt": { "openai.chat": terra } })),
        options(json!({ "openai": { "openai.responses": terra } })),
        options(json!({ "chatgpt": { "openai.responses": luna } }))
            .additional_params(json!({ "model": "gpt-6.1-terra" })),
    ];
    for request in requests {
        let named = crate::providers::chatgpt::requested_model(&request)
            .unwrap_or("gpt-6.1-sol")
            .to_owned();
        let body = prepared_body_of(&wire, request);
        assert_eq!(body["model"], json!(named), "{body}");
    }
}

/// An agent asks for structured output through a tool where the wire does not
/// take a schema beside tools. OpenAI and the ChatGPT backend take one, and
/// are sent it, with tools and without.
#[test]
fn a_schema_is_sent_beside_tools_wherever_they_compose() {
    let schema = crate::schemars::json_schema!({
        "type": "object",
        "properties": {"city": {"type": "string"}},
    });
    for (wire, composes) in [(openai(), true), (chatgpt(), true), (xai(), false)] {
        let capabilities = wire.describe().capabilities.completion;
        assert_eq!(capabilities.composes_native_output_with_tools, composes);
        let lookup = crate::completion::ToolDefinition::new(
            crate::message::ToolName::new("lookup").expect("a tool name"),
            "Look something up",
            serde_json::json!({"type": "object", "properties": {}}),
        );
        for tools in [vec![], vec![lookup]] {
            let mut request = CompletionRequest::new("hi").output_schema(schema.clone());
            request.tools = tools.into_iter().map(Into::into).collect();
            for mode in [Mode::Unary, Mode::Streaming] {
                let encoded = wire.encode(request.clone(), mode).expect("encodes");
                let body = json_body(&encoded.request);
                let format = &body["text"]["format"];
                assert_eq!(format["type"], "json_schema", "{body}");
                assert_eq!(
                    format["schema"]["properties"]["city"]["type"], "string",
                    "{body}"
                );
            }
        }
    }
}

/// A wire's `store` goes on every request, with the reasoning ciphertext a
/// stateless request replays by. A request's own `store`, in its provider
/// options or `additional_params`, replaces it, and a wire without one
/// sends none and serializes without one.
#[test]
fn a_wire_store_is_sent_unless_the_request_sets_its_own() {
    use serde_json::json;
    let wire = openai().with_store(false);
    let body = encoded_body_of(&wire, prompt(), Mode::Unary);
    assert_eq!(body["store"], json!(false), "{body}");
    assert_eq!(
        body["include"],
        json!(["reasoning.encrypted_content"]),
        "{body}"
    );

    let own_options = prompt().opt(crate::providers::openai::extension::STORE, true);
    let own_params = prompt().additional_params(json!({"store": true}));
    for request in [own_options, own_params] {
        let body = encoded_body_of(&wire, request, Mode::Unary);
        assert_eq!(body["store"], json!(true), "{body}");
        assert!(body.get("include").is_none(), "{body}");
    }

    let body = encoded_body_of(&openai(), prompt(), Mode::Unary);
    assert!(body.get("store").is_none(), "{body}");

    let saved = serde_json::to_value(openai()).expect("the wire serializes");
    assert!(saved.get("store").is_none(), "{saved}");
    let read: Responses = serde_json::from_value(saved).expect("the wire reads");
    assert_eq!(read.store, None);
}

/// An image reaches a model only when the provider serving it lists image
/// input: another vendor's entry or naming rule decides only for an id the
/// serving provider does not list.
#[test]
fn an_image_goes_only_to_a_model_whose_serving_entry_reads_images() {
    use crate::catalog::ModelSpec;
    use crate::providers::openai::wire::{Dialect, GROQ, MOONSHOT, OPENAI};
    use crate::providers::registry::ProviderId;

    let body = |dialect: &'static Dialect, model: &str, facts: Option<ModelFacts>| {
        let mut wire = OpenAIConfig::with_key(dialect, "key").responses(model);
        if let Some(facts) = facts {
            wire = wire.with_facts(facts);
        }
        let image = message::UserContent::image_url("https://example.com/a.png", None, None);
        let history = vec![Message::User {
            content: vec![message::UserContent::text("look"), image],
        }];
        prepared_body_of(&wire, turn(history)).to_string()
    };
    let spec = |vendor: &str, model: &str, reads: bool| {
        let vendor = ProviderId::catalog(vendor).expect("a catalog provider");
        let mut spec = ModelSpec::new(vendor, model);
        spec.input.image = reads;
        Some(ModelFacts::new(spec))
    };
    let gpt_oss = "openai/gpt-oss-120b";
    for (dialect, model, facts, sent) in [
        (&MOONSHOT, "kimi-k2-thinking", None, false),
        (&GROQ, gpt_oss, None, false),
        (&GROQ, gpt_oss, spec("groq", gpt_oss, true), true),
        (&OPENAI, "gpt-5.2", None, true),
        // Not listed by the provider: the vendor's entry, then its rule.
        (&GROQ, "openai/gpt-9", spec("openai", "gpt-9", false), false),
        (&GROQ, "openai/gpt-4-32k-0613", None, false),
        (&GROQ, "a-new-model", None, true),
    ] {
        let body = body(dialect, model, facts);
        assert_eq!(body.contains("input_image"), sent, "{model}: {body}");
        let omitted = body.contains(crate::completion::history::IMAGE_OMITTED);
        assert_eq!(omitted, !sent, "{model}: {body}");
    }
}

/// From GPT-6.2 on, OpenAI Responses and ChatGPT Codex keep system messages
/// in leading `developer` input items and omit top-level `instructions`,
/// because top-level `instructions` are appended after `input` and break
/// prompt-cache reuse across turns. Pre-6.2 models keep lifting them.
#[test]
fn gpt_6_2_and_later_keep_system_messages_in_leading_developer_input_items() {
    use crate::providers::openai::wire::OPENAI;
    use serde_json::json;
    let conversation = || {
        turn(vec![
            Message::system("Follow the workspace rules."),
            Message::user("hi"),
        ])
    };

    for (dialect, model) in [
        (&OPENAI, "gpt-6.2-sol"),
        (&OPENAI, "gpt-6.3-astra"),
        (&CHATGPT, "gpt-6.2-sol"),
        (&CHATGPT, "gpt-6.3-astra"),
    ] {
        let wire = OpenAIConfig::with_key(dialect, "key").responses(model);
        let body = prepared_body_of(&wire, conversation());
        assert_eq!(body.get("instructions"), None, "{model}: {body}");
        assert_eq!(
            body.pointer("/input/0/role"),
            Some(&json!("developer")),
            "{model}: {body}"
        );
        assert_eq!(
            body.pointer("/input/0/content/0/text"),
            Some(&json!("Follow the workspace rules.")),
            "{model}: {body}"
        );
        assert_eq!(
            body.pointer("/input/1/role"),
            Some(&json!("user")),
            "{model}: {body}"
        );
    }

    // Explicit non-default wire instructions become a leading developer item.
    let custom = OpenAIConfig::with_key(&CHATGPT, "key")
        .with_instructions("Gateway preamble.")
        .responses("gpt-6.2-sol");
    let body = prepared_body_of(&custom, conversation());
    assert_eq!(body.get("instructions"), None, "{body}");
    assert_eq!(body.pointer("/input/0/role"), Some(&json!("developer")));
    assert_eq!(
        body.pointer("/input/0/content/0/text"),
        Some(&json!("Gateway preamble."))
    );
    assert_eq!(body.pointer("/input/1/role"), Some(&json!("developer")));
    assert_eq!(
        body.pointer("/input/1/content/0/text"),
        Some(&json!("Follow the workspace rules."))
    );

    // Raw caller input follows the leading developer prompt on GPT-6.2+, and blank
    // system messages are skipped.
    let raw = OpenAIConfig::with_key(&OPENAI, "key").responses("gpt-6.2-sol");
    let prior = json!({
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": "prior"}],
    });
    let body = prepared_body_of(
        &raw,
        turn(vec![
            Message::system("   "),
            Message::system("Leading rule."),
            Message::user("hi"),
        ])
        .opt(crate::providers::openai::extension::INPUT, vec![prior]),
    );
    assert_eq!(body.get("instructions"), None, "{body}");
    assert_eq!(
        body.pointer("/input/0/role"),
        Some(&json!("developer")),
        "{body}"
    );
    assert_eq!(
        body.pointer("/input/0/content/0/text"),
        Some(&json!("Leading rule.")),
        "{body}"
    );
    assert_eq!(
        body.pointer("/input/1/content/0/text"),
        Some(&json!("prior")),
        "{body}"
    );

    // Pre-6.2 models continue to lift system messages into top-level instructions.
    for (dialect, model) in [(&OPENAI, "gpt-5.4"), (&CHATGPT, "gpt-5.4")] {
        let wire = OpenAIConfig::with_key(dialect, "key").responses(model);
        let body = prepared_body_of(&wire, conversation());
        assert!(
            body.get("instructions")
                .and_then(Value::as_str)
                .is_some_and(|text| text.contains("Follow the workspace rules.")),
            "{model}: {body}"
        );
        assert_eq!(
            body.pointer("/input/0/role"),
            Some(&json!("user")),
            "{model}: {body}"
        );
    }
}
