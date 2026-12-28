use super::*;
use google_cloud_gax::error::{
    Error,
    rpc::{Code, Status},
};
use rig_core::error::ErrorKind;

/// A service error from the SDK carries its RPC code: the code is the
/// provider's own, the reply has no HTTP status, and only the codes that
/// say the server was unreachable, overloaded or cut the call short retry.
#[test]
fn rpc_codes_classify_retryability_and_keep_the_code() {
    let cells = [
        (Code::Unavailable, true),
        (Code::ResourceExhausted, true),
        (Code::DeadlineExceeded, true),
        (Code::Aborted, true),
        (Code::InvalidArgument, false),
        (Code::NotFound, false),
        (Code::PermissionDenied, false),
        (Code::Unauthenticated, false),
        (Code::FailedPrecondition, false),
        (Code::Internal, false),
        (Code::Unknown, false),
    ];
    for (code, retryable) in cells {
        let name = code.name();
        let error = Error::service(Status::default().set_code(code).set_message("boom"));
        let err = rpc_error(&error);
        assert_eq!(err.is_retryable(), retryable, "{name}");
        assert_eq!(err.provider_response_status(), None, "{name}");
        assert_eq!(
            err.provider_response_body(),
            Some(error.to_string().as_str()),
            "the provider's text is kept verbatim"
        );
        let report = err.report();
        assert_eq!(report.kind, ErrorKind::ProviderResponse, "{name}");
        assert_eq!(report.retryable, retryable, "{name}");
        assert_eq!(report.code.as_deref(), Some(name), "{name}");
    }
}

/// A response-less failure the SDK classifies as its own (an I/O error on
/// the connection) has no code and no status, and the same call may be
/// retried: the request never reached a decision, as on every HTTP wire.
#[test]
fn an_sdk_transport_failure_has_no_code_and_retries() {
    let error = Error::io(std::io::Error::other("connection reset"));
    let err = rpc_error(&error);
    assert!(err.is_retryable());
    assert_eq!(err.provider_response_status(), None);
    let report = err.report();
    assert_eq!(report.code, None);
    assert_eq!(
        report.provider_response.expect("kept").transient,
        Some(true)
    );
}

/// Vertex AI requires `FunctionResponse.response`. A result that is only an
/// image names it by `$ref`, the image carrying that `displayName`.
/// The encoded `contents` of a history whose one tool result holds `images`
/// copies of one image and nothing else.
fn image_tool_result_contents(images: usize) -> serde_json::Value {
    use rig_core::message::{
        AssistantContent, AssistantMessage, CallId, DocumentSourceKind, Image, ImageMediaType,
        Message, ToolCall, ToolFunction, ToolName, ToolResultContent, UserContent,
    };
    use rig_core::wire::Operation;
    let call = ToolCall::new(
        CallId::from_wire("call_1"),
        ToolFunction::new(
            ToolName::new("shot").expect("a tool name"),
            serde_json::json!({}),
        ),
    );
    let image = Image {
        data: DocumentSourceKind::Base64("iVBORw0KGgo=".to_owned()),
        media_type: Some(ImageMediaType::PNG),
        ..Image::default()
    };
    let mut request = CompletionRequest::new("next");
    request.tools = vec![
        rig_core::completion::ToolDefinition {
            name: ToolName::new("shot").expect("a tool name"),
            description: "a screenshot".to_owned(),
            parameters: serde_json::json!({"type": "object"}),
            annotations: Default::default(),
            strict: None,
            provenance: None,
        }
        .into(),
    ];
    request.chat_history = vec![
        Message::user("shoot").into(),
        Message::Assistant(AssistantMessage::new(vec![AssistantContent::ToolCall(
            call.clone(),
        )]))
        .into(),
        Message::User {
            content: vec![UserContent::ToolResult(
                call.result(vec![ToolResultContent::Image(image); images]),
            )],
        }
        .into(),
    ];
    let wire = GenerateContent::new("gemini-3-flash-preview");
    let request = rig_core::operation::Completion::prepare(request, &wire.describe())
        .expect("the request prepares");
    let request = wire
        .encode(request, Mode::Unary)
        .expect("the history encodes");
    serde_json::to_value(&request.contents).expect("JSON")
}

#[test]
fn an_image_only_tool_result_keeps_a_response_naming_the_image() {
    let contents = image_tool_result_contents(1);
    let response = &contents[2]["parts"][0]["functionResponse"];
    assert_eq!(
        response["response"],
        serde_json::json!({"output": {"$ref": "rig_tool_result_image_0"}}),
        "{contents:#}"
    );
    assert_eq!(
        response["parts"][0]["inlineData"]["displayName"], "rig_tool_result_image_0",
        "{contents:#}"
    );
}

#[test]
fn a_tool_result_of_several_images_names_each_in_order() {
    let contents = image_tool_result_contents(2);
    let response = &contents[2]["parts"][0]["functionResponse"];
    assert_eq!(
        response["response"],
        serde_json::json!({"output": [
            {"$ref": "rig_tool_result_image_0"},
            {"$ref": "rig_tool_result_image_1"},
        ]}),
        "{contents:#}"
    );
    assert_eq!(
        response["parts"][1]["inlineData"]["displayName"], "rig_tool_result_image_1",
        "{contents:#}"
    );
}

/// Vertex AI takes the GenerateContent cells, but its tiers: the standard
/// one is its default, and the others need headers its SDK cannot set. The
/// cells reach the SDK request, a `generationConfig` merged over the typed
/// fields.
#[test]
fn options_take_the_generate_content_cells_with_vertex_tiers() {
    use rig_core::completion::ReplayTarget as _;
    use rig_core::completion::{
        CompletionRequest, Effort, ServiceTier,
        options::{Mapping, SetOption},
    };
    use rig_core::wire::{Mode, Wire as _};

    let wire = GenerateContent::new("gemini-3-flash-preview");
    let request = CompletionRequest::new("hi")
        .max_tokens(16)
        .reasoning(Effort::High)
        .top_p(0.5)
        .seed(7);
    let encoded = wire
        .encode(request, Mode::Unary)
        .expect("the request encodes");
    let config = encoded
        .generation_config
        .expect("the request has a generation config");
    assert_eq!(config.top_p, Some(0.5));
    assert_eq!(config.seed, Some(7));
    assert_eq!(config.max_output_tokens, Some(16));
    assert!(config.thinking_config.is_some());
    assert_eq!(encoded.model, "gemini-3-flash-preview");

    let tier = |tier| {
        let request = CompletionRequest::new("hi").service_tier(tier);
        wire.map_option(&request, SetOption::ServiceTier(&tier))
    };
    assert!(matches!(tier(ServiceTier::Default), Mapping::Omit(_)));
    assert!(matches!(tier(ServiceTier::Flex), Mapping::Unsupported(_)));
    assert!(matches!(
        tier(ServiceTier::Priority),
        Mapping::Unsupported(_)
    ));
}

/// A raw `generationConfig: null` is absent, as it was before the merge:
/// the typed fields and the mapped thinking still reach the SDK request.
#[test]
fn a_raw_null_generation_config_keeps_the_typed_fields() {
    use rig_core::completion::{CompletionRequest, Effort};
    use rig_core::wire::{Mode, Wire as _};

    let request = CompletionRequest::new("hi")
        .temperature(0.2)
        .max_tokens(64)
        .reasoning(Effort::High)
        .additional_params(serde_json::json!({"generationConfig": null}));
    let encoded = GenerateContent::new("gemini-3-flash-preview")
        .encode(request, Mode::Unary)
        .expect("the request encodes");
    let config = encoded
        .generation_config
        .expect("the request has a generation config");
    assert_eq!(config.temperature, Some(0.2));
    assert_eq!(config.max_output_tokens, Some(64));
    assert!(config.thinking_config.is_some());
}

/// The facts the Vertex wire is given are the facts it answers with: its
/// `ReplayTarget::facts`, which the shared option rules and the cost read,
/// and its descriptor's spec, which `DynModel::spec` returns.
#[test]
fn the_wire_answers_from_the_facts_it_is_given() {
    use rig_core::catalog::{ModelFacts, ModelSpec};
    use rig_core::completion::ReplayTarget as _;
    use rig_core::wire::Wire as _;

    let vendor = rig_core::providers::registry::ProviderId::catalog("vertexai").expect("a vendor");
    let spec = ModelSpec::new(vendor, "gemini-2.5-flash").with_max_output_tokens(1_234);
    let wire = GenerateContent::new("gemini-2.5-flash").with_facts(ModelFacts::new(spec));
    let bound = wire.facts().and_then(ModelFacts::spec);
    assert_eq!(bound.and_then(|spec| spec.max_output_tokens), Some(1_234));
    assert_eq!(
        wire.describe()
            .spec()
            .and_then(|spec| spec.max_output_tokens),
        Some(1_234)
    );
}

/// Vertex AI names its own API, and only it takes an image URL inside a
/// function response; the Gemini API takes the same image elsewhere.
#[test]
fn vertex_names_its_api_and_takes_image_urls_in_function_responses() {
    use rig_core::completion::{Media, Place, ReplayTarget};
    use rig_core::message::{DocumentSourceKind, Image, ImageMediaType};

    let vertex = GenerateContent::new(GEMINI_3_8_FLASH);
    let rest = rig_core::providers::gemini::completion::GenerateContent::new(
        rig_core::providers::gemini::GeminiConfig::new("key"),
        GEMINI_3_8_FLASH,
    );
    assert_eq!(vertex.api().as_str(), "vertexai.generate_content");
    assert_eq!(rest.api().as_str(), "gemini.generate_content");

    let image = Image {
        data: DocumentSourceKind::Url("https://example.com/a.png".to_owned()),
        media_type: Some(ImageMediaType::PNG),
        ..Image::default()
    };
    let in_response = Media::Image(&image, Place::ToolResult);
    assert!(vertex.encodes(GEMINI_3_8_FLASH, in_response));
    assert!(!rest.encodes(GEMINI_3_8_FLASH, in_response));
    let in_user = Media::Image(&image, Place::User);
    assert!(vertex.encodes(GEMINI_3_8_FLASH, in_user));
    assert!(rest.encodes(GEMINI_3_8_FLASH, in_user));
}

#[derive(Debug, Default)]
struct StubState {
    unary_models: Vec<String>,
    stream_models: Vec<String>,
    stream_reply: Option<
        google_cloud_gax::Result<
            google_cloud_gax::streaming::ResponseStream<vertexai::model::GenerateContentResponse>,
        >,
    >,
}

#[derive(Debug)]
struct StubPredictionService {
    state: std::sync::Mutex<StubState>,
}

impl StubPredictionService {
    fn new(state: StubState) -> Self {
        Self {
            state: std::sync::Mutex::new(state),
        }
    }
}

impl vertexai::stub::PredictionService for StubPredictionService {
    async fn generate_content(
        &self,
        req: vertexai::model::GenerateContentRequest,
        _options: google_cloud_gax::options::RequestOptions,
    ) -> vertexai::Result<
        google_cloud_gax::response::Response<vertexai::model::GenerateContentResponse>,
    > {
        let mut guard = self.state.lock().expect("stub lock");
        guard.unary_models.push(req.model);
        Err(google_cloud_gax::error::Error::service(
            Status::default()
                .set_code(Code::Unimplemented)
                .set_message("unexpected unary call on streaming test stub"),
        ))
    }

    async fn stream_generate_content(
        &self,
        req: vertexai::model::GenerateContentRequest,
        _options: google_cloud_gax::options::RequestOptions,
    ) -> vertexai::Result<
        google_cloud_gax::streaming::ResponseStream<vertexai::model::GenerateContentResponse>,
    > {
        let mut guard = self.state.lock().expect("stub lock");
        guard.stream_models.push(req.model);
        guard.stream_reply.take().expect("scripted stream reply")
    }
}

fn sdk_text_response(
    text: &str,
    finish: Option<vertexai::model::candidate::FinishReason>,
    usage: Option<(i32, i32, i32)>,
) -> vertexai::model::GenerateContentResponse {
    let mut candidate = vertexai::model::Candidate::new().set_content(
        vertexai::model::Content::new()
            .set_role("model")
            .set_parts([vertexai::model::Part::new().set_text(text)]),
    );
    if let Some(reason) = finish {
        candidate = candidate.set_finish_reason(reason);
    }
    let mut resp = vertexai::model::GenerateContentResponse::new()
        .set_candidates([candidate])
        .set_model_version(GEMINI_3_8_FLASH)
        .set_response_id("resp_sdk_1");
    if let Some((prompt, cand, total)) = usage {
        resp = resp.set_usage_metadata(
            vertexai::model::generate_content_response::UsageMetadata::new()
                .set_prompt_token_count(prompt)
                .set_candidates_token_count(cand)
                .set_total_token_count(total),
        );
    }
    resp
}

#[tokio::test]
async fn sdk_prediction_service_streams_chunks_incrementally_and_propagates_errors() {
    use futures::StreamExt as _;
    use rig_core::streaming::{Item, StreamEvent};

    // 1. Multi-chunk streaming through PredictionService::stream_generate_content,
    // verifying incremental delivery before the second chunk is sent.
    let (tx, rx) = tokio::sync::mpsc::channel(4);
    tx.send(Ok(sdk_text_response("Hello ", None, None)))
        .await
        .expect("send chunk 1");

    let stub = std::sync::Arc::new(StubPredictionService::new(StubState {
        stream_reply: Some(Ok(google_cloud_gax::streaming::ResponseStream::from(rx))),
        ..StubState::default()
    }));
    let service = vertexai::client::PredictionService::from_stub::<StubPredictionService>(
        std::sync::Arc::clone(&stub),
    );
    let client = VertexAi::builder()
        .with_project("proj-1")
        .with_location("us-central1")
        .with_prediction_service(service)
        .build()
        .expect("vertex client");

    let mut stream = client
        .completion(GEMINI_3_8_FLASH)
        .stream(CompletionRequest::new("hi"))
        .expect("stream starts");
    let mut texts = Vec::new();
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while let Some(item) = stream.next().await {
            if let Item::Event(StreamEvent::Text { text, .. }) = item.expect("stream item ok") {
                texts.push(text);
                break;
            }
        }
    })
    .await
    .expect("first chunk arrives before second is sent");
    assert_eq!(texts, ["Hello "]);

    tx.send(Ok(sdk_text_response(
        "Vertex!",
        Some(vertexai::model::candidate::FinishReason::Stop),
        Some((4, 3, 7)),
    )))
    .await
    .expect("send chunk 2");
    drop(tx);

    while let Some(item) = stream.next().await {
        if let Item::Event(StreamEvent::Text { text, .. }) = item.expect("stream item ok") {
            texts.push(text);
        }
    }
    let response = stream.finish().await.expect("final response");
    assert_eq!(texts, ["Hello ", "Vertex!"]);
    assert_eq!(response.usage.total_tokens, Some(7));
    {
        let guard = stub.state.lock().expect("stub lock");
        assert!(guard.unary_models.is_empty());
        assert_eq!(
            guard.stream_models,
            ["projects/proj-1/locations/us-central1/publishers/google/models/gemini-3.8-flash"]
        );
    }

    // 2. Mid-stream SDK error surfaces with retryability and terminates the
    // stream without yielding any trailing chunk.
    let (tx, rx) = tokio::sync::mpsc::channel(4);
    tx.send(Ok(sdk_text_response("partial", None, None)))
        .await
        .expect("send chunk");
    tx.send(Err(google_cloud_gax::error::Error::io(
        std::io::Error::other("mid-stream boom"),
    )))
    .await
    .expect("send error");
    tx.send(Ok(sdk_text_response("after-error", None, None)))
        .await
        .expect("send trailing chunk");
    drop(tx);

    let err_stub = std::sync::Arc::new(StubPredictionService::new(StubState {
        stream_reply: Some(Ok(google_cloud_gax::streaming::ResponseStream::from(rx))),
        ..StubState::default()
    }));
    let err_service =
        vertexai::client::PredictionService::from_stub::<StubPredictionService>(err_stub);
    let err_client = VertexAi::builder()
        .with_project("proj-1")
        .with_location("us-central1")
        .with_prediction_service(err_service)
        .build()
        .expect("vertex client");

    let mut err_stream = err_client
        .completion(GEMINI_3_8_FLASH)
        .stream(CompletionRequest::new("hi"))
        .expect("stream starts");
    let mut saw_text = false;
    let mut surfaced = None;
    while let Some(item) = err_stream.next().await {
        match item {
            Ok(Item::Event(StreamEvent::Text { text, .. })) => {
                assert_ne!(text, "after-error", "trailing chunk must be dropped");
                if text == "partial" {
                    saw_text = true;
                }
            }
            Err(error) => {
                surfaced = Some(error);
                break;
            }
            _ => {}
        }
    }
    assert!(saw_text, "expected partial chunk before SDK error");
    let surfaced = surfaced.expect("expected mid-stream SDK error");
    assert!(
        surfaced.is_retryable(),
        "I/O failure must classify as retryable: {surfaced:?}"
    );
    assert!(
        surfaced
            .provider_response_body()
            .is_some_and(|body| body.contains("mid-stream boom")),
        "the explicit diagnostic must retain the injected error: {surfaced}"
    );
    assert!(!surfaced.to_string().contains("mid-stream boom"));
    assert!(
        err_stream.next().await.is_none(),
        "stream must terminate after error"
    );

    // 3. Initial open RPC failure surfaces with its RPC code and retryability.
    let open_err_stub = std::sync::Arc::new(StubPredictionService::new(StubState {
        stream_reply: Some(Err(google_cloud_gax::error::Error::service(
            Status::default()
                .set_code(Code::Unavailable)
                .set_message("vertex stream unavailable"),
        ))),
        ..StubState::default()
    }));
    let open_err_service =
        vertexai::client::PredictionService::from_stub::<StubPredictionService>(open_err_stub);
    let open_err_client = VertexAi::builder()
        .with_project("proj-1")
        .with_location("us-central1")
        .with_prediction_service(open_err_service)
        .build()
        .expect("vertex client");

    let open_err = open_err_client
        .completion(GEMINI_3_8_FLASH)
        .stream(CompletionRequest::new("hi"))
        .expect("stream builds")
        .finish()
        .await
        .expect_err("open RPC failure surfaces");
    assert!(open_err.is_retryable());
    assert_eq!(open_err.report().code.as_deref(), Some("UNAVAILABLE"));
    assert!(
        open_err
            .provider_response_body()
            .is_some_and(|body| body.contains("vertex stream unavailable")),
        "RPC error message must survive: {open_err:?}"
    );
}
