//! Each Gemini option the proto declares reaches the gRPC request, and the
//! ones it does not declare are refused by name. These are unit tests:
//! there is no gRPC recording, and the request side is deterministic
//! encoding.

use rig_core::completion::{CompletionRequest, OnUnsupported, ProviderOptions};
use rig_core::error::ProviderError;
use rig_core::operation::Completion;
use rig_core::providers::gemini::ImageSize;
use rig_core::providers::gemini::extension::{
    self as gemini, CandidateCount, HarmBlockThreshold, HarmCategory, ImageConfig, MediaResolution,
    ResponseModality, SafetySetting, SpeechConfig,
};
use rig_core::wire::{Mode, Operation, Wire};

use super::*;
use crate::completion::GenerateContent;
use crate::proto;

type Grpc = GeminiGrpcExt;

/// The gRPC request for `options` under `policy`.
fn encoded(
    options: ProviderOptions,
    policy: OnUnsupported,
) -> Result<proto::GenerateContentRequest, ProviderError> {
    let request = CompletionRequest::new("hi")
        .on_unsupported(policy)
        .provider_options(options);
    let wire = GenerateContent::new("gemini-2.5-flash");
    let request = Completion::prepare(request, &wire.describe())?;
    Ok(wire.encode(request, Mode::Unary)?)
}

fn none() -> ProviderOptions {
    ProviderOptions::new()
}

fn jailbreak() -> SafetySetting {
    SafetySetting::new(HarmCategory::Jailbreak, HarmBlockThreshold::BlockNone)
}

/// Each `generationConfig` key the Gemini API declares reaches the
/// protobuf request when bound to the gRPC marker.
#[test]
fn generation_config_entries_reach_the_request() {
    let options = none()
        .set(gemini::TOP_K.on::<Grpc>(), 40)
        .set(gemini::PRESENCE_PENALTY.on::<Grpc>(), 0.5)
        .set(gemini::FREQUENCY_PENALTY.on::<Grpc>(), 0.25)
        .set(gemini::RESPONSE_LOGPROBS.on::<Grpc>(), true)
        .set(gemini::LOGPROBS.on::<Grpc>(), 3)
        .set(gemini::CANDIDATE_COUNT.on::<Grpc>(), CandidateCount::One)
        .set(
            gemini::RESPONSE_MODALITIES.on::<Grpc>(),
            [ResponseModality::Text, ResponseModality::Image],
        )
        .set(
            gemini::IMAGE_CONFIG.on::<Grpc>(),
            ImageConfig::new()
                .aspect_ratio("16:9")
                .image_size(ImageSize::TwoK),
        )
        .set(
            gemini::SPEECH_CONFIG.on::<Grpc>(),
            SpeechConfig::voice("Kore").language_code("en-US"),
        )
        .set(gemini::MEDIA_RESOLUTION.on::<Grpc>(), MediaResolution::High)
        .set(gemini::INCLUDE_THOUGHTS.on::<Grpc>(), true);
    let config = encoded(options, OnUnsupported::Error)
        .expect("the request encodes")
        .generation_config
        .expect("a generation config");
    assert_eq!(config.top_k, Some(40));
    assert_eq!(config.presence_penalty, Some(0.5));
    assert_eq!(config.frequency_penalty, Some(0.25));
    assert_eq!(config.response_logprobs, Some(true));
    assert_eq!(config.logprobs, Some(3));
    assert_eq!(config.candidate_count, Some(1));
    assert_eq!(
        config.response_modalities,
        [
            proto::generation_config::Modality::Text as i32,
            proto::generation_config::Modality::Image as i32
        ]
    );
    let image = config.image_config.expect("an image config");
    assert_eq!(image.aspect_ratio.as_deref(), Some("16:9"));
    assert_eq!(image.image_size.as_deref(), Some("2K"));
    let speech = config.speech_config.expect("a speech config");
    assert_eq!(speech.language_code, "en-US");
    let Some(proto::voice_config::VoiceConfig::PrebuiltVoiceConfig(voice)) =
        speech.voice_config.and_then(|voice| voice.voice_config)
    else {
        panic!("a prebuilt voice");
    };
    assert_eq!(voice.voice_name.as_deref(), Some("Kore"));
    assert_eq!(
        config.media_resolution,
        Some(proto::generation_config::MediaResolution::High as i32)
    );
    assert_eq!(
        config
            .thinking_config
            .and_then(|thinking| thinking.include_thoughts),
        Some(true)
    );
}

/// The gRPC marker takes the Gemini API's keys under its own entry; an
/// unbound Gemini key never reaches it.
#[test]
fn the_grpc_marker_takes_the_gemini_keys() {
    let request = CompletionRequest::new("hi")
        .opt(gemini::TOP_K.on::<Grpc>(), 40)
        .opt(gemini::TOP_K, 7);
    assert_eq!(
        serde_json::to_value(&request.provider_options).expect("the options serialize"),
        serde_json::json!({
            "gcp.gemini": {"gemini.generate_content": {"/generationConfig/topK": 7}},
            "gemini-grpc": {"gemini.generate_content": {"/generationConfig/topK": 40}},
        })
    );
    let sent = encoded(request.provider_options, OnUnsupported::Error).expect("it encodes");
    assert_eq!(
        sent.generation_config.and_then(|config| config.top_k),
        Some(40)
    );
}

#[test]
fn enable_enhanced_civic_answers_reaches_generation_config() {
    let options = none().set(gemini::ENABLE_ENHANCED_CIVIC_ANSWERS.on::<Grpc>(), true);
    let request = encoded(options, OnUnsupported::Error).expect("the request encodes");
    assert_eq!(
        request
            .generation_config
            .and_then(|config| config.enable_enhanced_civic_answers),
        Some(true)
    );
}

#[test]
fn safety_settings_reach_the_request() {
    let options = none().push(
        gemini::SAFETY_SETTINGS.on::<Grpc>(),
        SafetySetting::new(HarmCategory::Harassment, HarmBlockThreshold::Off),
    );
    let request = encoded(options, OnUnsupported::Error).expect("the request encodes");
    let setting = request.safety_settings.first().expect("a safety setting");
    assert_eq!(setting.category, proto::HarmCategory::Harassment as i32);
    assert_eq!(
        setting.threshold,
        proto::safety_setting::HarmBlockThreshold::Off as i32
    );
}

/// The option name a refusal reports.
fn refused(result: Result<proto::GenerateContentRequest, ProviderError>) -> String {
    match result {
        Err(ProviderError::UnsupportedOption(option)) => option.option.into_owned(),
        other => panic!("an unsupported option, got {other:?}"),
    }
}

#[test]
fn store_and_labels_are_unsupported() {
    let store = encoded(
        none().set(gemini::STORE.on::<Grpc>(), true),
        OnUnsupported::Error,
    );
    assert_eq!(refused(store), "gemini-grpc.*.store");
    let labels = encoded(
        none().insert(gemini::LABELS.on::<Grpc>(), "team", "rig"),
        OnUnsupported::Error,
    );
    assert_eq!(refused(labels), "gemini-grpc.*.labels");
    let jailbreak = none().push(gemini::SAFETY_SETTINGS.on::<Grpc>(), jailbreak());
    assert_eq!(
        refused(encoded(jailbreak, OnUnsupported::Error)),
        "gemini-grpc.gemini.generate_content.safetySettings"
    );
    let ignored = none()
        .set(gemini::STORE.on::<Grpc>(), true)
        .insert(gemini::LABELS.on::<Grpc>(), "team", "rig")
        .set(gemini::TOP_K.on::<Grpc>(), 40);
    let request = encoded(ignored, OnUnsupported::Ignore).expect("the refused fields are left out");
    assert_eq!(
        request.generation_config.and_then(|config| config.top_k),
        Some(40)
    );
}

/// The wire owns the proto's gaps, so a request that went through serde is
/// refused under `Error`, skipped under `Ignore` and listed by
/// `Model::check` as the one built here is.
#[tokio::test]
async fn refusals_are_the_same_after_a_serde_round_trip() {
    use rig_core::completion::CheckError;
    let channel = tonic::transport::Endpoint::from_static("http://127.0.0.1:1").connect_lazy();
    let config = rig_core::providers::gemini::GeminiConfig::new("key");
    let model = crate::GeminiGrpc::with_channel(&config, channel)
        .expect("the key is sendable")
        .completion("gemini-2.5-flash");
    let wire = GenerateContent::new("gemini-2.5-flash");
    let answers = |request: &CompletionRequest| {
        let refused = Completion::prepare(request.clone(), &wire.describe())
            .err()
            .and_then(|error| match error {
                ProviderError::UnsupportedOption(refused) => Some(refused),
                _ => None,
            })
            .map(|refused| refused.option.into_owned());
        let ignored = request.clone().on_unsupported(OnUnsupported::Ignore);
        let sent = Completion::prepare(ignored, &wire.describe())
            .and_then(|request| Ok(wire.encode(request, Mode::Unary)?))
            .expect("the refused fields are left out");
        let listed = match model.check(request) {
            Err(CheckError::Unsupported(refused)) => refused,
            other => panic!("expected refusals, got {other:?}"),
        };
        let listed: Vec<String> = listed
            .iter()
            .map(|refusal| format!("{}: {}", refusal.option, refusal.reason))
            .collect();
        (refused, sent, listed)
    };
    let request = CompletionRequest::new("hi")
        .opt(gemini::STORE.on::<Grpc>(), true)
        .insert_opt(gemini::LABELS.on::<Grpc>(), "team", "rig")
        .push_opt(gemini::SAFETY_SETTINGS.on::<Grpc>(), jailbreak())
        .opt(gemini::TOP_K.on::<Grpc>(), 40);
    let value = serde_json::to_value(&request).expect("the request serializes");
    let back: CompletionRequest = serde_json::from_value(value).expect("it reads back");
    assert_eq!(back.provider_options, request.provider_options);

    let (refused, sent, listed) = answers(&request);
    assert_eq!(refused.as_deref(), Some("gemini-grpc.*.store"));
    assert!(sent.safety_settings.is_empty(), "{sent:?}");
    assert_eq!(
        sent.generation_config
            .as_ref()
            .and_then(|config| config.top_k),
        Some(40)
    );
    assert_eq!(
        listed,
        [
            "gemini-grpc.*.store: the Gemini gRPC request declares no `store`",
            "gemini-grpc.*.labels: the Gemini gRPC request declares no `labels`",
            "gemini-grpc.gemini.generate_content.safetySettings: \
             the Gemini gRPC proto declares no HARM_CATEGORY_JAILBREAK",
        ]
    );
    assert_eq!(answers(&back), (refused, sent, listed));

    // A setting the proto declares is sent, read back or not.
    let declared = CompletionRequest::new("hi").push_opt(
        gemini::SAFETY_SETTINGS.on::<Grpc>(),
        SafetySetting::new(HarmCategory::Harassment, HarmBlockThreshold::Off),
    );
    assert!(model.check(&declared).is_ok());
}

/// A gRPC reply, read as the transport hands it over. There is no gRPC
/// recording: this is the Gemini API's recorded reply in
/// `rig-cassette/fixtures/cassettes/gemini/raw_capture_matrix/raw_exposes_forced_function_call.yaml`
/// without `usageMetadata.serviceTier`, which the proto does not declare.
#[test]
fn extras_read_a_grpc_reply() {
    let reply: proto::GenerateContentResponse = crate::rest::from_rest(serde_json::json!({
        "candidates": [{
            "content": {"parts": [{"functionCall": {"args": {"x": 2, "y": 3}, "name": "add"}}], "role": "model"},
            "finishMessage": "Model generated function call(s).",
            "finishReason": "STOP",
            "index": 0
        }],
        "modelVersion": "gemini-2.5-flash-lite",
        "responseId": "Ag7BauSXOKisz7IPlZS6iAg",
        "usageMetadata": {
            "candidatesTokenCount": 18,
            "promptTokenCount": 67,
            "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 67}],
            "totalTokenCount": 85
        }
    }))
    .expect("a proto reply");
    let response = crate::completion::tests::complete(reply).expect("the reply decodes");
    let extras = response
        .extras::<GeminiGrpcExt>()
        .expect("a gRPC reply has gRPC extras")
        .expect("the reply holds the extras' shape");
    assert_eq!(
        extras.model_version.as_deref(),
        Some("gemini-2.5-flash-lite")
    );
    assert_eq!(
        extras.response_id.as_deref(),
        Some("Ag7BauSXOKisz7IPlZS6iAg")
    );
    assert_eq!(
        extras.finish_message.as_deref(),
        Some("Model generated function call(s).")
    );
    let detail = extras
        .prompt_tokens_details
        .unwrap_or_default()
        .into_iter()
        .next()
        .expect("a prompt token detail");
    assert_eq!(detail.modality.as_deref(), Some("TEXT"));
    assert_eq!(detail.token_count, Some(67));
    assert!(
        response
            .extras::<rig_core::providers::gemini::extension::GeminiExt>()
            .is_none(),
        "a gRPC reply is not the Gemini API's"
    );
}

/// A grounded gRPC reply keeps its grounding metadata in the extras.
#[test]
fn extras_keep_the_grounding_metadata() {
    let reply: proto::GenerateContentResponse = crate::rest::from_rest(serde_json::json!({
        "candidates": [{
            "content": {"parts": [{"text": "Paris."}], "role": "model"},
            "finishReason": "STOP",
            "groundingMetadata": {
                "groundingChunks": [{"web": {"uri": "https://example.com/paris", "title": "Paris"}}],
                "groundingSupports": [{
                    "segment": {"startIndex": 0, "endIndex": 6, "text": "Paris."},
                    "groundingChunkIndices": [0]
                }]
            }
        }]
    }))
    .expect("a proto reply");
    let response = crate::completion::tests::complete(reply).expect("the reply decodes");
    let extras = response
        .extras::<GeminiGrpcExt>()
        .expect("a gRPC reply has gRPC extras")
        .expect("the reply holds the extras' shape");
    let grounding = extras.grounding_metadata.expect("grounding metadata");
    assert_eq!(
        grounding.grounding_chunks.map(|chunks| chunks.len()),
        Some(1)
    );
    assert_eq!(
        grounding.grounding_supports.map(|supports| supports.len()),
        Some(1)
    );
}
