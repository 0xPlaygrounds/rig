//! Each Gemini provider option reaches the body of the route that reads it.
//! These are unit tests: the request side is deterministic encoding, and a
//! recorded request with each option set does not exist. The extras are
//! read from recorded replies in the cassette targets.

use serde_json::{Map, Value, json};

use super::*;
use crate::completion::{
    CompletionRequest, GenerationOptions, OnUnsupported, ProviderOptions, Reasoning, ReplayTarget,
    ServiceTier, ToolDefinition,
};
use crate::error::ProviderError;
use crate::message::{ToolChoice, ToolName};
use crate::operation::Completion;
use crate::providers::gemini::completion::GenerateContent;
use crate::providers::gemini::interactions_api::{
    DEEP_RESEARCH_PREVIEW_04_2026, InteractionResume, InteractionSpeech, InteractionSpeechConfig,
    Interactions,
};
use crate::providers::gemini::{GeminiConfig, ImageSize};
use crate::test_utils::provider_extensions::extra_of;
use crate::wire::{Body, Mode, Operation, Wire};

/// The body `wire` sends for `request`, prepared as a model call prepares
/// it.
fn sent<W>(wire: &W, request: CompletionRequest) -> Result<Value, ProviderError>
where
    W: Wire<Op = Completion, Payload = crate::wire::Encoded>,
{
    let request = Completion::prepare(request, &wire.describe())?;
    let encoded = wire.encode(request, Mode::Unary)?;
    let Body::Bytes(bytes) = encoded.request.body() else {
        return Err(ProviderError::request("a Gemini body is JSON"));
    };
    Ok(serde_json::from_slice(bytes)?)
}

fn rest() -> GenerateContent {
    GenerateContent::new(GeminiConfig::new("k"), "gemini-2.5-flash")
}

fn interactions() -> Interactions {
    Interactions::new(GeminiConfig::new("k"), "gemini-2.5-flash")
}

/// A request carrying `options`.
fn with(options: &ProviderOptions) -> CompletionRequest {
    CompletionRequest::new("hi").provider_options(options.clone())
}

fn none() -> ProviderOptions {
    ProviderOptions::new()
}

/// The GenerateContent body for `options`.
fn generate(options: ProviderOptions) -> Value {
    sent(&rest(), with(&options)).expect("the body builds")
}

/// The Interactions body for `options`.
fn interact(options: ProviderOptions) -> Value {
    sent(&interactions(), with(&options)).expect("the body builds")
}

#[test]
fn store_reaches_generate_content_and_interactions() {
    let options = none().set(STORE, false);
    assert_eq!(generate(options.clone())["store"], json!(false));
    assert_eq!(interact(options)["store"], json!(false));
}

#[test]
fn labels_reach_generate_content_and_interactions() {
    let options = none().insert(LABELS, "team", "rig");
    assert_eq!(generate(options.clone())["labels"], json!({"team": "rig"}));
    assert_eq!(interact(options)["labels"], json!({"team": "rig"}));
}

#[test]
fn include_thoughts_joins_the_mapped_thinking_config() {
    let request =
        with(&none().set(INCLUDE_THOUGHTS, true)).reasoning(Reasoning::Budget { tokens: 1024 });
    let body = sent(&rest(), request).expect("the body builds");
    assert_eq!(
        body["generationConfig"]["thinkingConfig"],
        json!({"thinkingBudget": 1024, "includeThoughts": true})
    );
}

#[test]
fn generation_config_keys_land_in_generation_config() {
    let body = generate(
        none()
            .set(TOP_K, 40)
            .set(PRESENCE_PENALTY, 0.5)
            .set(FREQUENCY_PENALTY, -0.5)
            .set(RESPONSE_LOGPROBS, true)
            .set(LOGPROBS, 3)
            .set(CANDIDATE_COUNT, CandidateCount::One)
            .set(
                RESPONSE_MODALITIES,
                [ResponseModality::Text, ResponseModality::Image],
            )
            .set(MEDIA_RESOLUTION, MediaResolution::Low)
            .set(ENABLE_ENHANCED_CIVIC_ANSWERS, true),
    );
    let config = &body["generationConfig"];
    assert_eq!(config["topK"], json!(40));
    assert_eq!(config["presencePenalty"], json!(0.5));
    assert_eq!(config["frequencyPenalty"], json!(-0.5));
    assert_eq!(config["responseLogprobs"], json!(true));
    assert_eq!(config["logprobs"], json!(3));
    assert_eq!(config["candidateCount"], json!(1));
    assert_eq!(config["responseModalities"], json!(["TEXT", "IMAGE"]));
    assert_eq!(config["mediaResolution"], json!("MEDIA_RESOLUTION_LOW"));
    assert_eq!(config["enableEnhancedCivicAnswers"], json!(true));
}

#[test]
fn image_config_lands_in_generation_config() {
    let body = generate(
        none().set(
            IMAGE_CONFIG,
            ImageConfig::new()
                .aspect_ratio("16:9")
                .image_size(ImageSize::TwoK),
        ),
    );
    assert_eq!(
        body["generationConfig"]["imageConfig"],
        json!({"aspectRatio": "16:9", "imageSize": "2K"})
    );
}

#[test]
fn speech_config_lands_in_generation_config() {
    let body = generate(none().set(
        generate_content::SPEECH_CONFIG,
        SpeechConfig::voice("Kore").language_code("en-US"),
    ));
    assert_eq!(
        body["generationConfig"]["speechConfig"],
        json!({
            "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Kore"}},
            "languageCode": "en-US"
        })
    );
    let body = generate(none().set(
        generate_content::SPEECH_CONFIG,
        SpeechConfig::speakers([("Joe", "Kore"), ("Jane", "Puck")]),
    ));
    assert_eq!(
        body["generationConfig"]["speechConfig"],
        json!({"multiSpeakerVoiceConfig": {"speakerVoiceConfigs": [
            {"speaker": "Joe", "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Kore"}}},
            {"speaker": "Jane", "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Puck"}}}
        ]}})
    );
}

#[test]
fn generation_config_merges_with_the_request_fields() {
    let body =
        sent(&rest(), with(&none().set(TOP_K, 40)).temperature(0.0)).expect("the body builds");
    assert_eq!(
        body["generationConfig"],
        json!({"temperature": 0.0, "topK": 40})
    );
}

#[test]
fn safety_settings_replace_the_null() {
    let body = sent(&rest(), CompletionRequest::new("hi")).expect("the body builds");
    assert_eq!(body["safetySettings"], Value::Null);
    let body = generate(
        none()
            .push(
                generate_content::SAFETY_SETTINGS,
                SafetySetting::new(HarmCategory::Harassment, HarmBlockThreshold::BlockOnlyHigh),
            )
            .push(
                generate_content::SAFETY_SETTINGS,
                SafetySetting::new(HarmCategory::Jailbreak, HarmBlockThreshold::Off),
            ),
    );
    assert_eq!(
        body["safetySettings"],
        json!([
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_ONLY_HIGH"},
            {"category": "HARM_CATEGORY_JAILBREAK", "threshold": "OFF"}
        ])
    );
}

#[test]
fn agent_replaces_model() {
    let body = interact(none().set(AGENT, DEEP_RESEARCH_PREVIEW_04_2026));
    assert_eq!(body["agent"], json!("deep-research-preview-04-2026"));
    assert!(body.get("model").is_none(), "{body}");
}

#[test]
fn agent_config_lands_at_the_top() {
    let body = interact(
        none().set(
            AGENT_CONFIG,
            DeepResearchConfig::new()
                .thinking_summaries(ThinkingSummaries::Auto)
                .visualization(Visualization::Off)
                .collaborative_planning(true),
        ),
    );
    assert_eq!(
        body["agent_config"],
        json!({
            "type": "deep-research",
            "thinking_summaries": "auto",
            "visualization": "off",
            "collaborative_planning": true
        })
    );
    let body = interact(none().set(AGENT_CONFIG, DeepResearchConfig::new()));
    assert_eq!(body["agent_config"], json!({"type": "deep-research"}));
    let body = interact(none().set(AGENT_CONFIG, AgentConfig::Dynamic));
    assert_eq!(body["agent_config"], json!({"type": "dynamic"}));
}

#[test]
fn background_lands_at_the_top() {
    assert_eq!(
        interact(none().set(BACKGROUND, true))["background"],
        json!(true)
    );
}

#[test]
fn previous_interaction_id_lands_and_continues_stored() {
    let request = with(&none().set(PREVIOUS_INTERACTION_ID, "v1_abc"));
    assert!(interactions().continues_stored(&request));
    let body = sent(&interactions(), request).expect("the body builds");
    assert_eq!(body["previous_interaction_id"], json!("v1_abc"));
}

/// The same `SafetySetting` values, pushed one by one, are spelled by the
/// Interactions key's own encoder.
#[test]
fn safety_settings_land_snake_case() {
    let setting = SafetySetting::new(
        HarmCategory::HateSpeech,
        HarmBlockThreshold::BlockLowAndAbove,
    );
    let body = interact(none().push(interactions::SAFETY_SETTINGS, setting).push(
        interactions::SAFETY_SETTINGS,
        SafetySetting::new(HarmCategory::Jailbreak, HarmBlockThreshold::Off),
    ));
    assert_eq!(
        body["safety_settings"],
        json!([
            {"type": "hate_speech", "threshold": "block_low_and_above"},
            {"type": "jailbreak", "threshold": "off"}
        ])
    );
}

#[test]
fn thinking_summaries_land_in_generation_config() {
    let request = with(&none().set(THINKING_SUMMARIES, ThinkingSummaries::None)).temperature(0.0);
    let body = sent(&interactions(), request).expect("the body builds");
    assert_eq!(
        body["generation_config"],
        json!({"temperature": 0.0, "thinking_summaries": "none"})
    );
}

#[test]
fn speech_lands_in_generation_config() {
    let body = interact(none().set(
        interactions::SPEECH_CONFIG,
        InteractionSpeechConfig::voice(InteractionSpeech::voice("Kore").language("en-US")),
    ));
    assert_eq!(
        body["generation_config"]["speech_config"],
        json!([{"voice": "Kore", "language": "en-US"}])
    );
    let body = interact(none().set(
        interactions::SPEECH_CONFIG,
        InteractionSpeechConfig::speakers([("Joe", "Puck"), ("Jane", "Kore")]),
    ));
    assert_eq!(
        body["generation_config"]["speech_config"],
        json!({"speakers": [
            {"voice": "Puck", "speaker": "Joe"},
            {"voice": "Kore", "speaker": "Jane"}
        ]})
    );
}

/// Options that set every key of every section.
fn every_field() -> ProviderOptions {
    none()
        .set(INCLUDE_THOUGHTS, true)
        .set(TOP_K, 40)
        .set(PRESENCE_PENALTY, 0.5)
        .set(FREQUENCY_PENALTY, 0.5)
        .set(RESPONSE_LOGPROBS, true)
        .set(LOGPROBS, 2)
        .set(CANDIDATE_COUNT, CandidateCount::One)
        .set(RESPONSE_MODALITIES, [ResponseModality::Text])
        .set(IMAGE_CONFIG, ImageConfig::new().aspect_ratio("1:1"))
        .set(generate_content::SPEECH_CONFIG, SpeechConfig::voice("Kore"))
        .set(MEDIA_RESOLUTION, MediaResolution::High)
        .set(STORE, true)
        .insert(LABELS, "team", "rig")
        .set(ENABLE_ENHANCED_CIVIC_ANSWERS, true)
        .push(
            generate_content::SAFETY_SETTINGS,
            SafetySetting::new(HarmCategory::Harassment, HarmBlockThreshold::BlockNone),
        )
        .set(AGENT, DEEP_RESEARCH_PREVIEW_04_2026)
        .set(AGENT_CONFIG, AgentConfig::Dynamic)
        .set(BACKGROUND, true)
        .set(PREVIOUS_INTERACTION_ID, "v1_abc")
        .push(
            interactions::SAFETY_SETTINGS,
            SafetySetting::new(HarmCategory::Harassment, HarmBlockThreshold::BlockNone),
        )
        .set(THINKING_SUMMARIES, ThinkingSummaries::Auto)
        .set(
            interactions::SPEECH_CONFIG,
            InteractionSpeechConfig::voice(InteractionSpeech::voice("Kore")),
        )
}

#[test]
fn generate_content_fields_never_reach_interactions() {
    let options = none().set(TOP_K, 40).push(
        generate_content::SAFETY_SETTINGS,
        SafetySetting::new(HarmCategory::Harassment, HarmBlockThreshold::BlockNone),
    );
    let without = sent(&interactions(), CompletionRequest::new("hi")).expect("the body builds");
    assert_eq!(interact(options), without);
}

#[test]
fn interactions_fields_never_reach_generate_content() {
    let options = none()
        .set(BACKGROUND, true)
        .set(THINKING_SUMMARIES, ThinkingSummaries::Auto);
    let without = sent(&rest(), CompletionRequest::new("hi")).expect("the body builds");
    assert_eq!(generate(options), without);
}

#[test]
fn a_resumed_interaction_refuses_provider_options() {
    let wire = InteractionResume::new(GeminiConfig::new("k"), "v1_abc");
    let error = sent(&wire, with(&none().set(STORE, true)))
        .expect_err("a resumed interaction sends no body");
    assert!(error.to_string().contains("provider options"), "{error}");
}

#[test]
fn raw_generation_config_beats_typed() {
    let options = none().set(TOP_K, 40).set(PRESENCE_PENALTY, 0.5);
    let request = with(&options).additional_params(json!({"generationConfig": {"topK": 3}}));
    let body = sent(&rest(), request).expect("the body builds");
    assert_eq!(body["generationConfig"]["topK"], json!(3));
    assert_eq!(body["generationConfig"]["presencePenalty"], json!(0.5));
}

/// An agent's `generationConfig` entry survives a run that sets another
/// entry of it, two levels down.
#[test]
fn a_runs_generation_config_keeps_the_agents_entries() {
    let agent = none().set(INCLUDE_THOUGHTS, true).set(TOP_K, 40);
    let run = none()
        .set(TOP_K, 8)
        .set(MEDIA_RESOLUTION, MediaResolution::Low);
    let body = generate(agent.overlay(&run));
    assert_eq!(
        body["generationConfig"],
        json!({
            "thinkingConfig": {"includeThoughts": true},
            "topK": 8,
            "mediaResolution": "MEDIA_RESOLUTION_LOW"
        })
    );
}

/// Every JSON pointer to a non-null leaf of `value`; an array is a leaf.
fn leaves(value: &Value, at: String, into: &mut Vec<String>) {
    match value {
        Value::Object(fields) => {
            for (key, field) in fields {
                leaves(field, format!("{at}/{key}"), into);
            }
        }
        Value::Null => {}
        _ => into.push(at),
    }
}

/// Whether leaf pointers `a` and `b` name the same leaf, or one lies under
/// the other.
fn overlap(a: &str, b: &str) -> bool {
    a == b || a.starts_with(&format!("{b}/")) || b.starts_with(&format!("{a}/"))
}

/// The leaves `target`'s body gets from a request setting every field the
/// request and its generation options own.
fn reserved<W>(wire: &W) -> Vec<String>
where
    W: Wire<Op = Completion, Payload = crate::wire::Encoded>,
{
    let tool = ToolDefinition::new(
        ToolName::new("add").expect("tool name"),
        "Add",
        json!({"type": "object"}),
    );
    let options = GenerationOptions::default()
        .reasoning(Reasoning::Budget { tokens: 1024 })
        .service_tier(ServiceTier::Priority)
        .top_p(0.9)
        .seed(7)
        .stop(["x"])
        .on_unsupported(OnUnsupported::Ignore);
    let request = CompletionRequest::new("hi")
        .preamble("be brief")
        .temperature(0.5)
        .max_tokens(100)
        .tool(tool)
        .tool_choice(ToolChoice::Auto)
        .output_schema(schemars::json_schema!({"type": "object"}))
        .options(options);
    let body = sent(wire, request).expect("the body builds");
    let mut reserved = Vec::new();
    leaves(&body, String::new(), &mut reserved);
    reserved
}

/// The leaves a route gets from `options`: the shared section, then its
/// own.
fn provider_leaves(options: &ProviderOptions, api: &str) -> Vec<String> {
    let value = Value::Object(options.get::<GeminiExt>().unwrap_or_default());
    let mut merged = Map::new();
    for section in ["*", api] {
        if let Some(Value::Object(fields)) = value.get(section) {
            merged.extend(fields.clone());
        }
    }
    let mut leaves_of = Vec::new();
    leaves(&Value::Object(merged), String::new(), &mut leaves_of);
    leaves_of
}

#[test]
fn no_option_writes_a_reserved_leaf() {
    let options = every_field();
    for (api, reserved) in [
        (GENERATE_CONTENT, reserved(&rest())),
        (INTERACTIONS, reserved(&interactions())),
    ] {
        let provider = provider_leaves(&options, api);
        assert!(provider.len() > 3, "{api}: {provider:?}");
        for leaf in &provider {
            let clash = reserved.iter().find(|owned| overlap(leaf, owned));
            assert!(
                clash.is_none(),
                "{api}: {leaf} writes the reserved {clash:?}"
            );
        }
    }
}

#[test]
fn extras_read_a_generate_content_reply() {
    let raw = json!({
        "candidates": [{
            "content": {"role": "model", "parts": [{"text": "hi"}]},
            "finishReason": "STOP",
            "finishMessage": "done",
            "safetyRatings": [{"category": "HARM_CATEGORY_HARASSMENT", "probability": "NEGLIGIBLE"}],
            "citationMetadata": {"citationSources": [{"startIndex": 1, "endIndex": 5, "uri": "https://a"}]},
            "groundingMetadata": {
                "webSearchQueries": ["q"],
                "groundingChunks": [{"web": {"uri": "https://b", "title": "B"}}],
                "groundingSupports": [{"segment": {"startIndex": 0, "endIndex": 2, "text": "hi"}, "groundingChunkIndices": [0], "confidenceScores": [0.9]}]
            },
            "urlContextMetadata": {"urlMetadata": [{"retrievedUrl": "https://c", "urlRetrievalStatus": "URL_RETRIEVAL_STATUS_SUCCESS"}]},
            "avgLogprobs": -0.5,
            "logprobsResult": {"chosenCandidates": [{"token": "hi", "logProbability": -0.5}]}
        }],
        "promptFeedback": {"blockReason": "SAFETY"},
        "modelVersion": "gemini-2.5-flash",
        "responseId": "r1",
        "usageMetadata": {"serviceTier": "standard", "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 3}]}
    });
    let reply = on(GENERATE_CONTENT, raw);
    assert_eq!(
        extra_of(&reply, reply::MODEL_VERSION).as_deref(),
        Some("gemini-2.5-flash")
    );
    assert_eq!(extra_of(&reply, reply::RESPONSE_ID).as_deref(), Some("r1"));
    assert_eq!(
        extra_of(&reply, reply::SERVICE_TIER).as_deref(),
        Some("standard")
    );
    assert_eq!(
        extra_of(&reply, reply::FINISH_MESSAGE).as_deref(),
        Some("done")
    );
    assert_eq!(extra_of(&reply, reply::AVG_LOGPROBS), Some(-0.5));
    assert_eq!(
        extra_of(&reply, reply::PROMPT_FEEDBACK)
            .and_then(|feedback| feedback.block_reason)
            .as_deref(),
        Some("SAFETY")
    );
    let ratings = extra_of(&reply, reply::SAFETY_RATINGS).unwrap_or_default();
    assert_eq!(
        ratings.first().and_then(|r| r.probability.as_deref()),
        Some("NEGLIGIBLE")
    );
    let sources = extra_of(&reply, reply::CITATION_METADATA)
        .and_then(|m| m.citation_sources)
        .unwrap_or_default();
    assert_eq!(sources.first().and_then(|s| s.end_index), Some(5));
    let grounding = extra_of(&reply, reply::GROUNDING_METADATA).expect("grounding");
    assert_eq!(grounding.web_search_queries, Some(vec!["q".to_owned()]));
    let url = extra_of(&reply, reply::URL_CONTEXT_METADATA)
        .and_then(|m| m.url_metadata)
        .unwrap_or_default();
    assert_eq!(
        url.first().and_then(|u| u.retrieved_url.as_deref()),
        Some("https://c")
    );
    let chosen = extra_of(&reply, reply::LOGPROBS_RESULT)
        .and_then(|r| r.chosen_candidates)
        .unwrap_or_default();
    assert_eq!(chosen.first().and_then(|c| c.token.as_deref()), Some("hi"));
    assert_eq!(extra_of(&reply, reply::ID), None);
    assert_eq!(extra_of(&reply, reply::INTERACTION_SERVICE_TIER), None);
}

/// A reply of `api` from the Gemini API, with `raw` as its document.
fn on(api: &'static str, raw: Value) -> crate::completion::CompletionResponse {
    crate::completion::CompletionResponse::new(
        Vec::new(),
        crate::completion::Usage::new(),
        crate::message::Origin::new(api, GeminiExt::PROVIDER, "gemini-2.5-flash"),
        raw,
    )
}

/// The value `key` reads from `reply`.
#[test]
fn extras_read_none_on_another_api() {
    let raw = json!({"modelVersion": "m", "id": "i"});
    assert_eq!(
        extra_of(&on("openai.chat", raw.clone()), reply::MODEL_VERSION),
        None
    );
    assert_eq!(
        extra_of(&on(GENERATE_CONTENT, raw.clone()), reply::ID),
        None
    );
    assert_eq!(
        extra_of(&on(INTERACTIONS, raw), reply::ID).as_deref(),
        Some("i")
    );
}

/// A mistyped field is refused, never read as stating nothing; a field of
/// a later candidate, or under a parent of another type, is not read.
#[test]
fn extras_refuse_a_mistyped_field() {
    for (raw, refused) in [
        (json!({"modelVersion": {}}), true),
        (json!({"candidates": [{"finishMessage": 7}]}), true),
        (json!({"usageMetadata": {"serviceTier": 7}}), true),
        (json!({"candidates": [null]}), false),
        (json!({"candidates": [{}, {"finishMessage": []}]}), false),
        (json!({"usageMetadata": "x"}), false),
    ] {
        let reply = on(GENERATE_CONTENT, raw.clone());
        let results = [
            reply.extra(reply::MODEL_VERSION),
            reply.extra(reply::FINISH_MESSAGE),
            reply.extra(reply::SERVICE_TIER),
        ];
        assert_eq!(results.iter().any(Result::is_err), refused, "{raw}");
    }
    let reply = on(
        INTERACTIONS,
        json!({"usage": {"grounding_tool_count": "x"}}),
    );
    assert!(reply.extra(reply::GROUNDING_TOOL_COUNT).is_err());
}

#[test]
fn an_empty_list_reads_none_as_reply_field_documents() {
    let reply = on(
        GENERATE_CONTENT,
        json!({
            "candidates": [{"safetyRatings": []}],
            "usageMetadata": {"promptTokensDetails": []}
        }),
    );
    assert_eq!(extra_of(&reply, reply::PROMPT_TOKENS_DETAILS), None);
    assert_eq!(extra_of(&reply, reply::SAFETY_RATINGS), None);
}
