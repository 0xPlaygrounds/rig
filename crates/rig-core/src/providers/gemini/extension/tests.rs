use serde_json::{Map, Value, json};

use super::*;
use crate::completion::{
    CompletionRequest, GenerationOptions, OnUnsupported, ProviderOptions, Reasoning, ReplayTarget,
    ServiceTier, ToolDefinition,
};
use crate::message::{ToolChoice, ToolName};
use crate::operation::Completion;
use crate::providers::gemini::interactions_api::{
    DEEP_RESEARCH_PREVIEW_04_2026, InteractionResume, InteractionSpeech, InteractionSpeechConfig,
};
use crate::providers::gemini::tests::{interactions as interactions_for, rest as rest_for, sent};
use crate::providers::gemini::{GeminiConfig, ImageSize};
use crate::test_utils::provider_extensions::extra_of;
use crate::wire::Wire;

const MODEL: &str = "gemini-2.5-flash";

fn rest() -> crate::providers::gemini::completion::GenerateContent {
    rest_for(MODEL)
}

fn interactions() -> crate::providers::gemini::interactions_api::Interactions {
    interactions_for(MODEL)
}

fn with(options: &ProviderOptions) -> CompletionRequest {
    CompletionRequest::new("hi").provider_options(options.clone())
}

fn none() -> ProviderOptions {
    ProviderOptions::new()
}

fn generate(options: ProviderOptions) -> Value {
    sent(&rest(), with(&options)).expect("the body builds")
}

fn interact(options: ProviderOptions) -> Value {
    sent(&interactions(), with(&options)).expect("the body builds")
}

#[test]
fn generate_content_options_land_where_expected() {
    assert_eq!(
        sent(&rest(), CompletionRequest::new("hi")).expect("builds")["safetySettings"],
        Value::Null
    );

    let cases: [(&str, CompletionRequest, &str, Value); 7] = [
        (
            "store",
            with(&none().set(STORE, false)),
            "/store",
            json!(false),
        ),
        (
            "labels",
            with(&none().insert(LABELS, "team", "rig")),
            "/labels",
            json!({"team": "rig"}),
        ),
        (
            "include_thoughts joins thinkingConfig",
            with(&none().set(INCLUDE_THOUGHTS, true)).reasoning(Reasoning::Budget { tokens: 1024 }),
            "/generationConfig/thinkingConfig",
            json!({"thinkingBudget": 1024, "includeThoughts": true}),
        ),
        (
            "generation_config merges with temperature",
            with(&none().set(TOP_K, 40)).temperature(0.0),
            "/generationConfig",
            json!({"temperature": 0.0, "topK": 40}),
        ),
        (
            "image_config",
            with(
                &none().set(
                    IMAGE_CONFIG,
                    ImageConfig::new()
                        .aspect_ratio("16:9")
                        .image_size(ImageSize::TwoK),
                ),
            ),
            "/generationConfig/imageConfig",
            json!({"aspectRatio": "16:9", "imageSize": "2K"}),
        ),
        (
            "speech_config voice",
            with(&none().set(
                generate_content::SPEECH_CONFIG,
                SpeechConfig::voice("Kore").language_code("en-US"),
            )),
            "/generationConfig/speechConfig",
            json!({"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Kore"}}, "languageCode": "en-US"}),
        ),
        (
            "speech_config speakers",
            with(&none().set(
                generate_content::SPEECH_CONFIG,
                SpeechConfig::speakers([("Joe", "Kore"), ("Jane", "Puck")]),
            )),
            "/generationConfig/speechConfig",
            json!({"multiSpeakerVoiceConfig": {"speakerVoiceConfigs": [
                {"speaker": "Joe", "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Kore"}}},
                {"speaker": "Jane", "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Puck"}}}
            ]}}),
        ),
    ];
    for (label, request, pointer, expected) in cases {
        let body = sent(&rest(), request).expect("the body builds");
        assert_eq!(body.pointer(pointer), Some(&expected), "{label}: {body}");
    }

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
            .set(ENABLE_ENHANCED_CIVIC_ANSWERS, true)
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
        body["generationConfig"],
        json!({
            "topK": 40, "presencePenalty": 0.5, "frequencyPenalty": -0.5,
            "responseLogprobs": true, "logprobs": 3, "candidateCount": 1,
            "responseModalities": ["TEXT", "IMAGE"],
            "mediaResolution": "MEDIA_RESOLUTION_LOW",
            "enableEnhancedCivicAnswers": true,
        })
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
fn interactions_options_land_where_expected() {
    let agent_body = interact(none().set(AGENT, DEEP_RESEARCH_PREVIEW_04_2026));
    assert_eq!(agent_body["agent"], json!("deep-research-preview-04-2026"));
    assert!(agent_body.get("model").is_none(), "{agent_body}");

    let prev = with(&none().set(PREVIOUS_INTERACTION_ID, "v1_abc"));
    assert!(interactions().continues_stored(&prev));
    assert_eq!(
        sent(&interactions(), prev).expect("builds")["previous_interaction_id"],
        json!("v1_abc")
    );

    let cases: [(&str, CompletionRequest, &str, Value); 10] = [
        (
            "store",
            with(&none().set(STORE, false)),
            "/store",
            json!(false),
        ),
        (
            "labels",
            with(&none().insert(LABELS, "team", "rig")),
            "/labels",
            json!({"team": "rig"}),
        ),
        (
            "background",
            with(&none().set(BACKGROUND, true)),
            "/background",
            json!(true),
        ),
        (
            "deep research full",
            with(
                &none().set(
                    AGENT_CONFIG,
                    DeepResearchConfig::new()
                        .thinking_summaries(ThinkingSummaries::Auto)
                        .visualization(Visualization::Off)
                        .collaborative_planning(true),
                ),
            ),
            "/agent_config",
            json!({"type": "deep-research", "thinking_summaries": "auto", "visualization": "off", "collaborative_planning": true}),
        ),
        (
            "deep research empty",
            with(&none().set(AGENT_CONFIG, DeepResearchConfig::new())),
            "/agent_config",
            json!({"type": "deep-research"}),
        ),
        (
            "dynamic agent",
            with(&none().set(AGENT_CONFIG, AgentConfig::Dynamic)),
            "/agent_config",
            json!({"type": "dynamic"}),
        ),
        (
            "safety settings snake_case",
            with(
                &none()
                    .push(
                        interactions::SAFETY_SETTINGS,
                        SafetySetting::new(
                            HarmCategory::HateSpeech,
                            HarmBlockThreshold::BlockLowAndAbove,
                        ),
                    )
                    .push(
                        interactions::SAFETY_SETTINGS,
                        SafetySetting::new(HarmCategory::Jailbreak, HarmBlockThreshold::Off),
                    ),
            ),
            "/safety_settings",
            json!([
                {"type": "hate_speech", "threshold": "block_low_and_above"},
                {"type": "jailbreak", "threshold": "off"}
            ]),
        ),
        (
            "thinking_summaries merges",
            with(&none().set(THINKING_SUMMARIES, ThinkingSummaries::None)).temperature(0.0),
            "/generation_config",
            json!({"temperature": 0.0, "thinking_summaries": "none"}),
        ),
        (
            "speech voice",
            with(&none().set(
                interactions::SPEECH_CONFIG,
                InteractionSpeechConfig::voice(InteractionSpeech::voice("Kore").language("en-US")),
            )),
            "/generation_config/speech_config",
            json!([{"voice": "Kore", "language": "en-US"}]),
        ),
        (
            "speech speakers",
            with(&none().set(
                interactions::SPEECH_CONFIG,
                InteractionSpeechConfig::speakers([("Joe", "Puck"), ("Jane", "Kore")]),
            )),
            "/generation_config/speech_config",
            json!({"speakers": [{"voice": "Puck", "speaker": "Joe"}, {"voice": "Kore", "speaker": "Jane"}]}),
        ),
    ];
    for (label, request, pointer, expected) in cases {
        let body = sent(&interactions(), request).expect("the body builds");
        assert_eq!(body.pointer(pointer), Some(&expected), "{label}: {body}");
    }
}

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
fn route_isolation_precedence_and_overlay() {
    let gc_only = none().set(TOP_K, 40).push(
        generate_content::SAFETY_SETTINGS,
        SafetySetting::new(HarmCategory::Harassment, HarmBlockThreshold::BlockNone),
    );
    assert_eq!(
        interact(gc_only),
        sent(&interactions(), CompletionRequest::new("hi")).expect("builds")
    );

    let int_only = none()
        .set(BACKGROUND, true)
        .set(THINKING_SUMMARIES, ThinkingSummaries::Auto);
    assert_eq!(
        generate(int_only),
        sent(&rest(), CompletionRequest::new("hi")).expect("builds")
    );

    let resume = InteractionResume::new(GeminiConfig::new("k"), "v1_abc");
    let err = sent(&resume, with(&none().set(STORE, true))).expect_err("resumed sends no body");
    assert!(err.to_string().contains("provider options"), "{err}");

    let raw_req = with(&none().set(TOP_K, 40).set(PRESENCE_PENALTY, 0.5))
        .additional_params(json!({"generationConfig": {"topK": 3}}));
    let raw_body = sent(&rest(), raw_req).expect("builds");
    assert_eq!(raw_body["generationConfig"]["topK"], json!(3));
    assert_eq!(raw_body["generationConfig"]["presencePenalty"], json!(0.5));

    let agent = none().set(INCLUDE_THOUGHTS, true).set(TOP_K, 40);
    let run = none()
        .set(TOP_K, 8)
        .set(MEDIA_RESOLUTION, MediaResolution::Low);
    assert_eq!(
        generate(agent.overlay(&run))["generationConfig"],
        json!({"thinkingConfig": {"includeThoughts": true}, "topK": 8, "mediaResolution": "MEDIA_RESOLUTION_LOW"})
    );
}

fn leaves(value: &Value, at: String, into: &mut Vec<String>) {
    match value {
        Value::Object(fields) => fields
            .iter()
            .for_each(|(k, v)| leaves(v, format!("{at}/{k}"), into)),
        Value::Null => {}
        _ => into.push(at),
    }
}

fn overlap(a: &str, b: &str) -> bool {
    a == b || a.starts_with(&format!("{b}/")) || b.starts_with(&format!("{a}/"))
}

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
    let mut out = Vec::new();
    leaves(&body, String::new(), &mut out);
    out
}

fn provider_leaves(options: &ProviderOptions, api: &str) -> Vec<String> {
    let value = Value::Object(options.get::<GeminiExt>().unwrap_or_default());
    let mut merged = Map::new();
    for section in ["*", api] {
        if let Some(Value::Object(fields)) = value.get(section) {
            merged.extend(fields.clone());
        }
    }
    let mut out = Vec::new();
    leaves(&Value::Object(merged), String::new(), &mut out);
    out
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

fn on(api: &'static str, raw: Value) -> crate::completion::CompletionResponse {
    crate::completion::CompletionResponse::new(
        Vec::new(),
        crate::completion::Usage::new(),
        crate::message::Origin::new(api, GeminiExt::PROVIDER, MODEL),
        raw,
    )
}

#[test]
fn extras_read_a_generate_content_reply() {
    let reply = on(
        GENERATE_CONTENT,
        json!({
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
            "modelVersion": MODEL,
            "responseId": "r1",
            "usageMetadata": {"serviceTier": "standard", "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 3}]}
        }),
    );
    assert_eq!(
        extra_of(&reply, reply::MODEL_VERSION).as_deref(),
        Some(MODEL)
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
            .and_then(|f| f.block_reason)
            .as_deref(),
        Some("SAFETY")
    );
    assert_eq!(
        extra_of(&reply, reply::SAFETY_RATINGS)
            .unwrap_or_default()
            .first()
            .and_then(|r| r.probability.as_deref()),
        Some("NEGLIGIBLE")
    );
    assert_eq!(
        extra_of(&reply, reply::CITATION_METADATA)
            .and_then(|m| m.citation_sources)
            .unwrap_or_default()
            .first()
            .and_then(|s| s.end_index),
        Some(5)
    );
    assert_eq!(
        extra_of(&reply, reply::GROUNDING_METADATA)
            .expect("grounding")
            .web_search_queries,
        Some(vec!["q".to_owned()])
    );
    assert_eq!(
        extra_of(&reply, reply::URL_CONTEXT_METADATA)
            .and_then(|m| m.url_metadata)
            .unwrap_or_default()
            .first()
            .and_then(|u| u.retrieved_url.as_deref()),
        Some("https://c")
    );
    assert_eq!(
        extra_of(&reply, reply::LOGPROBS_RESULT)
            .and_then(|r| r.chosen_candidates)
            .unwrap_or_default()
            .first()
            .and_then(|c| c.token.as_deref()),
        Some("hi")
    );
    assert_eq!(extra_of(&reply, reply::ID), None);
    assert_eq!(extra_of(&reply, reply::INTERACTION_SERVICE_TIER), None);
}

#[test]
fn extras_api_scoping_type_errors_and_empty_lists() {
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

    for (raw, refused) in [
        (json!({"modelVersion": {}}), true),
        (json!({"candidates": [{"finishMessage": 7}]}), true),
        (json!({"usageMetadata": {"serviceTier": 7}}), true),
        (json!({"candidates": [null]}), false),
        (json!({"candidates": [{}, {"finishMessage": []}]}), false),
        (json!({"usageMetadata": "x"}), false),
    ] {
        let reply = on(GENERATE_CONTENT, raw.clone());
        let errs = [
            reply.extra(reply::MODEL_VERSION),
            reply.extra(reply::FINISH_MESSAGE),
            reply.extra(reply::SERVICE_TIER),
        ];
        assert_eq!(errs.iter().any(Result::is_err), refused, "{raw}");
    }
    assert!(
        on(
            INTERACTIONS,
            json!({"usage": {"grounding_tool_count": "x"}})
        )
        .extra(reply::GROUNDING_TOOL_COUNT)
        .is_err()
    );

    let empty = on(
        GENERATE_CONTENT,
        json!({"candidates": [{"safetyRatings": []}], "usageMetadata": {"promptTokensDetails": []}}),
    );
    assert_eq!(extra_of(&empty, reply::PROMPT_TOKENS_DETAILS), None);
    assert_eq!(extra_of(&empty, reply::SAFETY_RATINGS), None);
}
