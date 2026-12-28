//! OpenAI's Chat keys as the bodies they encode to, its sections as they
//! serialize, and its extras read from a recorded Chat reply and from built
//! Responses bodies. The encoder tests are unit tests because no recording
//! sends typed provider options; the recorded Responses replies are read in
//! the Responses wire's tests.

use serde_json::{Value, json};

use super::*;
use crate::completion::{CompletionRequest, OnUnsupported, ProviderOptions, Reasoning, Supports};
use crate::providers::openai::completion::{GPT_4_1_MINI, GPT_6_SOL};
use crate::providers::openai::wire::{OPENAI, OpenAIConfig};
use crate::test_utils::TraceCapture;
use crate::test_utils::provider_extensions::extra_of;
use crate::test_utils::provider_extensions::{
    assert_keys_reserve_no_leaf, body_of, encoded_body, recorded_reply, reply_of,
};
use crate::wire::Mode;

fn chat_wire(model: &str) -> crate::providers::openai::wire::Chat {
    OpenAIConfig::with_key(&OPENAI, "key").chat(model)
}

fn body(options: ProviderOptions) -> Value {
    body_of(&chat_wire(GPT_4_1_MINI), options)
}

fn request(options: ProviderOptions) -> CompletionRequest {
    CompletionRequest::new("hi").provider_options(options)
}

#[test]
fn logit_bias_lands_under_logit_bias() {
    let body = body(
        ProviderOptions::new()
            .insert(LOGIT_BIAS, 50256, -100)
            .insert(LOGIT_BIAS, 13, 5),
    );
    assert_eq!(body["logit_bias"], json!({"13": 5, "50256": -100}));
}

#[test]
fn prediction_lands_as_content_prediction() {
    let body = body(ProviderOptions::new().set(PREDICTION, Prediction::content("fn main() {}")));
    assert_eq!(
        body["prediction"],
        json!({"type": "content", "content": "fn main() {}"})
    );
}

#[test]
fn scalars_land_at_top_level() {
    let body = body(
        ProviderOptions::new()
            .set(LOGPROBS, true)
            .set(chat::TOP_LOGPROBS, 5)
            .set(FREQUENCY_PENALTY, 0.5)
            .set(PRESENCE_PENALTY, -0.5)
            .set(MODALITIES, [Modality::Text, Modality::Audio])
            .set(AUDIO, AudioOutput::new("alloy", AudioFormat::Pcm16)),
    );
    assert_eq!(body["logprobs"], true);
    assert_eq!(body["top_logprobs"], 5);
    assert_eq!(body["frequency_penalty"], 0.5);
    assert_eq!(body["presence_penalty"], -0.5);
    assert_eq!(body["modalities"], json!(["text", "audio"]));
    assert_eq!(body["audio"], json!({"voice": "alloy", "format": "pcm16"}));
}

#[test]
fn web_search_options_land_at_top_level() {
    let options = WebSearchOptions::new()
        .search_context_size(SearchContextSize::Low)
        .user_location(
            ApproximateLocation::new()
                .city("Paris")
                .country("FR")
                .region("Ile-de-France")
                .timezone("Europe/Paris"),
        );
    let body = body(ProviderOptions::new().set(WEB_SEARCH_OPTIONS, options));
    assert_eq!(
        body["web_search_options"],
        json!({
            "search_context_size": "low",
            "user_location": {
                "type": "approximate",
                "approximate": {
                    "city": "Paris",
                    "country": "FR",
                    "region": "Ile-de-France",
                    "timezone": "Europe/Paris"
                }
            }
        })
    );
}

/// OpenAI defaults to Responses: the Chat section is skipped there, with a
/// debug event and no warning.
#[test]
fn the_chat_section_is_not_sent_on_responses() {
    let wire = OpenAIConfig::with_key(&OPENAI, "key").responses(GPT_4_1_MINI);
    let capture = TraceCapture::default();
    let body = tracing::subscriber::with_default(capture.subscriber(), || {
        body_of(&wire, ProviderOptions::new().set(LOGPROBS, true))
    });
    assert!(body.get("logprobs").is_none(), "{body}");
    assert!(capture.warnings().is_empty(), "{:?}", capture.warnings());
}

/// Raw `additional_params` rank above typed options.
#[test]
fn raw_additional_params_beat_typed_options() {
    let request = CompletionRequest::new("hi")
        .opt(FREQUENCY_PENALTY, 0.5)
        .additional_params(json!({"frequency_penalty": 1.0}));
    let body = encoded_body(&chat_wire(GPT_4_1_MINI), request, Mode::Unary)
        .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(body["frequency_penalty"], 1.0);
}

/// The final-body check sees typed fields too: GPT-6 Sol reasons by
/// default and then takes no `logprobs`, until reasoning is off.
#[test]
fn typed_logprobs_on_gpt_6_while_reasoning_fail_the_body_check() {
    let options = ProviderOptions::new().set(LOGPROBS, true);
    let strict = request(options.clone()).reasoning(crate::completion::Effort::Medium);
    let error = encoded_body(&chat_wire(GPT_6_SOL), strict, Mode::Unary)
        .err()
        .map(|error| error.to_string())
        .unwrap_or_default();
    assert!(error.contains("`logprobs`"), "{error}");
    let lenient = request(options.clone()).on_unsupported(OnUnsupported::Ignore);
    let body = encoded_body(&chat_wire(GPT_6_SOL), lenient, Mode::Unary)
        .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(
        body.get("logprobs"),
        None,
        "a typed field is left out: {body}"
    );
    let unset = encoded_body(&chat_wire(GPT_6_SOL), request(options.clone()), Mode::Unary)
        .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(unset["logprobs"], true, "no option set: sent as built");
    let off = request(options)
        .reasoning(Reasoning::Off)
        .on_unsupported(OnUnsupported::Error);
    let body = encoded_body(&chat_wire(GPT_6_SOL), off, Mode::Unary)
        .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(body["logprobs"], true);
}

#[test]
fn no_option_writes_a_leaf_the_request_or_a_mapped_option_owns() {
    let options = ProviderOptions::new()
        .insert(LOGIT_BIAS, 1, 1)
        .set(PREDICTION, Prediction::content("p"))
        .set(LOGPROBS, true)
        .set(chat::TOP_LOGPROBS, 1)
        .set(FREQUENCY_PENALTY, 0.1)
        .set(PRESENCE_PENALTY, 0.1)
        .set(MODALITIES, [Modality::Text])
        .set(AUDIO, AudioOutput::new("alloy", AudioFormat::Mp3))
        .set(
            WEB_SEARCH_OPTIONS,
            WebSearchOptions::new().search_context_size(SearchContextSize::High),
        );
    assert_keys_reserve_no_leaf(
        &[
            chat_wire(GPT_4_1_MINI),
            chat_wire("gpt-5.6"),
            chat_wire(GPT_6_SOL),
        ],
        OpenAiExt::PROVIDER,
        &options,
    );
}

#[tokio::test]
async fn chat_extras_from_a_unary_recording() {
    let reply = reply_of(
        chat_wire("gpt-5-mini"),
        recorded_reply("openai", "corpus_matrix_chat/output_tool_thinking", 0),
    )
    .await;
    assert_eq!(
        extra_of(&reply, reply::SERVICE_TIER).as_deref(),
        Some("default")
    );
    assert_eq!(extra_of(&reply, reply::SYSTEM_FINGERPRINT), None);
    let completion = extra_of(&reply, reply::COMPLETION_TOKENS_DETAILS).unwrap_or_default();
    assert_eq!(completion.reasoning_tokens, Some(64));
    assert_eq!(completion.accepted_prediction_tokens, Some(0));
    let prompt = extra_of(&reply, reply::PROMPT_TOKENS_DETAILS).unwrap_or_default();
    assert_eq!(prompt.cached_tokens, Some(0));
    assert_eq!(prompt.audio_tokens, Some(0));
    assert_eq!(extra_of(&reply, reply::REASONING_EFFORT), None);
}

/// The shared keys serialize under `"*"`, and no section is sent for a
/// route the options leave empty.
#[test]
fn the_shared_section_serializes_under_the_shared_key() {
    let entry = ProviderOptions::new()
        .set(STORE, false)
        .insert(METADATA, "tenant", "acme")
        .set(PROMPT_CACHE_KEY, "k1")
        .set(SAFETY_IDENTIFIER, "u-1");
    assert_eq!(
        serde_json::to_value(entry.get::<OpenAiExt>()).expect("the sections serialize"),
        json!({"*": {
            "store": false,
            "metadata": {"tenant": "acme"},
            "prompt_cache_key": "k1",
            "safety_identifier": "u-1"
        }})
    );
}

/// A compatible server's text `reasoning` gives no reasoning fields rather
/// than failing a read.
#[test]
fn a_text_reasoning_reads_as_no_reasoning() {
    let reply = crate::completion::CompletionResponse::new(
        Vec::new(),
        crate::completion::Usage::new(),
        crate::message::Origin::new("openai.responses", OpenAiExt::PROVIDER, "gpt-5"),
        json!({"reasoning": "thought about it", "service_tier": "flex", "output": []}),
    );
    assert_eq!(
        extra_of(&reply, reply::SERVICE_TIER).as_deref(),
        Some("flex")
    );
    assert_eq!(extra_of(&reply, reply::REASONING_EFFORT), None);
    assert_eq!(extra_of(&reply, reply::PHASES), None);
}

/// An `output` that is not a list fails the phases read; a list with no
/// message reads `None`.
#[test]
fn phases_fail_on_an_output_that_is_not_a_list() {
    use crate::test_utils::provider_extensions::raw_reply;

    let mistyped = raw_reply("openai.responses", "openai", json!({"output": {}}));
    assert!(mistyped.extra(reply::PHASES).is_err());
    let reasoning = raw_reply(
        "openai.responses",
        "openai",
        json!({"output": [{"type": "reasoning"}]}),
    );
    assert!(matches!(reasoning.extra(reply::PHASES), Ok(None)));
}

/// A stream's `raw` is the unary document, so the extras of the recorded
/// stream equal those of the recorded unary answer of the same prompt.
#[tokio::test]
async fn chat_extras_read_alike_from_a_recorded_stream() {
    use crate::test_utils::provider_extensions::{recorded_reply, streamed_reply_of};

    let fields = |reply: crate::completion::CompletionResponse| {
        (
            extra_of(&reply, reply::SERVICE_TIER),
            extra_of(&reply, reply::SYSTEM_FINGERPRINT),
            extra_of(&reply, reply::PROMPT_TOKENS_DETAILS),
            extra_of(&reply, reply::COMPLETION_TOKENS_DETAILS),
            extra_of(&reply, reply::ANNOTATIONS),
        )
    };
    let streamed = fields(
        streamed_reply_of(
            chat_wire("gpt-4.1-nano"),
            recorded_reply(
                "openai",
                "raw_stream_capture_matrix/chat_stream_raw_round_trips_typed",
                0,
            ),
        )
        .await,
    );
    let unary = fields(
        reply_of(
            chat_wire("gpt-4.1-nano"),
            recorded_reply("openai", "raw_capture_matrix/chat_raw_round_trips_typed", 0),
        )
        .await,
    );
    assert_eq!(streamed, unary);
    assert_eq!(streamed.0.as_deref(), Some("default"));
}

/// A gateway that speaks OpenAI's Chat format under its own key.
struct GatewayExt;

impl ProviderExtension for GatewayExt {
    const PROVIDER: &'static str = "gateway";
}

impl Supports<OpenAiChat> for GatewayExt {
    const SECTION: &'static str = "openai.chat";
}

/// A caller names the key and, for another provider, the provider's
/// marker: one section, two sections of one provider, and the same key
/// under Azure's and a gateway's key.
#[test]
fn a_caller_names_the_key_and_the_marker() {
    use crate::providers::azure::extension::AzureExt;
    let options = |request: CompletionRequest| {
        let entry = |provider| request.provider_options.sections(provider);
        json!({
            "openai": entry("openai"),
            "azure.openai": entry("azure.openai"),
            "gateway": entry("gateway"),
        })
    };
    let detailed = json!({"reasoning": {"summary": "detailed"}});

    let one = CompletionRequest::new("hi").opt(REASONING_SUMMARY, ReasoningSummary::Detailed);
    assert_eq!(
        options(one),
        json!({"openai": {"openai.responses": detailed}, "azure.openai": null, "gateway": null})
    );
    let azure = CompletionRequest::new("hi").opt(LOGPROBS.on::<AzureExt>(), true);
    assert_eq!(
        options(azure),
        json!({"openai": null, "azure.openai": {"openai.chat": {"logprobs": true}}, "gateway": null})
    );
    let two = CompletionRequest::new("hi")
        .opt(STORE, false)
        .opt(REASONING_SUMMARY, ReasoningSummary::Detailed)
        .opt(LOGPROBS.on::<GatewayExt>(), true);
    assert_eq!(
        options(two),
        json!({
            "openai": {"*": {"store": false}, "openai.responses": detailed},
            "azure.openai": null,
            "gateway": {"openai.chat": {"logprobs": true}},
        })
    );
}
