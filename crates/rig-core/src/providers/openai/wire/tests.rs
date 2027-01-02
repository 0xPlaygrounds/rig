//! The provider configuration and the dialect table.

use super::*;
use crate::wire::secret::tests::a_config_reloads_without_its_credential;

/// A recorded request (`"when"`) or reply (`"then"`) body from a cassette
/// under `crates/rig-cassette/fixtures/cassettes/openai/`.
///
/// Hand-rolled rather than YAML-parsed because `serde_yaml` is not a
/// dev-dependency of this crate, and a cassette is never edited: the two
/// scalar forms the recorder emits — a single-quoted one-liner for a JSON
/// body, a `|+` literal block for an SSE body — are the whole grammar.
pub(super) fn recorded(section: &str, relative: &str) -> String {
    let root = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../rig-cassette/fixtures/cassettes/openai/"
    );
    let text = std::fs::read_to_string(format!("{root}{relative}"))
        .unwrap_or_else(|error| panic!("cassette {relative} is readable: {error}"));
    let (when, then) = text
        .split_once("\nthen:\n")
        .unwrap_or_else(|| panic!("cassette {relative} has a `then:` section"));
    let scope = if section == "when" { when } else { then };
    let mut lines = scope.lines();
    let body = lines
        .by_ref()
        .find(|line| line.trim_start().starts_with("body:"))
        .and_then(|line| line.split_once("body:"))
        .map(|(_, rest)| rest.trim())
        .unwrap_or_else(|| panic!("cassette {relative} names a {section} body"));
    if let Some(quoted) = body.strip_prefix('\'').and_then(|b| b.strip_suffix('\'')) {
        return quoted.replace("''", "'");
    }
    // A `|`/`|+` literal block: every following line is indented by four
    // spaces, and the block ends at the first line indented less than that.
    let mut block = String::new();
    for line in lines {
        if !line.is_empty() && !line.starts_with("    ") {
            break;
        }
        block.push_str(line.get(4..).unwrap_or_default());
        block.push('\n');
    }
    block
}

/// The recorded body, parsed as JSON.
pub(super) fn recorded_json(section: &str, relative: &str) -> serde_json::Value {
    serde_json::from_str(&recorded(section, relative))
        .unwrap_or_else(|error| panic!("cassette {relative} {section} body is JSON: {error}"))
}

/// A wire is data a host may store in a config file or a scene, so it must
/// be serializable — and serializing it must never write the credential.
#[test]
fn a_serialized_configuration_carries_no_key_material() {
    a_config_reloads_without_its_credential(
        &OpenAIConfig::new("sk-secret"),
        "sk-secret",
        |openai| &openai.api_key,
    );

    // And neither does a wire built from it, which is what a host actually
    // stores — on either completion endpoint.
    for wire in [
        serde_json::to_string(&OpenAIConfig::new("sk-secret").chat("gpt-5.2")),
        serde_json::to_string(&OpenAIConfig::new("sk-secret").responses("gpt-5.2")),
    ] {
        let json = wire.expect("the wire serializes");
        assert!(!json.contains("sk-secret"), "the key leaked: {json}");
    }
}

/// The gateway-specific fields of the one configuration — the account, the
/// instructions, the caller identity a Responses gateway asks for — travel
/// with it: a stored ChatGPT wire loads back as the same wire, minus the
/// credential.
#[test]
fn a_gateway_configuration_round_trips_without_its_credential() {
    let chatgpt = crate::providers::chatgpt::DIALECT;
    let config = OpenAIConfig::with_key(&chatgpt, "tok-secret").with_account_id("acct-1");
    assert_eq!(
        config.instructions.as_deref(),
        chatgpt.quirks.default_instructions
    );
    assert!(config.identity.is_some());

    let json = serde_json::to_string(&config).expect("serializes");
    assert!(!json.contains("tok-secret"), "the token leaked: {json}");
    let restored: OpenAIConfig = serde_json::from_str(&json).expect("deserializes");
    assert_eq!(restored.dialect, chatgpt);
    assert_eq!(restored.account_id.as_deref(), Some("acct-1"));
    assert_eq!(restored.instructions, config.instructions);
    assert_eq!(restored.identity, config.identity);
    assert!(restored.api_key.is_empty());

    let wire = config.responses("gpt-5.4");
    let restored: super::super::responses_api::wire::Responses =
        serde_json::from_str(&serde_json::to_string(&wire).expect("serializes"))
            .expect("deserializes");
    assert_eq!(restored.system_instructions, wire.system_instructions);
    assert_eq!(restored.provider.dialect, chatgpt);
}

/// The completion endpoint a wire's encoded request is sent to.
fn route_of(wire: &OpenAiWire) -> Option<&'static str> {
    use crate::wire::Wire as _;
    let request = crate::completion::CompletionRequest::new("hi");
    let encoded = wire
        .encode(request, crate::wire::Mode::Unary)
        .expect("the request encodes");
    let path = encoded.request.uri().path();
    ["/responses", "/chat/completions"]
        .into_iter()
        .find(|endpoint| path.ends_with(endpoint))
}

/// The default completion wire is the dialect's flagship route, and it is
/// data like the two wires it chooses between: it stores without the
/// credential and loads back onto the same route.
#[test]
fn the_default_completion_wire_is_the_dialects_route_and_round_trips() {
    use crate::wire::Wire as _;
    let openai = OpenAIConfig::new("sk-secret").completion("gpt-5.2");
    let groq = OpenAIConfig::with_key(&GROQ, "gsk-secret").completion("llama-3.3-70b-versatile");
    assert!(matches!(openai, OpenAiWire::Responses(_)), "{openai:?}");
    assert!(matches!(groq, OpenAiWire::Chat(_)), "{groq:?}");
    assert_eq!(route_of(&openai), Some("/responses"));
    assert_eq!(route_of(&groq), Some("/chat/completions"));

    for (wire, secret) in [(openai, "sk-secret"), (groq, "gsk-secret")] {
        let json = serde_json::to_string(&wire).expect("the wire serializes");
        assert!(!json.contains(secret), "the key leaked: {json}");
        let restored: OpenAiWire = serde_json::from_str(&json).expect("the wire deserializes");
        assert_eq!(restored.describe().model, wire.describe().model);
        assert_eq!(restored.provider().dialect, wire.provider().dialect);
        assert_eq!(
            std::mem::discriminant(&restored),
            std::mem::discriminant(&wire)
        );
    }
}

/// The endpoint is configuration: a route chosen once on the configuration
/// overrides the dialect's flagship for every completion it builds, and it
/// is stored beside the dialect rather than inside it — a dialect
/// serializes as its name alone, so an override written into its quirks
/// would not survive a round trip.
#[test]
fn a_configured_route_overrides_the_dialects_and_round_trips() {
    let on_chat = OpenAIConfig::new("sk-secret").with_route(Route::Chat);
    let on_responses = OpenAIConfig::with_key(&GROQ, "gsk-secret").with_route(Route::Responses);
    assert_eq!(on_chat.completion_route(), Route::Chat);
    assert_eq!(on_responses.completion_route(), Route::Responses);
    assert_eq!(
        route_of(&on_chat.completion("gpt-5.2")),
        Some("/chat/completions")
    );
    assert_eq!(
        route_of(&on_responses.completion("llama")),
        Some("/responses")
    );

    let restored: OpenAIConfig =
        serde_json::from_str(&serde_json::to_string(&on_chat).expect("serializes"))
            .expect("deserializes");
    assert_eq!(restored.completion_route(), Route::Chat);
    assert!(
        matches!(restored.completion("gpt-5.2"), OpenAiWire::Chat(_)),
        "the configured route survives storage"
    );
    // Without an override, the stored form names no route at all.
    let json = serde_json::to_string(&OpenAIConfig::new("sk-secret")).expect("serializes");
    assert!(!json.contains("route"), "{json}");
}

/// A dialect is an identity, so its wire format is its name.
#[test]
fn a_dialect_round_trips_through_its_name() {
    let json = serde_json::to_string(&GROQ).expect("a dialect serializes");
    assert_eq!(json, "\"groq\"");
    assert_eq!(
        serde_json::from_str::<Dialect>(&json).expect("a dialect deserializes"),
        GROQ
    );

    // Through a whole configuration, which is how it actually travels.
    let config = OpenAIConfig::new("k").with_dialect(&MISTRAL);
    let restored: OpenAIConfig =
        serde_json::from_str(&serde_json::to_string(&config).expect("serializes"))
            .expect("deserializes");
    assert_eq!(restored.dialect, MISTRAL);
    assert_eq!(restored.base_url, MISTRAL.base_url);
}

/// A name this build does not know is an error, not a half-constructed
/// provider pointed at nothing.
#[test]
fn an_unknown_dialect_name_is_rejected() {
    let error = serde_json::from_str::<Dialect>("\"not-a-provider\"")
        .expect_err("an unknown dialect is rejected");
    assert!(
        error.to_string().contains("not-a-provider"),
        "the error names the dialect: {error}"
    );
}

fn auth_headers(provider: &OpenAIConfig) -> http::HeaderMap {
    provider
        .authenticate(http::Request::get("https://example.invalid/"))
        .body(())
        .expect("builds")
        .headers()
        .clone()
}

#[test]
fn the_dialect_decides_the_credential_header() {
    let openai = auth_headers(&OpenAIConfig::new("sk-test"));
    assert_eq!(openai["authorization"], "Bearer sk-test");
    let azure = auth_headers(&OpenAIConfig::with_key(&AZURE, "azure-key"));
    assert_eq!(
        (&azure["api-key"], azure.contains_key("authorization")),
        (&http::HeaderValue::from_static("azure-key"), false)
    );
    assert!(!auth_headers(&OpenAIConfig::with_key(&LLAMACPP, "")).contains_key("authorization"));
    assert_eq!(
        auth_headers(&OpenAIConfig::with_key(&LLAMACPP, "local"))["authorization"],
        "Bearer local"
    );
}

#[test]
fn the_chatgpt_session_id_is_the_cache_key() {
    let config = OpenAIConfig::with_key(&crate::providers::chatgpt::DIALECT, "tok");
    let session = |key: Option<&str>| {
        let req = config
            .headers_in_session(http::Request::get("https://example.invalid/"), key)
            .body(())
            .expect("builds");
        assert!(!req.headers().contains_key("session_id"));
        req.headers()
            .get("session-id")
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned)
    };
    assert_eq!(session(Some("agent-1")).as_deref(), Some("agent-1"));
    assert_eq!(session(Some("agent-1")), session(Some("agent-1")));
    let fresh = session(None).expect("fresh id");
    assert_ne!(Some(fresh), session(None));
}

#[test]
fn a_dialect_without_a_verify_endpoint_refuses_to_invent_one() {
    use crate::wire::{Mode, Wire};
    assert!(
        Verify::new(OpenAIConfig::with_key(&PERPLEXITY, "k"))
            .encode((), Mode::Unary)
            .is_err()
    );
    assert!(
        Verify::new(OpenAIConfig::new("k"))
            .encode((), Mode::Unary)
            .is_ok()
    );
}

#[test]
fn azure_accepts_either_credential_under_its_own_header() {
    let alt = AZURE.alternate_auth.expect("azure alternate auth");
    assert_eq!(
        (alt.api_key_env, alt.auth, AZURE.api_key_env),
        ("AZURE_TOKEN", Auth::Bearer, "AZURE_API_KEY")
    );
    let keyed = auth_headers(&OpenAIConfig::with_key(&AZURE, "account-key"));
    assert_eq!(
        (&keyed["api-key"], keyed.contains_key("authorization")),
        (&http::HeaderValue::from_static("account-key"), false)
    );
    let token = auth_headers(&OpenAIConfig::with_key(&AZURE, "entra-token").with_auth(alt.auth));
    assert_eq!(
        (&token["authorization"], token.contains_key("api-key")),
        (&http::HeaderValue::from_static("Bearer entra-token"), false)
    );
}

#[test]
fn the_huggingface_sub_route_decides_the_model_and_the_routes() {
    assert_eq!(
        SubRoute::Fireworks.model_identifier("llama-3.3-70b"),
        "llama-3.3-70b:fireworks"
    );
    assert_eq!(
        SubRoute::Fireworks.model_identifier("llama-3.3-70b:fireworks"),
        "llama-3.3-70b:fireworks"
    );
    assert_eq!(
        SubRoute::Together.model_identifier("llama-3.3-70b"),
        "llama-3.3-70b:together"
    );
    assert_eq!(
        (
            SubRoute::HFInference.slug(),
            SubRoute::Fireworks.slug(),
            SubRoute::from("my-route").slug()
        ),
        ("hf-inference", "fireworks", "my-route")
    );

    let default = OpenAIConfig::with_key(&HUGGINGFACE, "hf");
    assert_eq!(
        default
            .modality_uri(
                "transcription",
                "/audio/transcriptions",
                "openai/whisper-large-v3"
            )
            .expect("ok"),
        "https://router.huggingface.co/hf-inference/models/openai/whisper-large-v3"
    );
    let routed = default.with_sub_route(SubRoute::Together);
    assert_eq!(
        routed
            .modality_uri("transcription", "/audio/transcriptions", "whisper")
            .expect_err("err")
            .to_string(),
        "RequestError: transcription endpoint is not supported yet for together"
    );
    assert!(
        routed
            .modality_uri("image generation", "/images/generations", "sd")
            .is_err()
    );
    assert_eq!(
        OpenAIConfig::new("k")
            .modality_uri("transcription", "/audio/transcriptions", "whisper-1")
            .expect("ok"),
        "https://api.openai.com/v1/audio/transcriptions"
    );
}

#[test]
fn every_dialects_listing_and_verify_urls_match_the_recorded_paths() {
    let expected: &[(&Dialect, &str, Option<&str>)] = &[
        (
            &OPENAI,
            "https://api.openai.com/v1/models",
            Some("https://api.openai.com/v1/models"),
        ),
        (
            &DEEPSEEK,
            "https://api.deepseek.com/models",
            Some("https://api.deepseek.com/user/balance"),
        ),
        (
            &GROQ,
            "https://api.groq.com/openai/v1/models",
            Some("https://api.groq.com/openai/v1/models"),
        ),
        (
            &MISTRAL,
            "https://api.mistral.ai/v1/models",
            Some("https://api.mistral.ai/v1/models"),
        ),
        (
            &OPENROUTER,
            "https://openrouter.ai/api/v1/models",
            Some("https://openrouter.ai/api/v1/key"),
        ),
        (
            &VENICE,
            "https://api.venice.ai/api/v1/models",
            Some("https://api.venice.ai/api/v1/models"),
        ),
        (
            &LLAMACPP,
            "http://localhost:8080/v1/models",
            Some("http://localhost:8080/props"),
        ),
        (
            &MIRA,
            "https://api.mira.network/v1/models",
            Some("https://api.mira.network/user-credits"),
        ),
        (
            &HUGGINGFACE,
            "https://router.huggingface.co/models",
            Some("https://router.huggingface.co/api/whoami-v2"),
        ),
        (
            &TOGETHER,
            "https://api.together.xyz/v1/models",
            Some("https://api.together.xyz/models"),
        ),
        (&PERPLEXITY, "https://api.perplexity.ai/models", None),
        (&INFERENCE_NET, "https://api.inference.net/v1/models", None),
        (
            &crate::providers::xai::DIALECT,
            "https://api.x.ai/v1/models",
            Some("https://api.x.ai/v1/api-key"),
        ),
    ];
    for (dialect, models, verify) in expected {
        let provider = OpenAIConfig::with_key(dialect, "k");
        assert_eq!(
            provider.uri(dialect.quirks.models_path, None),
            *models,
            "{}",
            dialect.name
        );
        match verify {
            Some(v) => assert_eq!(
                provider.uri(dialect.quirks.verify_path, None),
                *v,
                "{}",
                dialect.name
            ),
            None => assert!(dialect.quirks.verify_path.is_empty(), "{}", dialect.name),
        }
    }
}

#[test]
fn llamacpp_serves_its_operational_routes_unversioned() {
    let provider = OpenAIConfig::with_key(&LLAMACPP, "");
    for route in LLAMACPP.quirks.root_relative_routes {
        assert_eq!(
            provider.uri(route, None),
            format!("http://localhost:8080{route}")
        );
    }
    assert_eq!(
        provider.uri("/chat/completions", None),
        "http://localhost:8080/v1/chat/completions"
    );
    assert_eq!(
        provider.uri("/rerank", None),
        "http://localhost:8080/v1/rerank"
    );
    for dialect in all() {
        if !["llamacpp", "deepseek"].contains(&dialect.name) {
            assert!(
                dialect.quirks.root_relative_routes.is_empty(),
                "{}",
                dialect.name
            );
        }
    }
}

#[test]
fn a_debug_printed_request_hides_the_key_it_sends() {
    use crate::completion::CompletionRequest;
    use crate::providers::anthropic::wire::{AnthropicConfig, OLLAMA as ANTHROPIC_OLLAMA};
    use crate::providers::{cohere, copilot, gemini, ollama, voyageai};
    use crate::wire::{Mode, Wire};

    const KEY: &str = "sk-NOTAREALKEY-0123456789";
    let bearer = format!("Bearer {KEY}");
    let probe = || CompletionRequest::new("probe").max_tokens(16);
    let texts = || vec!["probe".to_owned()];
    let gemini = gemini::GeminiConfig::new(KEY);
    let built = [
        (
            OpenAIConfig::new(KEY)
                .completion("gpt-5")
                .encode(probe(), Mode::Unary),
            "authorization",
            bearer.as_str(),
        ),
        (
            OpenAIConfig::with_key(&AZURE, KEY)
                .completion("gpt-5")
                .encode(probe(), Mode::Unary),
            "api-key",
            KEY,
        ),
        (
            OpenAIConfig::with_key(&LLAMACPP, KEY)
                .completion("gpt-5")
                .encode(probe(), Mode::Unary),
            "authorization",
            bearer.as_str(),
        ),
        (
            AnthropicConfig::new(KEY)
                .completion("claude-haiku-4-5")
                .encode(probe(), Mode::Unary),
            "x-api-key",
            KEY,
        ),
        (
            AnthropicConfig::with_key(&ANTHROPIC_OLLAMA, KEY)
                .completion("claude-haiku-4-5")
                .encode(probe(), Mode::Unary),
            "authorization",
            bearer.as_str(),
        ),
        (
            gemini::completion::GenerateContent::new(gemini.clone(), "gemini-3.8-flash")
                .encode(probe(), Mode::Unary),
            "x-goog-api-key",
            KEY,
        ),
        (
            gemini::interactions_api::Interactions::new(gemini, "gemini-3.8-flash")
                .encode(probe(), Mode::Unary),
            "x-goog-api-key",
            KEY,
        ),
        (
            OpenAIConfig::with_key(&copilot::DIALECT, KEY)
                .completion(copilot::GPT_4O)
                .encode(probe(), Mode::Unary),
            "authorization",
            bearer.as_str(),
        ),
        (
            Embeddings::new(
                OpenAIConfig::with_key(&copilot::DIALECT, KEY),
                copilot::TEXT_EMBEDDING_3_SMALL,
                None,
            )
            .encode(texts(), Mode::Unary),
            "authorization",
            bearer.as_str(),
        ),
        (
            cohere::CohereConfig::new(KEY)
                .embedding(cohere::EMBED_V4, None)
                .encode(texts(), Mode::Unary),
            "authorization",
            bearer.as_str(),
        ),
        (
            ollama::OllamaConfig::new()
                .with_api_key(KEY)
                .native_completion("qwen3:4b")
                .encode(probe(), Mode::Unary),
            "authorization",
            bearer.as_str(),
        ),
        (
            voyageai::VoyageAiConfig::new(KEY)
                .embedding("voyage-3.5", None)
                .encode(texts(), Mode::Unary),
            "authorization",
            bearer.as_str(),
        ),
    ];
    for (encoded, header, value) in built {
        let request = encoded.unwrap_or_else(|e| panic!("{e}")).request;
        assert_eq!(
            request.headers().get(header).map(|v| v.as_bytes()),
            Some(value.as_bytes()),
            "{}",
            request.uri()
        );
        assert!(
            !format!("{request:?}").contains(KEY),
            "leaked key in {header} for {}",
            request.uri()
        );
    }
}

#[test]
fn the_huggingface_sub_route_selects_the_provider_by_model_suffix() {
    use crate::completion::CompletionRequest;
    use crate::test_utils::json_body;
    use crate::wire::{Mode, Wire};
    use serde_json::json;

    const MODEL: &str = "meta-llama/Llama-3.3-70B-Instruct";
    let router = OpenAIConfig::with_key(&HUGGINGFACE, "hf");
    let sent_for = |config: &OpenAIConfig, model: &str, request: CompletionRequest| {
        config
            .chat(model)
            .encode(request, Mode::Unary)
            .map(|e| (e.request.uri().to_string(), json_body(&e.request)))
    };
    let sent = |config: &OpenAIConfig, request: CompletionRequest| sent_for(config, MODEL, request);
    let probe = || CompletionRequest::new("probe");
    let model_sent = |c: &OpenAIConfig, r: CompletionRequest| {
        sent(c, r).expect("encodes").1.get("model").cloned()
    };

    for (route, suffix) in [
        (SubRoute::Together, "together"),
        (SubRoute::Nebius, "nebius"),
        (SubRoute::Fireworks, "fireworks"),
        (SubRoute::HFInference, "hf-inference"),
    ] {
        let (uri, body) = sent(&router.clone().with_sub_route(route), probe()).expect("encodes");
        assert_eq!(
            (uri.as_str(), body.get("model")),
            (
                "https://router.huggingface.co/v1/chat/completions",
                Some(&json!(format!("{MODEL}:{suffix}")))
            )
        );
    }
    assert_eq!(model_sent(&router, probe()), Some(json!(MODEL)));

    let together = router.clone().with_sub_route(SubRoute::Together);
    let mut overridden = probe();
    overridden.additional_params = Some(json!({ "model": "org/raw-model" }));
    assert_eq!(
        model_sent(&together, overridden),
        Some(json!("org/raw-model:together"))
    );

    let fireworks = router.clone().with_sub_route(SubRoute::Fireworks);
    for (config, model) in [
        (&together, format!("{MODEL}:together")),
        (&fireworks, format!("{MODEL}:fireworks")),
    ] {
        assert_eq!(
            sent_for(config, &model, probe())
                .expect("the request encodes")
                .1
                .get("model")
                .cloned(),
            Some(json!(model))
        );
    }
    assert!(
        sent_for(&together, &format!("{MODEL}:novita"), probe()).is_err(),
        "a model selecting another provider is refused, not sent with two suffixes"
    );
    let mut raw_conflict = probe();
    raw_conflict.additional_params = Some(json!({"model": format!("{MODEL}:fastest")}));
    assert!(sent(&together, raw_conflict).is_err());
}

/// A local server usually runs without a key, and refuses an empty one.
#[test]
fn a_key_that_is_optional_may_be_unset() {
    for dialect in [&dialects::LLAMACPP, &dialects::OLLAMA] {
        let set = std::env::var(dialect.api_key_env).unwrap_or_default();
        let config = OpenAIConfig::from_env_with(dialect).expect(dialect.name);
        assert_eq!(
            config.api_key.is_empty(),
            set.is_empty(),
            "{}",
            dialect.name
        );
        let sent = auth_headers(&config);
        assert_eq!(sent.contains_key("authorization"), !set.is_empty());
    }
    let missing = Dialect {
        api_key_env: "RIG_TEST_A_KEY_NOBODY_SETS",
        ..dialects::GROQ
    };
    assert!(OpenAIConfig::from_env_with(&missing).is_err());
}

#[test]
fn inference_net_dialect_routes_and_encodes_chat_requests() {
    use crate::completion::CompletionRequest;
    use crate::test_utils::json_body;
    use crate::wire::{Mode, Wire};
    use serde_json::json;

    let dialect = by_name(crate::providers::inference_net::PROVIDER_NAME)
        .expect("inference_net dialect is registered");
    assert_eq!(dialect.base_url, "https://api.inference.net/v1");
    assert_eq!(dialect.api_key_env, "INFERENCE_API_KEY");
    assert_eq!(dialect.base_url_env, Some("INFERENCE_NET_API_BASE"));

    let config = OpenAIConfig::with_key(dialect, "inf-test-key");
    let encoded = config
        .chat(crate::providers::inference_net::KIMI_K3_1_PRO)
        .encode(CompletionRequest::new("Say hello"), Mode::Unary)
        .expect("inference_net chat request encodes");
    assert_eq!(
        encoded.request.uri().to_string(),
        "https://api.inference.net/v1/chat/completions"
    );
    assert_eq!(
        encoded
            .request
            .headers()
            .get("authorization")
            .and_then(|value| value.to_str().ok()),
        Some("Bearer inf-test-key")
    );
    assert_eq!(
        json_body(&encoded.request).get("model"),
        Some(&json!("moonshotai/kimi-k3.1-pro"))
    );
}
