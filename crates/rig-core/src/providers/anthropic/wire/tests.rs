//! The Messages wire, driven from recorded bytes and no socket.

use super::*;
use crate::wire::Operation;
use crate::wire::secret::tests::a_config_reloads_without_its_credential;

fn messages_path(config: AnthropicConfig) -> String {
    let wire = config.completion("a-model");
    let mut request = CompletionRequest::new("hello");
    request.max_tokens = Some(64);
    let request = Completion::prepare(request, &wire.describe()).expect("the request prepares");
    let encoded = wire
        .encode(request, Mode::Unary)
        .expect("the request encodes");
    encoded.request.uri().path().to_owned()
}

#[test]
fn callers_can_prepare_claude_tool_schemas_for_a_responses_gateway() {
    use crate::completion::ToolDefinition;
    use crate::message::ToolName;
    use crate::providers::anthropic::completion::nest_root_combinators;
    use crate::providers::openai::responses_api::wire::Responses;
    use crate::providers::openai::wire::{OPENROUTER, OpenAIConfig};
    use crate::test_utils::json_body;
    use serde_json::json;

    let mut schema = json!({"oneOf": [{"required": ["a"]}, {"required": ["b"]}]});
    nest_root_combinators(&mut schema);
    let expected = schema.clone();
    let wire = Responses::new(
        OpenAIConfig::with_key(&OPENROUTER, "sk-test"),
        "anthropic/claude-sonnet-4.6",
    );
    let tool = ToolDefinition::new(
        ToolName::new("t").unwrap_or_else(|error| panic!("{error}")),
        "Choose a or b",
        schema,
    );
    for mode in [Mode::Unary, Mode::Streaming] {
        let encoded = wire
            .encode(CompletionRequest::new("hello").tool(tool.clone()), mode)
            .unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(
            json_body(&encoded.request).pointer("/tools/0/parameters"),
            Some(&expected)
        );
    }
}

#[test]
fn binding_beta_follows_the_final_request_field() {
    use serde_json::json;

    let beta = super::super::completion::THINKING_BINDING_BETA;
    let beta_of = |wire: &Messages, thinking: &serde_json::Value, mode: Mode| {
        let req = CompletionRequest::new("hello")
            .max_tokens(2048)
            .additional_params(json!({"thinking": thinking}));
        let encoded = wire.encode(req, mode).unwrap_or_else(|e| panic!("{e}"));
        encoded
            .request
            .headers()
            .get("anthropic-beta")
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned)
    };
    let binding =
        json!({"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "error"}});
    for model in ["custom-model", "claude-opus-5-5"] {
        let wire = AnthropicConfig::new("sk-test").completion(model);
        for (thinking, needs_beta) in [
            (json!({"type": "disabled"}), false),
            (json!({"type": "between_tools"}), false),
            (json!({"type": "adaptive", "block_binding": null}), false),
            (binding.clone(), true),
        ] {
            for mode in [Mode::Unary, Mode::Streaming] {
                assert_eq!(
                    beta_of(&wire, &thinking, mode).as_deref(),
                    needs_beta.then_some(beta),
                    "{model}: {thinking}"
                );
            }
        }
    }
    let with_beta = AnthropicConfig::new("sk-test")
        .with_beta(beta)
        .completion("custom-model");
    assert_eq!(
        beta_of(&with_beta, &binding, Mode::Unary).as_deref(),
        Some(beta)
    );
}

#[test]
fn serialization_dialects_defaults_and_paths() {
    let provider =
        AnthropicConfig::new("sk-live-do-not-leak").with_beta("prompt-caching-2024-07-31");
    a_config_reloads_without_its_credential(&provider, "sk-live-do-not-leak", |p| &p.api_key);
    let wire = provider.completion("claude-haiku-4-5");
    let json = serde_json::to_string(&wire).expect("the wire serializes");
    assert!(!json.contains("sk-live-do-not-leak"));
    let restored: Messages = serde_json::from_str(&json).expect("the wire round-trips");
    assert_eq!(restored.model, "claude-haiku-4-5");
    assert_eq!(restored.provider.dialect, ANTHROPIC);
    assert!(restored.provider.api_key.is_empty());

    for dialect in [ANTHROPIC, ZAI, MINIMAX, MOONSHOT, XIAOMIMIMO] {
        let json = serde_json::to_string(&dialect).expect("a dialect serializes");
        assert_eq!(json, format!("\"{}\"", dialect.name));
        assert_eq!(
            serde_json::from_str::<Dialect>(&json).expect("round-trips"),
            dialect
        );
    }
    assert!(serde_json::from_str::<Dialect>("\"not-a-provider\"").is_err());

    let builtin = crate::catalog::ModelFacts::builtin();
    assert_eq!(
        ANTHROPIC.default_max_tokens(builtin, "claude-haiku-4-5"),
        Some(64_000)
    );
    assert_eq!(
        ANTHROPIC.default_max_tokens(builtin, "some-unknown-model"),
        None
    );
    assert_eq!(
        ZAI.default_max_tokens(builtin, "some-unknown-model"),
        Some(4096)
    );
    const _: () = assert!(!ZAI.quirks.strict_tool_schemas);
    const _: () = assert!(ANTHROPIC.quirks.strict_tool_schemas);

    let anthropic = crate::providers::registry::ProviderId::catalog("anthropic").expect("vendor");
    let mut catalog = crate::catalog::Catalog::builtin().clone();
    let spec = catalog
        .get_exact(anthropic, "claude-haiku-4-5")
        .expect("listed")
        .clone()
        .with_max_output_tokens(1_000);
    catalog.insert(spec);
    let wire = AnthropicConfig::new("sk-test").completion("claude-haiku-4-5");
    assert_eq!(wire.default_max_tokens, Some(64_000));
    let wire = wire.with_facts(catalog.facts(anthropic, "claude-haiku-4-5"));
    assert_eq!(wire.default_max_tokens, Some(1_000));
    assert_eq!(
        wire.describe().spec().and_then(|s| s.max_output_tokens),
        Some(1_000)
    );

    for quirks in [Quirks::anthropic(), Quirks::gateway()] {
        assert_eq!(quirks.tool_input_streaming, ToolInputStreaming::Eager);
    }
    assert_eq!(Quirks::gateway().max_tokens, MaxTokens::Fixed(4096));
    for dialect in all() {
        assert_eq!(
            dialect.quirks.tool_input_streaming,
            ToolInputStreaming::Eager,
            "{}",
            dialect.name
        );
        let path = messages_path(AnthropicConfig::with_key(dialect, "sk-test"));
        assert!(path.ends_with("/v1/messages"), "{}: {path}", dialect.name);
        assert_eq!(path.matches("/v1").count(), 1, "{}: {path}", dialect.name);
    }

    let custom = compatible(
        "custom",
        "https://gateway.example/anthropic/v1/",
        "CUSTOM_API_KEY",
        None,
    );
    let config = AnthropicConfig::with_key(&custom, "sk-test");
    assert_eq!(config.base_url, "https://gateway.example/anthropic");
    assert_eq!(messages_path(config), "/anthropic/v1/messages");
}

/// Each dialect reads images on its documented vision models only, in user
/// turns and tool results; no Messages model reads assistant images.
#[test]
fn each_dialect_reads_images_on_its_vision_models() {
    use crate::completion::ReplayTarget;

    for (dialect, model, images) in [
        (&ANTHROPIC, "claude-sonnet-4-6", true),
        (&ZAI, "glm-4.6", false),
        (&ZAI, "glm-4.5-air", false),
        (&ZAI, "glm-4.5v", true),
        (&ZAI, "glm-4.6v-flash", true),
        (&ZAI, "glm-5v-turbo", true),
        (&MOONSHOT, "kimi-k2-thinking", false),
        (&MOONSHOT, "kimi-k2-0905-preview", false),
        (&MOONSHOT, "moonshot-v1-8k", false),
        (&MOONSHOT, "moonshot-v1-8k-vision-preview", true),
        (&MOONSHOT, "kimi-k2.6", true),
        (&MOONSHOT, "kimi-k3", true),
        (&MINIMAX, "MiniMax-M2.7", false),
        (&MINIMAX, "MiniMax-M3", true),
        (&XIAOMIMIMO, "mimo-v2-flash", false),
        (&XIAOMIMIMO, "mimo-v2-pro", false),
        (&XIAOMIMIMO, "mimo-v2.5-pro", false),
        (&XIAOMIMIMO, "mimo-v2-omni", true),
        (&XIAOMIMIMO, "mimo-v2.5", true),
        (&XIAOMIMIMO, "mimo-v2.6-flash", true),
    ] {
        // The model the request addresses decides, not the wire's own.
        let accepts = AnthropicConfig::with_key(dialect, "sk-test")
            .completion("another-model")
            .accepts(model);
        assert_eq!(accepts.user_images, images, "{model}");
        assert_eq!(accepts.tool_result_images, images, "{model}");
        assert!(!accepts.assistant_images, "{model}");
        assert!(accepts.tools, "{model}");
    }
}
