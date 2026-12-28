use super::*;
use crate::completion::CompletionRequest;
use crate::message::Message;
use crate::operation::Completion;
use crate::providers::openai::wire::Embeddings;
use crate::test_utils::{RecordingHttpClient, json_body};
use crate::wire::secret::tests::a_config_reloads_without_its_credential;
use crate::wire::{Mode, Wire};
use bytes::Bytes;

const TOKEN: &str = "tid=1;proxy-ep=proxy.individual.githubcopilot.com;exp=2";

fn cassette_body(path: &str, section: &str) -> String {
    let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../rig-cassette/fixtures/cassettes/copilot")
        .join(path);
    let text = std::fs::read_to_string(&file)
        .unwrap_or_else(|e| panic!("{} readable: {e}", file.display()));
    text.split_once(&format!("\n{section}:"))
        .unwrap_or_else(|| panic!("{} missing {section}", file.display()))
        .1
        .split_once("  body: ")
        .unwrap_or_else(|| panic!("{} missing {section} body", file.display()))
        .1
        .lines()
        .next()
        .unwrap_or_default()
        .trim()
        .trim_start_matches('\'')
        .trim_end_matches('\'')
        .replace("''", "'")
}

fn copilot() -> OpenAIConfig {
    OpenAIConfig::with_key(&DIALECT, "tid=copilot-session-token")
}

fn prompt() -> CompletionRequest {
    CompletionRequest::new("say hi")
}

fn text_of(response: &crate::completion::CompletionResponse) -> Option<String> {
    response.choice.iter().find_map(|c| match c {
        crate::message::AssistantContent::Text(t) => Some(t.text.clone()),
        _ => None,
    })
}

fn encoded(
    wire: &impl Wire<Op = Completion, Payload = crate::wire::Encoded>,
) -> http::Request<Body> {
    wire.encode(prompt(), Mode::Unary).expect("encodes").request
}

async fn call_recorded(model: &str, cassette: &str) -> crate::completion::CompletionResponse {
    crate::driver::Model::new(
        copilot().completion(model),
        RecordingHttpClient::new(Bytes::from(cassette_body(cassette, "then"))),
    )
    .call(prompt())
    .await
    .expect("recorded body folds")
}

async fn registry_request(
    config: crate::providers::registry::ProviderConfig,
    model: &str,
    cassette: &str,
) -> crate::test_utils::CapturedHttpRequest {
    use crate::effect::{EffectId, EffectKind};
    use crate::http_client::DynHttpClient;
    use crate::serve::Dispatch;

    let transport = RecordingHttpClient::new(Bytes::from(cassette_body(cassette, "then")));
    let handler = config.completion_handler(
        "copilot",
        model,
        DynHttpClient::new(transport.clone()),
        crate::catalog::ModelFacts::default(),
    );
    let mut request = prompt();
    request
        .chat_history
        .insert(0, Message::system("be brief").into());
    handler
        .handle(
            EffectKind::Completion {
                request: request.into(),
                stream: false,
            },
            Dispatch::new(EffectId::from_raw(1), false),
        )
        .await
        .into_outcome()
        .await
        .expect("registry handler folds");
    let mut requests = transport.requests();
    assert_eq!(requests.len(), 1);
    requests.remove(0)
}

#[tokio::test]
async fn registry_copilot_preserves_routing_envelope_and_explicit_reload() {
    use crate::providers::openai::Route;
    use crate::providers::registry::{ProviderConfig, ProviderId};

    for (model, path, cassette) in [
        (
            super::super::GPT_4O,
            "/chat/completions",
            "agent/completion_smoke.yaml",
        ),
        (
            super::super::GPT_5_3_CODEX,
            "/responses",
            "routing/codex_models_route_through_responses.yaml",
        ),
    ] {
        let config = ProviderId::resolve("copilot")
            .ok()
            .and_then(|id| id.config(TOKEN))
            .expect("preset");
        let req = registry_request(config, model, cassette).await;
        assert_eq!(
            req.uri,
            format!("https://api.individual.githubcopilot.com{path}")
        );
        assert_eq!(req.headers["copilot-integration-id"], "vscode-chat");
        assert_eq!(req.headers["editor-version"], super::super::EDITOR_VERSION);
        assert_eq!(req.headers["openai-intent"], "conversation-panel");
        assert_eq!(req.headers["x-initiator"], "user");
        assert_eq!(
            req.headers[http::header::AUTHORIZATION],
            format!("Bearer {TOKEN}")
        );
        if path == "/responses" {
            let body: serde_json::Value = serde_json::from_slice(&req.body).expect("JSON");
            assert!(body.get("instructions").is_none());
            assert_eq!(body["input"][0]["role"], "system");
        }
    }

    let config = ProviderConfig::OpenAi(
        OpenAIConfig::with_key(&DIALECT, "")
            .with_base_url("https://gateway.invalid/copilot")
            .with_route(Route::Responses)
            .with_system_instructions_placement(SystemInstructionsPlacement::Instructions),
    );
    let loaded: ProviderConfig =
        serde_json::from_str(&serde_json::to_string(&config).expect("ser")).expect("de");
    let req = registry_request(
        loaded.with_credential(TOKEN),
        super::super::GPT_4O,
        "routing/codex_models_route_through_responses.yaml",
    )
    .await;
    assert_eq!(req.uri, "https://gateway.invalid/copilot/responses");
    assert_eq!(req.headers["copilot-integration-id"], "vscode-chat");
    assert_eq!(req.headers["openai-intent"], "conversation-panel");
    let body: serde_json::Value = serde_json::from_slice(&req.body).expect("JSON");
    assert_eq!(body["instructions"], "be brief");
    assert_eq!(body["model"], super::super::GPT_4O);
}

#[test]
fn completion_routes_by_the_catalogue_then_by_the_name() {
    use crate::providers::openai::wire::OpenAiWire;
    for (model, responses) in [
        ("gpt-6-luna", true),
        ("gpt-6.1-terra", true),
        (super::super::GPT_5_1_CODEX, true),
        (super::super::GPT_4O, false),
        ("claude-sonnet-4.6", false),
    ] {
        assert_eq!(
            matches!(copilot().completion(model), OpenAiWire::Responses(_)),
            responses,
            "{model}"
        );
    }
}

#[tokio::test]
async fn recorded_completion_routes_and_contentless_reasoning_fold() {
    let chat = call_recorded(super::super::GPT_4O, "agent/completion_smoke.yaml").await;
    assert_eq!(chat.provider(), PROVIDER_NAME);
    assert!(text_of(&chat).is_some_and(|t| t.contains("Rust is a systems programming language")));
    assert_eq!(chat.usage.input_tokens, Some(38));

    let resp = call_recorded(
        super::super::GPT_5_3_CODEX,
        "routing/codex_models_route_through_responses.yaml",
    )
    .await;
    assert_eq!(resp.provider(), PROVIDER_NAME);
    assert_eq!(resp.model(), Some(super::super::GPT_5_3_CODEX));
    assert!(text_of(&resp).is_some_and(|t| t.contains("Refactoring is the process")));
    assert_eq!(resp.response_id(), Some("resp_REDACTED_1"));

    let tool_turn = call_recorded(
        super::super::GPT_5_3_CODEX,
        "typed_prompt_tools/prompt_typed_with_tool_call_roundtrip.yaml",
    )
    .await;
    let reasoning = tool_turn
        .choice
        .iter()
        .find(|c| matches!(c, crate::message::AssistantContent::Reasoning(_)))
        .expect("reasoning survives");
    assert_eq!(
        reasoning.native_item(),
        Some(
            &serde_json::json!({"content": [], "id": "id_REDACTED_1", "summary": [], "type": "reasoning"})
        )
    );
}

#[tokio::test]
async fn embeddings_wire_folds_reply_and_sends_resolved_width() {
    let body = cassette_body("embeddings/embeddings_smoke.yaml", "then");
    let documents = vec![
        "Rust values memory safety and predictable performance.".to_owned(),
        "Streaming responses arrive incrementally instead of all at once.".to_owned(),
        "Embeddings turn text into numeric vectors for similarity search.".to_owned(),
    ];
    let wire = Embeddings::new(copilot(), super::super::TEXT_EMBEDDING_3_SMALL, None);
    let encoded_small = json_body(
        &wire
            .encode(vec!["one".to_owned()], Mode::Unary)
            .expect("encodes")
            .request,
    );
    assert_eq!(encoded_small["dimensions"], serde_json::json!(1536));
    assert_eq!(
        encoded_small["model"],
        serde_json::json!("text-embedding-3-small")
    );
    let ada = Embeddings::new(copilot(), super::super::TEXT_EMBEDDING_ADA_002, None);
    assert!(
        json_body(
            &ada.encode(vec!["one".to_owned()], Mode::Unary)
                .expect("encodes")
                .request
        )
        .get("dimensions")
        .is_none()
    );

    let bound = crate::driver::Model::new(wire, RecordingHttpClient::new(Bytes::from(body)));
    assert_eq!(bound.capabilities().ndims, 1536);
    assert_eq!(bound.capabilities().max_documents, 1024);
    let response = bound.call(documents.clone()).await.expect("folds");
    assert_eq!(response.provider, PROVIDER_NAME);
    assert_eq!(response.embeddings.len(), documents.len());
    assert_eq!(response.embeddings[0].document, documents[0]);
    assert!(!response.embeddings[0].vec.is_empty());
}

#[tokio::test]
async fn model_listing_reads_catalogue_path_and_tool_call_support() {
    let body = cassette_body("models/list_models_smoke.yaml", "then");
    let models = copilot()
        .connect(RecordingHttpClient::new(Bytes::from(body.clone())))
        .list_models()
        .await
        .expect("folds");
    let opus = models
        .iter()
        .find(|m| m.id == "claude-opus-4.7")
        .expect("claude-opus-4.7");
    assert_eq!(opus.name.as_deref(), Some("Claude Opus 4.7"));
    assert_eq!(opus.r#type.as_deref(), Some("chat"));
    assert_eq!(opus.supports_tool_calls, Some(true));
    for model in &models {
        let chat = model.r#type.as_deref() == Some("chat");
        assert!(!chat || model.context_length.is_some(), "{model:?}");
        assert!(!chat || model.max_output_tokens.is_some(), "{model:?}");
    }

    let dialect = Dialect {
        quirks: Quirks {
            models_path: "/catalogue",
            ..DIALECT.quirks
        },
        ..DIALECT
    };
    let config = OpenAIConfig::with_key(&dialect, "tid=copilot-session-token");
    let base = config.base_url.clone();
    let transport = RecordingHttpClient::new(Bytes::from(body));
    let models = config
        .connect(transport.clone())
        .list_models()
        .await
        .expect("folds");
    let opus = models
        .iter()
        .find(|m| m.id == "claude-opus-4.7")
        .expect("claude-opus-4.7");
    assert_eq!(opus.supports_tool_calls, Some(true));
    assert_eq!(opus.r#type.as_deref(), Some("chat"));
    assert_eq!(opus.owned_by.as_deref(), Some("Anthropic"));
    let uris: Vec<_> = transport.requests().into_iter().map(|r| r.uri).collect();
    assert_eq!(uris, [format!("{base}/catalogue")]);

    let synthetic = r#"{"data": [
        {"id": "tools", "capabilities": {"supports": {"tool_calls": true}}},
        {"id": "no-tools", "capabilities": {"supports": {"tool_calls": false}}},
        {"id": "unreported", "capabilities": {"supports": {}}},
        {"id": "no-capabilities"},
        {"id": "malformed", "capabilities": {"supports": {"tool_calls": "true"}}}
    ]}"#;
    let models = copilot()
        .connect(RecordingHttpClient::new(Bytes::from(synthetic)))
        .list_models()
        .await
        .expect("folds");
    let support: Vec<_> = models.iter().map(|m| m.supports_tool_calls).collect();
    assert_eq!(support, [Some(true), Some(false), None, None, None]);
}

#[test]
fn persistence_redacts_credentials_and_rejects_replaced_hooks() {
    a_config_reloads_without_its_credential(
        &OpenAIConfig::with_key(&DIALECT, "tid=super-secret-session-token"),
        "super-secret",
        |c| &c.api_key,
    );
    for model in [super::super::GPT_4O, super::super::GPT_5_3_CODEX] {
        let json = serde_json::to_string(
            &OpenAIConfig::with_key(&DIALECT, "tid=super-secret-session-token").completion(model),
        )
        .expect("serializes");
        assert!(!json.contains("super-secret"), "{model}: {json}");
    }

    static REPLACEMENT: DialectHooks = DialectHooks {
        default_endpoint: HOOKS.default_endpoint,
        model_route: HOOKS.model_route,
        completion_envelope: HOOKS.completion_envelope,
        modality_envelope: None,
        model_listing: HOOKS.model_listing,
    };
    let changed = Dialect {
        quirks: Quirks {
            hooks: Some(&REPLACEMENT),
            ..DIALECT.quirks
        },
        ..DIALECT
    };
    assert_ne!(changed, DIALECT);
    assert!(serde_json::to_value(changed).is_err());
    let restored: Dialect = serde_json::from_value(serde_json::to_value(DIALECT).unwrap()).unwrap();
    assert_eq!(restored, DIALECT);
    assert!(std::ptr::eq(restored.quirks.hooks.unwrap(), &HOOKS));
}

#[test]
fn configured_outbound_endpoints_remain_explicit_after_rotation() {
    use crate::providers::registry::{ProviderConfig, ProviderId};

    let keys = [
        "tid=1;proxy-ep=proxy.individual.githubcopilot.com;",
        "tid=2;proxy-ep=proxy.business.githubcopilot.com;",
    ];
    for model in [super::super::GPT_4O, super::super::GPT_5_3_CODEX] {
        for base in [
            "https://api.githubcopilot.com",
            "https://api.individual.githubcopilot.com",
            "https://explicit.invalid/copilot",
        ] {
            for route in [Route::Chat, Route::Responses] {
                let config = ProviderConfig::OpenAi(
                    OpenAIConfig::with_key(&DIALECT, keys[0])
                        .with_base_url(base)
                        .with_route(route),
                );
                let restored: ProviderConfig =
                    serde_json::from_value(serde_json::to_value(config).unwrap()).unwrap();
                for key in keys {
                    let ProviderConfig::OpenAi(provider) = restored.clone().with_credential(key)
                    else {
                        panic!("OpenAI family")
                    };
                    let request = encoded(&provider.completion(model));
                    let path = match route {
                        Route::Chat => "/chat/completions",
                        Route::Responses => "/responses",
                    };
                    assert_eq!(request.uri().to_string(), format!("{base}{path}"));
                    assert_eq!(
                        request.headers()[http::header::AUTHORIZATION],
                        format!("Bearer {key}")
                    );
                    assert_eq!(request.headers()["copilot-integration-id"], "vscode-chat");
                }
            }
        }
        let registered = ProviderId::resolve("copilot").unwrap();
        for (key, host) in keys.into_iter().zip([
            "api.individual.githubcopilot.com",
            "api.business.githubcopilot.com",
        ]) {
            let ProviderConfig::OpenAi(provider) = registered.config(key).unwrap() else {
                panic!("OpenAI family")
            };
            assert_eq!(
                encoded(&provider.completion(model)).uri().host(),
                Some(host)
            );
        }
    }
}

#[test]
fn completion_envelope_sees_vision_history_and_wire_uses_given_facts() {
    use crate::catalog::{ModelFacts, ModelSpec};
    use crate::message::{DocumentSourceKind, Image, UserContent};
    let mut request = prompt();
    request.chat_history = vec![
        Message::assistant("send an image").into(),
        Message::User {
            content: vec![UserContent::Image(Image {
                data: DocumentSourceKind::Url("https://image.invalid/example.png".into()),
                ..Image::default()
            })],
        }
        .into(),
    ];
    for model in [super::super::GPT_4O, super::super::GPT_5_3_CODEX] {
        let wire = copilot().completion(model);
        for mode in [Mode::Unary, Mode::Streaming] {
            let req = &wire.encode(request.clone(), mode).unwrap().request;
            assert_eq!(req.headers()["x-initiator"], "agent");
            assert_eq!(req.headers()["copilot-vision-request"], "true");
            assert_eq!(req.headers()["openai-intent"], "conversation-panel");
        }
    }

    let vendor = crate::providers::registry::ProviderId::catalog("copilot").expect("vendor");
    let spec = ModelSpec::new(vendor, "gpt-4.1").with_max_output_tokens(1_234);
    let wire = copilot()
        .completion("gpt-4.1")
        .with_facts(ModelFacts::new(spec));
    assert_eq!(
        wire.describe().spec().and_then(|s| s.max_output_tokens),
        Some(1_234)
    );
}
