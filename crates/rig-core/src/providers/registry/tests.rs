//! What the registry promises: one selection grammar, lossless
//! configurations, a configuration that reaches the wire, and connecting
//! by reference.

use super::*;
use crate::providers::openai::Route;
use crate::providers::openai::responses_api::SystemInstructionsPlacement;
use crate::test_utils::{RecordingHttpClient, json_body};

fn transport() -> crate::http_client::DynHttpClient {
    crate::http_client::DynHttpClient::new(RecordingHttpClient::new("{}"))
}

fn offline() -> (RecordingHttpClient, ConnectOptions) {
    let http = RecordingHttpClient::new("{}");
    let options = ConnectOptions::new().api_key("sk-test").http(http.clone());
    (http, options)
}

async fn sent_to(model: DynModel<Completion>, http: &RecordingHttpClient) -> String {
    let _ = model.call("hi").await;
    http.requests()
        .last()
        .map(|r| r.uri.clone())
        .unwrap_or_default()
}

#[test]
fn registered_identities_and_selection_grammar() {
    let mut unique = std::collections::HashSet::new();
    let mut seen = 0;
    for id in ProviderId::all() {
        assert!(unique.insert(id), "duplicate selection: {id}");
        assert_eq!(ProviderId::new(id.vendor(), id.format().unwrap()), Some(id));
        let qualified = id.to_string();
        assert_eq!(ProviderId::resolve(&qualified), Ok(id), "`{qualified}`");
        seen += 1;
    }
    assert!(seen > 20, "the registry is not empty: {seen}");

    for vendor in [
        "zai",
        "minimax",
        "moonshot",
        "xiaomimimo",
        "ollama",
        "opencode",
        "opencode-go",
    ] {
        let selections: Vec<ProviderId> = ProviderId::vendor_selections(vendor).collect();
        assert_eq!(selections.len(), 2, "`{vendor}`");
        assert!(matches!(
            ProviderId::resolve(vendor),
            Err(SelectionError::Ambiguous { .. })
        ));
        for id in selections {
            assert_eq!(ProviderId::resolve(&id.to_string()), Ok(id));
        }
    }
    assert_eq!(
        ProviderId::resolve("deepseek"),
        ProviderId::new("deepseek", Format::OpenAi).ok_or(SelectionError::Unknown {
            vendor: "deepseek".to_owned(),
        })
    );

    let err = ProviderId::resolve("zai").expect_err("`zai` is ambiguous");
    let SelectionError::Ambiguous { alternatives, .. } = &err else {
        panic!("expected an ambiguity: {err}");
    };
    assert_eq!(alternatives, &["zai/openai", "zai/anthropic"]);
    for alt in alternatives {
        assert_eq!(
            &ProviderId::resolve(alt).expect("resolves").to_string(),
            alt
        );
    }
    assert!(err.to_string().contains("zai/openai"), "{err}");

    use SelectionError::*;
    for input in ["", "/openai", "openai/openai/extra"] {
        assert!(
            matches!(ProviderId::resolve(input), Err(Malformed { .. })),
            "{input}"
        );
    }
    for input in ["openai/", "openai/messages"] {
        assert!(
            matches!(ProviderId::resolve(input), Err(UnknownFormat { .. })),
            "{input}"
        );
    }
    assert!(matches!(
        ProviderId::resolve("nosuchvendor"),
        Err(Unknown { .. })
    ));
    let unreg = ProviderId::resolve("openai/anthropic").expect_err("no Messages endpoint");
    assert!(matches!(unreg, Unregistered { .. }));
    assert!(unreg.to_string().contains("openai/openai"), "{unreg}");

    let openai = ProviderId::resolve("openai/openai").unwrap();
    let venice = ProviderId::resolve("venice/openai").unwrap();
    assert_eq!(openai.format(), venice.format());
    assert_ne!(openai, venice);
}

#[test]
fn copilot_custom_dialects_and_dual_format_endpoints() {
    let token = "tid=1;proxy-ep=proxy.individual.githubcopilot.com;exp=2";
    let copilot = ProviderId::resolve("copilot").unwrap();
    for (initial_key, expected_host) in [
        ("", "https://api.githubcopilot.com"),
        (token, "https://api.individual.githubcopilot.com"),
    ] {
        let config = copilot
            .config(initial_key)
            .unwrap()
            .with_credential("host-secret");
        let ProviderConfig::OpenAi(config) = config else {
            panic!("Copilot is an OpenAI-family preset");
        };
        assert_eq!(config.base_url, expected_host);
        assert_eq!(config.api_key.expose(), "host-secret");
    }

    let custom =
        openai::wire::Dialect::gateway("private", "https://private.invalid", "PRIVATE_KEY");
    let config = ProviderConfig::OpenAi(openai::wire::OpenAIConfig::with_key(&custom, ""));
    assert_eq!(config.id(), None);
    assert!(serde_json::to_value(&config).is_err());

    let modified = openai::wire::Dialect {
        base_url: "https://modified.invalid",
        ..openai::wire::OPENAI
    };
    let config = ProviderConfig::OpenAi(openai::wire::OpenAIConfig::with_key(&modified, ""));
    assert!(serde_json::to_value(&config).is_err());
    let id = config.id().unwrap();
    assert_eq!(id, ProviderId::resolve("openai").unwrap());
    let ProviderConfig::OpenAi(preset) = id.config("").unwrap() else {
        panic!("OpenAI preset");
    };
    assert_eq!(preset.base_url, openai::wire::OPENAI.base_url);

    for dialect in [
        anthropic::wire::compatible("private", "https://private.invalid", "PRIVATE_KEY", None),
        anthropic::wire::Dialect {
            base_url: "https://modified.invalid",
            ..anthropic::wire::ANTHROPIC
        },
    ] {
        let config =
            ProviderConfig::Anthropic(anthropic::wire::AnthropicConfig::with_key(&dialect, ""));
        assert!(serde_json::to_value(&config).is_err());
        let _handler =
            config.completion_handler("custom", "model", transport(), ModelFacts::default());
    }

    let chat = ProviderId::resolve("zai/openai").unwrap();
    let messages = ProviderId::resolve("zai/anthropic").unwrap();
    assert_eq!(chat.vendor(), messages.vendor());
    assert_ne!(chat, messages);
    let ProviderConfig::OpenAi(p) = chat.config("").unwrap() else {
        panic!("zai/openai is an OpenAI configuration");
    };
    assert_eq!(p.base_url, "https://api.z.ai/api/paas/v4");
    assert_eq!(p.dialect.name, "zai");
    let ProviderConfig::Anthropic(p) = messages.config("").unwrap() else {
        panic!("zai/anthropic is a Messages configuration");
    };
    assert_eq!(p.base_url, "https://api.z.ai/api/anthropic");
    assert_eq!(p.dialect.name, "zai");
    assert_eq!(chat.api_key_envs(), messages.api_key_envs());
}

#[test]
fn every_dual_format_vendor_declares_a_registered_primary() {
    let mut vendors: Vec<&str> = ProviderId::all().map(|id| id.vendor()).collect();
    vendors.dedup();
    for vendor in vendors {
        let selections: Vec<ProviderId> = ProviderId::vendor_selections(vendor).collect();
        let declared = primary(vendor);
        assert_eq!(declared.is_some(), selections.len() > 1, "`{vendor}`");
        if let Some(format) = declared {
            let p = ProviderId::new(vendor, format).expect("a registered family");
            assert_eq!(ProviderId::catalog(vendor), Some(p));
        }
    }
    for spec in crate::catalog::Catalog::builtin().iter() {
        let vendor = spec.provider.vendor();
        let anthropic = spec
            .details
            .provider
            .as_ref()
            .is_some_and(|over| over.npm.as_deref() == Some("@ai-sdk/anthropic"));
        let expected = match ProviderId::new(vendor, Format::Anthropic) {
            Some(messages) if anthropic => Some(messages),
            _ => ProviderId::catalog(vendor),
        };
        if spec.provider.is_registered() {
            assert_eq!(Some(spec.provider), expected, "{vendor}/{}", spec.id);
        }
    }
}

#[test]
fn configuration_serialization_credentials_tags_and_urls() {
    let plain = ProviderId::resolve("openai/openai")
        .unwrap()
        .config("sk-secret")
        .unwrap();
    let ProviderConfig::OpenAi(base) = plain.clone() else {
        panic!("openai/openai is an OpenAI configuration: {plain:?}");
    };
    let configs = [
        plain,
        ProviderConfig::OpenAi(base.clone().with_base_url("https://gateway.invalid/v1")),
        ProviderConfig::OpenAi(base.clone().with_route(Route::Chat)),
        ProviderConfig::OpenAi(base.with_system_instructions_as_messages()),
    ];
    let written: Vec<String> = configs
        .iter()
        .map(|config| {
            let json = serde_json::to_string(config).expect("serializes");
            assert!(json.starts_with(r#"{"openai":"#), "{json}");
            assert!(!json.contains("sk-secret"), "{json}");
            let read: ProviderConfig = serde_json::from_str(&json).expect("reads back");
            assert_eq!(read, config.clone().with_credential(""));
            json
        })
        .collect();
    for (i, a) in written.iter().enumerate() {
        for (j, b) in written.iter().enumerate() {
            assert_eq!(i == j, a == b, "must not collapse:\n{a}\n{b}");
        }
    }

    for (json, needle) in [
        (
            r#"{"messages":{"api_key":"x","base_url":"b","version":"v","betas":[],"dialect":"anthropic"}}"#,
            "messages",
        ),
        (
            r#"{"openai":{"api_key":"x","base_url":"b","dialect":"nosuch","auth":"Bearer"}}"#,
            "nosuch",
        ),
        (
            r#"{"openai":{"api_key":"x","base_url":"b","dialect":"openai","auth":"Bearer","rout":"chat"}}"#,
            "rout",
        ),
    ] {
        let err = serde_json::from_str::<ProviderConfig>(json).expect_err(needle);
        assert!(err.to_string().contains(needle), "{err}");
    }

    const SENTINEL: &str = "sk-do-not-leak";
    for id in ProviderId::all() {
        let json = serde_json::to_string(&id.config(SENTINEL).unwrap()).expect("serializes");
        assert!(!json.contains(SENTINEL), "{json}");
        let read: ProviderConfig = serde_json::from_str(&json).expect("reads back");
        assert!(read.is_unauthenticated(), "{json}");

        let val = serde_json::to_value(id.config("").unwrap()).expect("serializes");
        let tag = val.as_object().expect("tagged").keys().next().expect("tag");
        let fmt = id.format().unwrap();
        assert_eq!(tag, fmt.as_str(), "{id}");
        assert_eq!(serde_json::to_string(&fmt).unwrap(), format!("\"{tag}\""));
        assert_eq!(
            serde_json::from_str::<Format>(&format!("\"{tag}\"")).unwrap(),
            fmt
        );
    }

    const HOST: &str = "https://gateway.invalid/v2";
    for selection in ["openai/openai", "anthropic/anthropic", "gcp.gemini/gemini"] {
        let config = ProviderId::resolve(selection)
            .unwrap()
            .config("sk-secret")
            .unwrap()
            .with_base_url(HOST);
        let json = serde_json::to_string(&config).expect("serializes");
        assert!(json.contains(HOST), "{selection}: {json}");
        let read: ProviderConfig = serde_json::from_str(&json).expect("reads back");
        assert_eq!(read.base_url(), HOST, "{selection}");
        assert_eq!(read, config.with_credential(""), "{selection}");
    }
}

#[test]
fn auth_guidance_materialization_and_instruction_placement() {
    let local = ProviderId::resolve("llamacpp/openai").unwrap();
    assert_eq!(local.api_key_envs(), ["LLAMACPP_API_KEY"]);
    assert!(!local.requires_credential());
    for q in ["ollama/openai", "ollama/anthropic"] {
        assert!(
            !ProviderId::resolve(q).unwrap().requires_credential(),
            "{q}"
        );
    }
    for q in ["openai/openai", "anthropic/anthropic", "gcp.gemini/gemini"] {
        let id = ProviderId::resolve(q).unwrap();
        assert!(id.requires_credential(), "{q}");
        assert!(!id.api_key_envs().is_empty());
        assert!(id.api_key_envs().iter().all(|name| !name.is_empty()));
    }

    let venice_json = r#"{"openai":{"api_key":"[redacted]","base_url":"https://api.venice.ai/api/v1","dialect":"venice","auth":"Bearer"}}"#;
    let venice: ProviderConfig = serde_json::from_str(venice_json).expect("Venice reads");
    assert_eq!(venice.vendor(), "venice");
    let venice = venice.with_credential("vk-test");
    assert!(!venice.is_unauthenticated());
    let handler = venice.completion_handler(
        "default",
        "venice-uncensored",
        transport(),
        ModelFacts::default(),
    );
    let desc = format!("{:?}", handler.descriptor());
    assert!(desc.contains("default"), "{desc}");

    use crate::completion::CompletionRequest;
    use crate::wire::{Mode, Wire};
    let encode = |config: ProviderConfig| {
        let ProviderConfig::OpenAi(provider) = config else {
            panic!("an OpenAI configuration");
        };
        let encoded = provider
            .responses("gpt-4.1-mini")
            .encode(
                CompletionRequest::new("hello").preamble("be brief"),
                Mode::Unary,
            )
            .expect("the request encodes");
        json_body(&encoded.request)
    };
    let default = encode(
        ProviderId::resolve("openai/openai")
            .unwrap()
            .config("k")
            .unwrap(),
    );
    assert_eq!(
        default.get("instructions").and_then(|v| v.as_str()),
        Some("be brief"),
        "{default}"
    );

    let override_json = r#"{"openai":{"api_key":"[redacted]","base_url":"https://api.openai.com/v1","dialect":"openai","auth":"Bearer","system_instructions":"input_system_messages"}}"#;
    let rehydrated = serde_json::from_str::<ProviderConfig>(override_json)
        .expect("reads")
        .with_credential("k");
    let ProviderConfig::OpenAi(cfg) = &rehydrated else {
        panic!("an OpenAI configuration");
    };
    assert_eq!(
        cfg.system_instructions,
        Some(SystemInstructionsPlacement::InputSystemMessages)
    );
    let overridden = encode(rehydrated.clone());
    assert!(overridden.get("instructions").is_none(), "{overridden}");
    let input = overridden
        .get("input")
        .and_then(|v| v.as_array())
        .expect("input array");
    assert!(
        input.iter().any(|item| {
            item.get("role").and_then(|r| r.as_str()) == Some("system")
                && format!("{item}").contains("be brief")
        }),
        "{overridden}"
    );
}

#[test]
fn catalog_only_and_declared_vendors() {
    for (vendor, credential) in [("aws_bedrock", true), ("candle", false)] {
        let id = ProviderId::catalog(vendor).expect("known");
        assert!(!id.is_registered(), "{vendor}");
        assert_eq!(id.format(), None, "{vendor}");
        assert!(id.api_key_envs().is_empty(), "{vendor}");
        assert!(id.config("sk-test").is_none(), "{vendor}");
        assert_eq!(id.requires_credential(), credential, "{vendor}");
        let json = serde_json::to_string(&id).expect("serializes");
        assert_eq!(json, format!("\"{vendor}\""));
        assert_eq!(serde_json::from_str::<ProviderId>(&json).unwrap(), id);
    }
    let openai = ProviderId::catalog("openai").expect("registered");
    assert!(openai.is_registered());
    assert_eq!(serde_json::to_string(&openai).unwrap(), "\"openai/openai\"");
    assert!(ProviderId::catalog("nosuchvendor").is_none());
    assert!(serde_json::from_str::<ProviderId>("\"nosuchvendor\"").is_err());

    let corp = ProviderId::declare("registry-test-corp").expect("a valid name");
    assert_eq!(ProviderId::declare("registry-test-corp"), Ok(corp));
    assert_eq!(ProviderId::catalog("registry-test-corp"), Some(corp));
    assert_eq!(
        ProviderId::declare("openai").ok(),
        ProviderId::catalog("openai")
    );
    for bad in ["", "a/b", "a b"] {
        assert!(matches!(
            ProviderId::declare(bad),
            Err(SelectionError::Malformed { .. })
        ));
    }
    assert_eq!(corp.to_string(), "registry-test-corp");
    assert_eq!(corp.format(), None);
    assert!(!corp.is_registered());
    assert!(corp.is_declared());
    assert!(!corp.requires_credential());
    for known in ["openai", "candle"] {
        assert!(
            !ProviderId::catalog(known).is_some_and(|id| id.is_declared()),
            "{known}"
        );
    }
    assert!(corp.config("key").is_none() && corp.api_key_envs().is_empty());
    assert!(ProviderId::catalog_vendors().any(|vendor| vendor == "registry-test-corp"));

    let spec = ModelSpec::new(corp, "big");
    let json = serde_json::to_value(&spec).expect("serializes");
    assert_eq!(
        serde_json::from_value::<ModelSpec>(json).ok(),
        Some(spec.clone())
    );
    assert!(matches!(
        Catalog::builtin().connect_with(&spec, ConnectOptions::new().api_key("key")),
        Err(ConnectError::CatalogOnly { .. })
    ));
}

#[tokio::test]
async fn connect_reaches_the_family_asked_for() {
    let catalog = crate::catalog::Catalog::builtin();
    for (reference, format, sent) in [
        (
            "zai/glm-5",
            None,
            "https://api.z.ai/api/paas/v4/chat/completions",
        ),
        (
            "zai/anthropic:glm-5",
            None,
            "https://api.z.ai/api/anthropic/v1/messages",
        ),
        (
            "zai/glm-5",
            Some(Format::Anthropic),
            "https://api.z.ai/api/anthropic/v1/messages",
        ),
        (
            "minimax/MiniMax-M2.7",
            None,
            "https://api.minimax.io/anthropic/v1/messages",
        ),
        (
            "minimax/MiniMax-M2.7",
            Some(Format::OpenAi),
            "https://api.minimax.io/v1/chat/completions",
        ),
        (
            "opencode/claude-haiku-5-5",
            None,
            "https://opencode.ai/inference/anthropic/v1/messages",
        ),
        (
            "opencode/gpt-6-luna",
            None,
            "https://opencode.ai/inference/openai/v1/responses",
        ),
        (
            "opencode/glm-5.3",
            None,
            "https://opencode.ai/inference/openai/v1/chat/completions",
        ),
        (
            "opencode-go/qwen3.8-flash",
            None,
            "https://opencode.ai/inference/go/anthropic/v1/messages",
        ),
        (
            "ollama/anthropic:qwen3:4b",
            None,
            "http://localhost:11434/v1/messages",
        ),
    ] {
        let (http, options) = offline();
        let options = if let Some(f) = format {
            options.format(f)
        } else {
            options
        };
        let model = catalog.connect_with(reference, options).expect("connects");
        assert_eq!(sent_to(model, &http).await, sent, "{reference} {format:?}");
    }

    let (http, options) = offline();
    let spec = catalog.resolve("zai/glm-5").expect("listed").spec;
    let model = catalog
        .connect_with(spec, options.format(Format::Anthropic))
        .expect("connects");
    assert_eq!(
        sent_to(model, &http).await,
        "https://api.z.ai/api/anthropic/v1/messages"
    );

    let (http, options) = offline();
    let model = catalog
        .connect_with(
            "deepseek/deepseek-chat",
            options.base_url("https://proxy.invalid/v1"),
        )
        .expect("connects");
    assert_eq!(
        sent_to(model, &http).await,
        "https://proxy.invalid/v1/chat/completions"
    );
}

#[test]
fn connect_errors_selectors_facts_and_env_keys() {
    let catalog = crate::catalog::Catalog::builtin();
    let connect = |reference: &str, options: ConnectOptions| {
        catalog.connect_with(reference, options.api_key("sk-test"))
    };
    for bad in ["no-model", "deepseek:deepseek-chat", "/gpt-5.5", "openai/"] {
        assert!(
            matches!(
                connect(bad, ConnectOptions::new()),
                Err(ConnectError::Malformed { .. })
            ),
            "{bad}"
        );
    }

    let err = connect("antropic/claude-opus-5-5", ConnectOptions::new()).expect_err("no vendor");
    let ConnectError::NotFound(not_found) = &err else {
        panic!("a miss with suggestions: {err}");
    };
    assert_eq!(
        not_found.suggestions.first().map(String::as_str),
        Some("anthropic/claude-opus-5-5")
    );
    assert!(err.to_string().contains("did you mean"), "{err}");

    let err = connect("candle/qwen3", ConnectOptions::new()).expect_err("catalog-only");
    assert!(
        matches!(&err, ConnectError::CatalogOnly { vendor, served_by: "the `rig-candle` crate" } if vendor == "candle"),
        "{err}"
    );
    let bedrock = catalog
        .resolve("aws_bedrock/us.anthropic.claude-sonnet-5")
        .expect("listed")
        .spec;
    let err = catalog
        .connect_with(bedrock, ConnectOptions::new().api_key("sk-test"))
        .expect_err("catalog-only");
    assert!(err.to_string().contains("rig-bedrock"), "{err}");

    for (reference, options) in [
        ("openai/anthropic:gpt-5.5", ConnectOptions::new()),
        (
            "openai/gpt-5.5",
            ConnectOptions::new().format(Format::Anthropic),
        ),
    ] {
        let err = connect(reference, options).expect_err("no such family");
        assert!(
            matches!(
                err,
                ConnectError::Selection(SelectionError::Unregistered { .. })
            ),
            "{reference}: {err}"
        );
    }

    let spec = catalog.resolve("openai/gpt-5.5").expect("listed").spec;
    let owned = "openai/gpt-5.5".to_owned();
    for selector in [
        ModelSelector::from(spec),
        ModelSelector::from("openai/gpt-5.5"),
        ModelSelector::from(&owned),
    ] {
        let model = catalog
            .connect_with(selector, offline().1)
            .expect("connects");
        assert_eq!(model.id(), Some("gpt-5.5"));
        assert_eq!(model.spec(), Some(spec));
    }
    let snapshot = catalog
        .connect_with("anthropic/claude-sonnet-4-6-20990101", offline().1)
        .expect("connects");
    assert_eq!(snapshot.id(), Some("claude-sonnet-4-6-20990101"));
    assert_eq!(
        snapshot.spec().map(|s| s.id.as_str()),
        Some("claude-sonnet-4-6")
    );
    let unlisted = catalog
        .connect_with("ollama/some-local-pull:4b", offline().1)
        .expect("connects");
    assert_eq!(unlisted.id(), Some("some-local-pull:4b"));
    assert_eq!(unlisted.spec(), None);

    for reference in [
        "openai/gpt-5.5",
        "anthropic/claude-sonnet-4-6",
        "gcp.gemini/gemini-2.5-flash",
    ] {
        let builtin = catalog.resolve(reference).expect("listed").spec;
        let custom = builtin.clone().with_context_window(1_234);
        assert_eq!(
            catalog
                .connect_with(&custom, offline().1)
                .expect("connects")
                .spec(),
            Some(&custom),
            "{reference}"
        );
        assert_eq!(
            catalog
                .connect_with(reference, offline().1)
                .expect("connects")
                .spec(),
            Some(builtin),
            "{reference}"
        );
        let mut copy = catalog.clone();
        copy.insert(custom.clone());
        assert_eq!(
            copy.connect_with(reference, offline().1)
                .expect("connects")
                .spec(),
            Some(&custom),
            "{reference}"
        );
    }

    const UNSET: [&str; 2] = [
        "RIG_REGISTRY_TEST_UNSET_KEY",
        "RIG_REGISTRY_TEST_UNSET_TOKEN",
    ];
    let err = key_from_env("acme", UNSET.to_vec(), true).expect_err("unset");
    assert!(
        matches!(&err, ConnectError::MissingKey { vendor, tried } if vendor == "acme" && tried == &UNSET),
        "{err}"
    );
    let msg = err.to_string();
    assert!(
        msg.contains("`RIG_REGISTRY_TEST_UNSET_KEY` or `RIG_REGISTRY_TEST_UNSET_TOKEN`"),
        "{msg}"
    );
    assert_eq!(
        key_from_env("acme", UNSET.to_vec(), false).expect("optional"),
        (String::new(), None)
    );

    let azure = ProviderId::resolve("azure.openai").unwrap();
    assert_eq!(azure.api_key_envs(), ["AZURE_API_KEY", "AZURE_TOKEN"]);
    let openai::wire::Dialect {
        alternate_auth: Some(alternative),
        ..
    } = openai::wire::AZURE
    else {
        panic!("Azure takes a token too");
    };
    assert_eq!(
        openai_auth(&openai::wire::AZURE, Some("AZURE_TOKEN")),
        alternative.auth
    );
    assert_eq!(
        openai_auth(&openai::wire::AZURE, Some("AZURE_API_KEY")),
        openai::wire::AZURE.quirks.auth
    );

    let shown = format!(
        "{:?}",
        ConnectOptions::new()
            .api_key("sk-do-not-leak")
            .format(Format::OpenAi)
    );
    assert!(!shown.contains("sk-do-not-leak"), "{shown}");
    assert!(shown.contains("OpenAi"), "{shown}");
}

#[tokio::test]
async fn a_model_built_with_facts_prices_its_replies() {
    let corp = ProviderId::declare("registry-priced-corp").expect("a valid name");
    let spec = ModelSpec::new(corp, "big").with_pricing(crate::catalog::Pricing::new(1.0, 2.0));
    let dialect =
        openai::wire::Dialect::gateway(corp.vendor(), "https://corp.invalid/v1", "CORP_KEY");
    let reply = serde_json::json!({
        "id": "reply", "object": "chat.completion", "created": 0, "model": "big",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": "hi"}}],
        "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000,
                  "total_tokens": 2_000_000}
    });
    let http = RecordingHttpClient::new(reply.to_string());
    let model = ProviderConfig::OpenAi(openai::wire::OpenAIConfig::with_key(&dialect, "key"))
        .completion_model(
            "big",
            crate::http_client::DynHttpClient::new(http.clone()),
            ModelFacts::new(spec),
        );
    let response = model
        .call(crate::completion::CompletionRequest::new("hi"))
        .await
        .expect("the reply decodes");
    assert_eq!(response.usage.cost.map(|c| c.total), Some(3.0));
    assert!(
        http.requests()
            .first()
            .is_some_and(|r| r.uri.starts_with("https://corp.invalid/v1"))
    );
}
