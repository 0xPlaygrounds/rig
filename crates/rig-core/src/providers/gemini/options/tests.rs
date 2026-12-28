use serde_json::{Value, json};

use crate::catalog::{ModelFacts, ReasoningSupport};
use crate::completion::{
    CacheRetention, CompletionRequest, Effort, GenerationOptions, OnUnsupported,
    ProviderToolDefinition, Reasoning, ServiceTier,
};
use crate::providers::gemini::GeminiConfig;
use crate::providers::gemini::interactions_api::InteractionResume;
use crate::providers::gemini::tests::{interactions, refused, rest, sent};

fn with(options: GenerationOptions) -> CompletionRequest {
    CompletionRequest::new("hi").options(options)
}

fn thinking_of(model: &str, reasoning: impl Into<Reasoning>) -> Value {
    sent(
        &rest(model),
        with(GenerationOptions::default().reasoning(reasoning)),
    )
    .expect("thinking encodes")
    .pointer("/generationConfig/thinkingConfig")
    .cloned()
    .unwrap_or(Value::Null)
}

#[test]
fn generate_content_reasoning_follows_the_models_thinking() {
    for (model, reasoning, expected) in [
        (
            "gemini-2.5-flash",
            Reasoning::Off,
            json!({"thinkingBudget": 0}),
        ),
        (
            "gemini-2.5-pro",
            Reasoning::Budget { tokens: 4096 },
            json!({"thinkingBudget": 4096}),
        ),
        (
            "gemini-3.8-flash",
            Reasoning::Effort(Effort::Low),
            json!({"thinkingLevel": "low"}),
        ),
        (
            "gemini-4-hydrogen",
            Reasoning::Effort(Effort::XHigh),
            json!({"thinkingLevel": "xhigh"}),
        ),
        (
            "gemini-4-neon",
            Reasoning::Effort(Effort::XHigh),
            json!({"thinkingLevel": "xhigh"}),
        ),
    ] {
        assert_eq!(thinking_of(model, reasoning), expected, "{model}");
    }
    for (model, reasoning) in [
        ("gemini-4-hydrogen", Reasoning::Effort(Effort::Max)),
        ("gemini-4-neon", Reasoning::Effort(Effort::Max)),
        ("gemini-4-carbon", Reasoning::Effort(Effort::XHigh)),
        ("gemini-5-unlisted", Reasoning::Effort(Effort::XHigh)),
        ("gemini-3.8-flash", Reasoning::Effort(Effort::Minimal)),
        ("gemini-3.8-flash", Reasoning::Off),
        ("gemini-3.8-flash", Reasoning::Effort(Effort::XHigh)),
        ("gemini-2.5-pro", Reasoning::Off),
        ("gemini-2.5-pro", Reasoning::Budget { tokens: 64 }),
        ("gemini-2.5-flash", Reasoning::Effort(Effort::High)),
    ] {
        assert_eq!(
            refused(sent(
                &rest(model),
                with(GenerationOptions::default().reasoning(reasoning))
            )),
            Some("reasoning"),
            "{model}: {reasoning:?}"
        );
    }
}

#[test]
fn generate_content_reasoning_agrees_with_validate() {
    let reasonings = [
        Reasoning::Off,
        Reasoning::Effort(Effort::Minimal),
        Reasoning::Effort(Effort::Low),
        Reasoning::Effort(Effort::Medium),
        Reasoning::Effort(Effort::High),
        Reasoning::Effort(Effort::XHigh),
        Reasoning::Budget { tokens: 0 },
        Reasoning::Budget { tokens: 1024 },
        Reasoning::Budget { tokens: 30_000 },
    ];
    let mut checked = 0;
    for spec in crate::catalog::Catalog::builtin()
        .iter()
        .filter(|spec| spec.provider.vendor() == "gcp.gemini")
    {
        for reasoning in &reasonings {
            let options = GenerationOptions::default().reasoning(*reasoning);
            let encoded = sent(&rest(&spec.id), with(options.clone()));
            if let ReasoningSupport::Unknown { .. } = spec.reasoning {
                assert!(spec.validate(&options).is_ok(), "{}", spec.id);
                continue;
            }
            assert_eq!(
                refused(encoded).is_some(),
                spec.validate(&options).is_err(),
                "{}: {reasoning:?}",
                spec.id
            );
            checked += 1;
        }
    }
    assert!(checked > 300, "{checked}");
}

#[test]
fn gemma_image_and_versioned_models_think_as_documented() {
    for (model, reasoning, expected) in [
        (
            "gemma-4-26b-a4b-it",
            Reasoning::Off,
            json!({"thinkingLevel": "minimal"}),
        ),
        (
            "gemma-4-26b-a4b-it",
            Reasoning::Effort(Effort::High),
            json!({"thinkingLevel": "high"}),
        ),
        (
            "gemma-4-31b-it",
            Reasoning::Off,
            json!({"thinkingLevel": "minimal"}),
        ),
        (
            "gemma-4-31b-it",
            Reasoning::Effort(Effort::High),
            json!({"thinkingLevel": "high"}),
        ),
        (
            "gemini-3-pro-image-preview",
            Reasoning::Effort(Effort::Low),
            json!({"thinkingLevel": "low"}),
        ),
        ("gemini-2.5-flash-image", Reasoning::Off, Value::Null),
        (
            "gemini-2.5-flash-preview-09-2025",
            Reasoning::Off,
            json!({"thinkingBudget": 0}),
        ),
        ("gemini-2.0-flash-001", Reasoning::Off, Value::Null),
        ("gemini-1.5-pro-002", Reasoning::Off, Value::Null),
    ] {
        assert_eq!(
            thinking_of(model, reasoning),
            expected,
            "{model}: {reasoning:?}"
        );
    }
    assert_eq!(
        refused(sent(
            &rest("models/gemini-2.5-flash-lite-preview-06-17"),
            with(GenerationOptions::default().reasoning(Reasoning::Budget { tokens: 100 })),
        )),
        Some("reasoning"),
        "2.5 Flash-Lite's budget starts at 512"
    );
}

#[test]
fn raw_generation_config_merging_and_null_handling() {
    let body = sent(
        &rest("gemini-3-flash-preview"),
        with(GenerationOptions::default().top_p(0.5).seed(7))
            .temperature(0.2)
            .max_tokens(64)
            .additional_params(json!({"generationConfig": {"temperature": 0.9, "topK": 3}})),
    )
    .expect("encodes");
    assert_eq!(
        body["generationConfig"],
        json!({"temperature": 0.9, "maxOutputTokens": 64, "topP": 0.5, "seed": 7, "topK": 3})
    );

    let schema: schemars::Schema =
        serde_json::from_value(json!({"type": "object"})).expect("schema");
    let null_body = sent(
        &rest("gemini-2.5-flash"),
        with(GenerationOptions::default().reasoning(Reasoning::Off))
            .temperature(0.2)
            .max_tokens(64)
            .output_schema(schema)
            .additional_params(json!({"generationConfig": null})),
    )
    .expect("encodes");
    assert_eq!(
        null_body["generationConfig"],
        json!({
            "responseMimeType": "application/json",
            "responseJsonSchema": {"type": "object"},
            "temperature": 0.2,
            "maxOutputTokens": 64,
            "thinkingConfig": {"thinkingBudget": 0},
        })
    );
}

#[test]
fn tiers_and_seed_bounds_follow_the_route() {
    let wire = rest("gemini-3-flash-preview");
    assert_eq!(
        sent(
            &wire,
            with(GenerationOptions::default().service_tier(ServiceTier::Flex))
        )
        .expect("flex")["serviceTier"],
        "flex"
    );
    assert!(
        sent(
            &wire,
            with(GenerationOptions::default().service_tier(ServiceTier::Auto))
        )
        .expect("auto")
        .get("serviceTier")
        .is_none()
    );
    assert_eq!(
        refused(sent(
            &wire,
            with(GenerationOptions::default().seed(u64::from(u32::MAX)))
        )),
        Some("seed")
    );
}

#[test]
fn interactions_cells() {
    let wire = interactions("gemini-3-flash-preview");
    let body = sent(
        &wire,
        with(
            GenerationOptions::default()
                .reasoning(Effort::High)
                .seed(3)
                .stop(["END"])
                .service_tier(ServiceTier::Priority),
        )
        .temperature(0.1),
    )
    .expect("Interactions options");
    assert_eq!(
        body["generation_config"],
        json!({"temperature": 0.1, "thinking_level": "high", "seed": 3, "stop_sequences": ["END"]})
    );
    assert_eq!(body["service_tier"], "priority");
    for options in [
        GenerationOptions::default().reasoning(Reasoning::Off),
        GenerationOptions::default().top_p(0.5),
        GenerationOptions::default().cache(CacheRetention::Long),
    ] {
        assert!(refused(sent(&wire, with(options))).is_some());
    }
    let hydrogen = interactions("gemini-4-hydrogen");
    assert_eq!(
        sent(
            &hydrogen,
            with(GenerationOptions::default().reasoning(Effort::XHigh))
        )
        .expect("4 Hydrogen takes `xhigh`")["generation_config"]["thinking_level"],
        "xhigh"
    );
    for w in [&wire, &interactions("gemini-5-unlisted")] {
        assert!(
            refused(sent(
                w,
                with(GenerationOptions::default().reasoning(Effort::XHigh))
            ))
            .is_some()
        );
    }
}

#[test]
fn a_resumed_interaction_refuses_options_and_raw_params() {
    let resume = InteractionResume::new(GeminiConfig::new("k"), "interaction-1");
    assert_eq!(
        refused(sent(&resume, with(GenerationOptions::default().seed(1)))),
        Some("seed")
    );
    assert_eq!(
        sent(
            &resume,
            with(
                GenerationOptions::default()
                    .seed(1)
                    .on_unsupported(OnUnsupported::Ignore)
            )
        )
        .expect("ignored option leaves empty read"),
        Value::Null
    );
    let err = sent(
        &resume,
        CompletionRequest::new("hi").additional_params(json!({"stream": true})),
    )
    .expect_err("raw parameters refused");
    assert!(err.to_string().contains("additional_params"), "{err}");
    for request in [
        CompletionRequest::new("hi").additional_params(json!({"tools": [{"googleSearch": {}}]})),
        CompletionRequest::new("hi").provider_tool(ProviderToolDefinition::new("googleSearch")),
    ] {
        let err = sent(&resume, request).expect_err("raw tools refused");
        assert!(err.to_string().contains("additional_params.tools"), "{err}");
    }
}

#[test]
fn uncatalogued_names_keep_specific_prefixes_and_unknown_families() {
    let named = |model| super::thinking(ModelFacts::builtin(), model);
    let budget = |model| {
        let thinking = named(model);
        assert_eq!(thinking.levels(), Some(&[][..]), "{model}");
        (thinking.budget().cloned(), thinking.can_disable())
    };
    assert_eq!(
        budget("gemini-2.5-flash-lite-future"),
        (Some(512..=24_576), Some(true))
    );
    assert_eq!(
        budget("gemini-2.5-flash-future"),
        (Some(0..=24_576), Some(true))
    );
    for model in ["gemini-3-pro", "gemini-3-pro-preview-future"] {
        let levels = [Effort::Low, Effort::High];
        assert_eq!(named(model).levels(), Some(&levels[..]), "{model}");
        assert_eq!(named(model).can_disable(), Some(false), "{model}");
    }
    let levels = [Effort::Low, Effort::Medium, Effort::High];
    assert_eq!(named("gemini-3.1-pro-latest").levels(), Some(&levels[..]));
    for model in [
        "gemini-4-neon-high",
        "gemini-3.9-flash",
        "gemini-2.1-pro",
        "unknown",
    ] {
        let unknown = matches!(named(model), ReasoningSupport::Unknown { .. });
        assert!(unknown, "{model}");
    }
    assert_eq!(named("gemini-2.0-flash-future"), &ReasoningSupport::None);
}

/// A refresh that drops a family's entry, or its controls, would leave the
/// family's unlisted ids unchecked.
#[test]
fn every_family_thinks_like_a_built_in_entry_that_lists_its_controls() {
    for (name, id) in super::FAMILIES {
        let spec = ModelFacts::builtin().for_model(crate::providers::gemini::PROVIDER_NAME, id);
        let spec = spec.unwrap_or_else(|| panic!("{id} is not in the catalog"));
        let listed = matches!(spec.reasoning, ReasoningSupport::Listed { .. });
        assert!(listed, "{id}");
        assert_eq!(super::named_thinking(name), &spec.reasoning, "{name}");
    }
}

/// A row that lists levels takes those, whatever budget it lists too, and a
/// row that lists no controls goes by its family.
#[test]
fn a_rows_levels_outrank_its_budget_and_a_row_without_controls_goes_by_family() {
    use super::{Api, Mapping, Route, thinking};
    use crate::catalog::ModelSpec;
    use crate::providers::registry::ProviderId;

    let bound = |model: &str, reasoning| {
        let vendor = ProviderId::catalog(crate::providers::gemini::PROVIDER_NAME);
        let mut spec = ModelSpec::new(vendor.expect("a catalog provider"), model);
        spec.reasoning = reasoning;
        ModelFacts::new(spec)
    };
    let both = ReasoningSupport::Listed {
        levels: vec![Effort::Low],
        budget: Some(0..=100),
        can_disable: true,
        default: None,
    };
    let facts = bound("gemini-both", both);
    let sent = |reasoning: Reasoning| {
        let api = Api::GenerateContent(Route::Rest);
        match api.reasoning(thinking(&facts, "gemini-both"), &reasoning) {
            Mapping::Send(value) => Some(value["generationConfig"]["thinkingConfig"].clone()),
            _ => None,
        }
    };
    assert_eq!(
        sent(Effort::Low.into()),
        Some(json!({"thinkingLevel": "low"}))
    );
    assert_eq!(
        sent(Reasoning::Off),
        Some(json!({"thinkingLevel": "minimal"}))
    );
    assert_eq!(sent(Reasoning::Budget { tokens: 50 }), None);

    let unlisted = bound(
        "gemini-2.5-pro",
        ReasoningSupport::Unknown { default: None },
    );
    let family = thinking(&unlisted, "gemini-2.5-pro");
    assert_eq!(family.budget(), Some(&(128..=32_768)));
}
