//! What the catalog promises: the checked-in data loads whole, lookups and
//! references find the model they name, overrides win field by field, and
//! `validate` refuses what the model does not take.

use super::*;
use crate::completion::{CacheRetention, Effort, GenerationOptions, Reasoning};
use crate::json_utils::remove_preserving_order;

fn options(reasoning: impl Into<Reasoning>) -> GenerationOptions {
    GenerationOptions::default().reasoning(reasoning)
}

/// A models.dev-style file read by the lenient reader.
fn models_dev(json: &str) -> Result<Catalog, CatalogError> {
    Catalog::from_models_dev(json).map(|(catalog, _)| catalog)
}

/// An override file read by the strict reader, every model in it new.
fn strict(json: &str) -> Result<Catalog, OverrideErrors> {
    Catalog::from_overrides(json, &Catalog::default())
}

fn spec<'a>(catalog: &'a Catalog, vendor: &str, model: &str) -> &'a ModelSpec {
    let provider = ProviderId::catalog(vendor).expect("a known vendor");
    catalog
        .get_exact(provider, model)
        .unwrap_or_else(|| panic!("{vendor}/{model} is listed"))
}

const SAMPLE: &str = r#"{
  "anthropic": {"name": "Anthropic", "models": {
    "claude-x": {
      "name": "Claude X",
      "reasoning": true,
      "reasoning_options": [
        {"type": "effort", "values": ["low", "medium", "high", "max"]},
        {"type": "budget_tokens", "min": 1024}
      ],
      "tool_call": true,
      "modalities": {"input": ["text", "image", "pdf"], "output": ["text"]},
      "limit": {"context": 200000, "input": 180000, "output": 64000},
      "cost": {
        "input": 3, "output": 15, "cache_read": 0.3,
        "tiers": [{"input": 6, "output": 22.5, "tier": {"type": "context", "size": 200000}}]
      },
      "description": "A model for tests",
      "interleaved": {"field": "reasoning_content"},
      "release_date": "2026-01-01",
      "status": "beta",
      "experimental": {"modes": {"fast": {"cost": {"input": 6, "output": 30}, "provider": {"body": {"service_tier": "priority"}}}}},
      "rig": {"reasoning_default": "high", "cache": ["none", "short", "long"], "adaptive_thinking": true}
    }
  }},
  "google": {"models": {
    "gemini-x": {"reasoning": true, "reasoning_options": [{"type": "toggle"}, {"type": "budget_tokens", "min": 0, "max": 24576}], "status": "deprecated"}
  }},
  "groq": {"models": {
    "qwen-x": {"reasoning": true, "reasoning_options": [{"type": "effort", "values": ["none", "default", "low", "high"]}]}
  }},
  "amazon-bedrock": {"models": {"us.anthropic.claude-x-v1:0": {"name": "Claude X"}}},
  "a-provider-rig-does-not-serve": {"models": {"m": {"name": "M"}}}
}"#;

#[test]
fn the_checked_in_catalog_loads_whole() {
    let (catalog, skipped) = Catalog::from_models_dev(BUILTIN).expect("the checked-in data parses");
    assert_eq!(skipped, [], "every row reads");
    if let Err(errors) = Catalog::from_overrides(BUILTIN, &catalog) {
        panic!("the checked-in data names only keys rig reads: {errors}");
    }
    assert!(catalog.iter().count() > 1000, "{}", catalog.iter().count());
    assert_eq!(
        Catalog::builtin().iter().count(),
        catalog.iter().count(),
        "builtin() is the checked-in data"
    );
    let mut previous: Option<(&str, &str)> = None;
    for spec in catalog.iter() {
        let key = (spec.provider.vendor(), spec.id.as_str());
        assert!(previous < Some(key), "sorted and unique: {key:?}");
        previous = Some(key);
    }
}

#[test]
fn a_mode_override_keeps_unmentioned_rates_and_provider_fields() {
    let base = models_dev(SAMPLE).expect("parses");
    let changes = Catalog::from_overrides(
        r#"{
        "anthropic": {"models": {"claude-x": {"experimental": {"modes": {
            "fast": {"cost": {"input": 8}, "provider": {"body": {"extra": null}}},
            "new": {"cost": {"input": 4}}
        }}}}}
    }"#,
        &base,
    )
    .expect("valid override");
    let updated = base.with_overrides(&changes);
    let modes = &spec(&updated, "anthropic", "claude-x").details.modes;
    let fast = modes.get("fast").expect("existing mode");
    let rates = fast.cost.expect("listed");
    assert_eq!((rates.input, rates.output), (Some(8.0), Some(30.0)));
    assert_eq!(
        fast.provider.as_ref().and_then(|p| p.body.as_ref()),
        Some(&serde_json::json!({"service_tier": "priority", "extra": null}))
    );
    assert!(modes.contains_key("new"));
}

#[test]
fn a_models_dev_row_becomes_a_spec() {
    let catalog = models_dev(SAMPLE).expect("parses");
    let claude = spec(&catalog, "anthropic", "claude-x");
    assert_eq!(claude.display_name, "Claude X");
    assert_eq!(claude.context_window, Some(200_000));
    assert_eq!(claude.max_input_tokens, Some(180_000));
    assert_eq!(claude.input_limit(), Some(180_000));
    assert_eq!(claude.max_output_tokens, Some(64_000));
    assert_eq!(claude.output_limit(), Some(64_000));
    let details = &claude.details;
    assert_eq!(details.description.as_deref(), Some("A model for tests"));
    assert_eq!(details.release_date.as_deref(), Some("2026-01-01"));
    assert_eq!(details.status.as_deref(), Some("beta"));
    assert_eq!(
        details.interleaved,
        Some(Interleaved::Field {
            field: "reasoning_content".to_owned()
        })
    );
    assert!(
        details
            .output
            .is_some_and(|output| output.text && !output.image)
    );
    let tier = details.cost.tiers.first().expect("a tier");
    assert_eq!((tier.tier.size, tier.rates.input), (200_000, Some(6.0)));
    let fast = details.modes.get("fast").expect("a fast mode");
    assert_eq!(fast.cost.and_then(|cost| cost.output), Some(30.0));
    let body = fast
        .provider
        .as_ref()
        .and_then(|provider| provider.body.clone());
    assert_eq!(body, Some(serde_json::json!({"service_tier": "priority"})));
    assert!(claude.input.text && claude.input.image && claude.input.pdf);
    assert!(!claude.input.audio && !claude.input.video);
    assert!(claude.tools && !claude.structured_output && !claude.deprecated);
    assert!(claude.reasoning.supported());
    assert_eq!(
        claude.reasoning.levels(),
        Some(&[Effort::Low, Effort::Medium, Effort::High, Effort::Max][..])
    );
    assert_eq!(
        claude.reasoning.budget().cloned(),
        Some(1024..=64_000),
        "max: the output limit"
    );
    assert_eq!(claude.reasoning.can_disable(), Some(false));
    assert_eq!(claude.reasoning.default_effort(), Some(Effort::High));
    assert_eq!(
        claude.caching.retention,
        [
            CacheRetention::None,
            CacheRetention::Short,
            CacheRetention::Long
        ]
    );
    assert!(claude.compat.adaptive_thinking && !claude.compat.binds_context);
    let pricing = claude.pricing.as_ref().expect("priced");
    assert_eq!((pricing.input, pricing.output), (3.0, 15.0));
    assert_eq!((pricing.cache_read, pricing.cache_write), (Some(0.3), None));

    let gemini = spec(&catalog, "gcp.gemini", "gemini-x");
    assert_eq!(
        gemini.reasoning.can_disable(),
        Some(true),
        "a toggle turns it off"
    );
    assert_eq!(gemini.reasoning.budget().cloned(), Some(0..=24_576));
    assert!(gemini.deprecated);
    assert_eq!(gemini.pricing, None);

    let qwen = spec(&catalog, "groq", "qwen-x");
    assert_eq!(
        qwen.reasoning.levels(),
        Some(&[Effort::Low, Effort::High][..]),
        "`default` dropped"
    );
    assert_eq!(
        qwen.reasoning.can_disable(),
        Some(true),
        "`none` turns it off"
    );

    assert_eq!(
        catalog.iter().count(),
        4,
        "a provider rig does not serve is skipped"
    );
}

#[test]
fn an_override_wins_field_by_field() {
    let base = models_dev(SAMPLE).expect("parses");
    let overrides = Catalog::from_overrides(
        r#"{"anthropic": {"models": {
            "claude-x": {"limit": {"output": 128000}, "cost": {"input": 5}, "rig": {"binds_context": true, "prefill": true}},
            "claude-y": {"name": "Claude Y", "reasoning": false, "tool_call": true, "modalities": {"input": ["text"]}}
        }}}"#,
        &base,
    )
    .expect("parses");
    let catalog = base.with_overrides(&overrides);
    let claude = spec(&catalog, "anthropic", "claude-x");
    assert_eq!(claude.max_output_tokens, Some(128_000));
    assert_eq!(claude.context_window, Some(200_000), "kept");
    assert_eq!(claude.reasoning.budget().cloned(), Some(1024..=128_000));
    let pricing = claude.pricing.as_ref().expect("priced");
    assert_eq!((pricing.input, pricing.output), (5.0, 15.0));
    assert!(claude.compat.binds_context && claude.compat.adaptive_thinking);
    assert!(claude.compat.prefill);
    assert_eq!(
        claude.reasoning.default_effort(),
        Some(Effort::High),
        "kept"
    );
    assert_eq!(
        spec(&catalog, "anthropic", "claude-y").display_name,
        "Claude Y"
    );
    assert_eq!(catalog.iter().count(), 5);

    assert_eq!(base.iter().count(), 4, "the base is unchanged");
    assert_eq!(
        spec(&base, "anthropic", "claude-x").max_output_tokens,
        Some(64_000)
    );
    let shared = |catalog: &Catalog, vendor: &str, model: &str| {
        let position = catalog.position(vendor, model).expect("listed");
        Arc::clone(&catalog.entries.get(position).expect("in range").spec)
    };
    assert!(
        Arc::ptr_eq(
            &shared(&base, "gcp.gemini", "gemini-x"),
            &shared(&catalog, "gcp.gemini", "gemini-x")
        ),
        "a row the override leaves alone is shared, not copied"
    );
}

#[test]
fn cloning_a_catalog_shares_its_rows() {
    let builtin = Catalog::builtin();
    let copy = builtin.clone();
    assert!(Arc::ptr_eq(&builtin.entries, &copy.entries));
    let unchanged = builtin.with_overrides(&Catalog::default());
    assert!(Arc::ptr_eq(&builtin.entries, &unchanged.entries));
}

#[test]
fn references_name_a_vendor_and_a_model() {
    let catalog = models_dev(SAMPLE).expect("parses");
    let id = |reference: &str| {
        catalog
            .resolve(reference)
            .ok()
            .map(|resolved| resolved.spec.id.clone())
    };
    for reference in ["anthropic/claude-x", "anthropic/anthropic:claude-x"] {
        assert_eq!(id(reference).as_deref(), Some("claude-x"), "{reference}");
    }
    assert_eq!(
        catalog
            .resolve("aws_bedrock/us.anthropic.claude-x-v1:0")
            .ok()
            .map(|resolved| resolved.spec.provider.vendor()),
        Some("aws_bedrock"),
        "a `:` inside the model id leaves `vendor/model`"
    );
    for missing in [
        "claude-x",
        "anthropic:claude-x",
        "anthropic/",
        "/claude-x",
        "anthropic/claude-x-1",
        "",
    ] {
        assert_eq!(id(missing), None, "{missing}");
    }
    let openrouter = Catalog::builtin()
        .resolve("openrouter/anthropic/claude-sonnet-4.5")
        .expect("OpenRouter lists it");
    assert_eq!(openrouter.spec.id, "anthropic/claude-sonnet-4.5");
    let found = catalog.resolve("anthropic/claude-x").expect("listed");
    let again = catalog
        .resolve("anthropic/anthropic:claude-x")
        .expect("listed");
    assert!(Arc::ptr_eq(&found.shared(), &again.shared()), "not copied");
}

/// `get` and `resolve` follow one rule: the id as listed, else the longest
/// listed id the requested one extends with `-20` and a year. The result
/// says which step matched; `get_exact` takes the first step only.
#[test]
fn one_rule_finds_an_id_or_a_dated_snapshot_of_it() {
    let catalog = models_dev(SAMPLE).expect("parses");
    let anthropic = ProviderId::catalog("anthropic").expect("a known vendor");
    let matched = |model: &str| catalog.get(anthropic, model).map(|found| found.matched);
    assert_eq!(matched("claude-x"), Some(Matched::Exact));
    for model in [
        "claude-x-20251001",
        "claude-x-2025-10-01",
        "claude-x-20260601-v1:0",
    ] {
        assert_eq!(
            matched(model),
            Some(Matched::SnapshotOf("claude-x".to_owned())),
            "{model}"
        );
        assert_eq!(catalog.get_exact(anthropic, model), None, "{model}");
        assert_eq!(
            catalog
                .resolve(&format!("anthropic/{model}"))
                .map(|found| found.spec.id.clone()),
            Ok("claude-x".to_owned()),
            "{model}"
        );
    }
    for model in [
        "claude-x-1",
        "claude-x-0",
        "claude-x-25-10-01",
        "claude-x-20b",
        "claude-x-2",
        "claude-x.20251001",
    ] {
        assert_eq!(matched(model), None, "{model}");
    }

    let builtin = Catalog::builtin();
    let id = |model: &str| {
        builtin
            .get(anthropic, model)
            .map(|found| (found.spec.id.as_str(), found.matched))
    };
    assert_eq!(
        id("claude-opus-5-5-20260601-v1:0"),
        Some((
            "claude-opus-5-5",
            Matched::SnapshotOf("claude-opus-5-5".into())
        )),
        "the longest listed id wins over `claude-opus-5`"
    );
    assert_eq!(
        id("claude-haiku-4-5-20251001"),
        Some(("claude-haiku-4-5-20251001", Matched::Exact)),
        "a listed snapshot is its own row"
    );
    assert_eq!(
        id("claude-opus-5.5"),
        None,
        "another spelling is not listed"
    );
    assert_eq!(id("claude-opus-5-5-latest"), None);
}

/// Every listed id finds itself exactly, and its dated snapshot finds that
/// snapshot's own row when listed, else the id.
#[test]
fn get_reads_every_row_and_its_dated_snapshots() {
    let catalog = Catalog::builtin();
    let mut rows = 0;
    for spec in catalog.iter() {
        let found = |model: &str| {
            catalog
                .get(spec.provider, model)
                .map(|found| &found.spec.id)
        };
        assert_eq!(
            catalog
                .get(spec.provider, &spec.id)
                .map(|found| found.matched),
            Some(Matched::Exact),
            "{}",
            spec.id
        );
        for dated in [
            format!("{}-20260601", spec.id),
            format!("{}-2026-06-01", spec.id),
        ] {
            let listed = catalog
                .get_exact(spec.provider, &dated)
                .map(|listed| &listed.id);
            assert_eq!(found(&dated), listed.or(Some(&spec.id)), "{dated}");
        }
        rows += 1;
    }
    assert!(rows > 0, "the built-in catalog has rows");
}

/// A miss names close references to listed models that are not deprecated,
/// closest first, five at most, and says so in its message.
#[test]
fn a_miss_suggests_close_references() {
    let catalog = Catalog::builtin();
    for typo in [
        "anthropic/claude-opus-5.5",
        "antropic/claude-opus-5-5",
        "anthropic/claude-opus-5-55",
    ] {
        let missed = catalog.resolve(typo).expect_err("not listed");
        assert_eq!(missed.reference, typo);
        assert_eq!(
            missed.suggestions.first().map(String::as_str),
            Some("anthropic/claude-opus-5-5"),
            "{typo}: {:?}",
            missed.suggestions
        );
        assert!(missed.suggestions.len() <= 5, "{typo}");
        assert!(
            missed.to_string().contains("did you mean"),
            "{typo}: {missed}"
        );
    }
    let opus = catalog.resolve("anthropic/opus").expect_err("not listed");
    assert!(!opus.suggestions.is_empty(), "a part of an id finds models");
    for suggestion in &opus.suggestions {
        let found = catalog.resolve(suggestion).expect("a suggestion is listed");
        assert!(!found.spec.deprecated, "{suggestion}");
        assert!(suggestion.contains("opus"), "{suggestion}");
    }
    // Nothing close: the vendor's closest models.
    let far = catalog
        .resolve("openai/no-such-model-xyz")
        .expect_err("not listed");
    assert!(!far.suggestions.is_empty(), "{far}");
    assert!(far.suggestions.len() <= 5, "{far}");
    for suggestion in &far.suggestions {
        assert!(suggestion.starts_with("openai/"), "{suggestion}");
    }
    let nothing = catalog
        .resolve("nowhere/qqqqqqqqqqqqqqqqqqqq")
        .expect_err("not listed");
    assert_eq!(nothing.suggestions, Vec::<String>::new());
    assert_eq!(
        nothing.to_string(),
        "the catalog lists no model `nowhere/qqqqqqqqqqqqqqqqqqqq`"
    );
}

#[test]
fn edit_distance_counts_single_character_edits() {
    assert_eq!(lookup::edit_distance("", ""), 0);
    assert_eq!(lookup::edit_distance("abc", ""), 3);
    assert_eq!(lookup::edit_distance("", "abc"), 3);
    assert_eq!(lookup::edit_distance("antropic", "anthropic"), 1);
    assert_eq!(lookup::edit_distance("kitten", "sitting"), 3);
    assert_eq!(lookup::edit_distance("5.5", "5-5"), 1);
    // A swap of two adjacent characters is one edit.
    assert_eq!(lookup::edit_distance("inptu", "input"), 1);
    assert_eq!(lookup::edit_distance("ab", "ba"), 1);
    assert_eq!(lookup::edit_distance("猫犬αβ", "犬猫βα"), 2);
    assert_eq!(lookup::edit_distance("ca", "abc"), 3);
    assert_eq!(lookup::edit_distance("output", "input"), 3);
}

#[test]
fn closest_name_finds_a_typo_and_not_another_word() {
    assert_eq!(
        lookup::closest_name("inptu", ["output", "input"]),
        Some("input")
    );
    assert_eq!(lookup::closest_name("output", ["input"]), None);
    // A short word still allows one edit; a tie goes to the name sorting first.
    assert_eq!(lookup::closest_name("ab", ["ac", "aa"]), Some("aa"));
}

#[test]
fn catalog_only_providers_have_entries_and_no_preset() {
    let catalog = models_dev(SAMPLE).expect("parses");
    let bedrock = spec(&catalog, "aws_bedrock", "us.anthropic.claude-x-v1:0");
    assert!(!bedrock.provider.is_registered());
    assert_eq!(bedrock.provider.format(), None);
    assert_eq!(bedrock.provider.to_string(), "aws_bedrock");
    assert!(bedrock.provider.config("key").is_none());
    let id: ProviderId = serde_json::from_str("\"aws_bedrock\"").expect("reads back");
    assert_eq!(id, bedrock.provider);
}

#[test]
fn validate_refuses_what_the_model_does_not_take() {
    let catalog = models_dev(SAMPLE).expect("parses");
    let claude = spec(&catalog, "anthropic", "claude-x");
    assert!(claude.validate(&options(Effort::High)).is_ok());
    assert!(
        claude
            .validate(&options(Reasoning::Budget { tokens: 2048 }))
            .is_ok()
    );
    let refused = claude
        .validate(&options(Effort::XHigh))
        .expect_err("no xhigh");
    assert_eq!(refused.option, "reasoning");
    assert_eq!(refused.provider, "anthropic");
    assert_eq!(refused.model, "claude-x");
    assert!(refused.reason.contains("`xhigh`"), "{}", refused.reason);
    assert!(claude.validate(&options(Reasoning::Off)).is_err());
    assert!(
        claude
            .validate(&options(Reasoning::Budget { tokens: 512 }))
            .is_err()
    );
    assert!(
        claude
            .validate(&GenerationOptions::default().cache(CacheRetention::Long))
            .is_ok()
    );

    let gemini = spec(&catalog, "gcp.gemini", "gemini-x");
    assert!(gemini.validate(&options(Reasoning::Off)).is_ok());
    let refused = gemini
        .validate(&options(Effort::Low))
        .expect_err("budget only");
    assert!(refused.reason.contains("budget"), "{}", refused.reason);
    let refused = gemini
        .validate(&options(Reasoning::Budget { tokens: 30_000 }))
        .expect_err("over the range");
    assert!(refused.reason.contains("0 to 24576"), "{}", refused.reason);
    assert!(
        gemini
            .validate(&GenerationOptions::default().cache(CacheRetention::Long))
            .is_ok(),
        "unknown caching refuses nothing"
    );

    let bedrock = spec(&catalog, "aws_bedrock", "us.anthropic.claude-x-v1:0");
    assert!(bedrock.validate(&options(Reasoning::Off)).is_ok());
    let refused = bedrock
        .validate(&options(Effort::Low))
        .expect_err("no reasoning");
    assert_eq!(refused.reason, "the model does not reason");
}

/// A reasoning row that lists no options is unknown and refuses nothing;
/// only the hand-entered `"reasoning_control": "none"` makes it refuse.
#[test]
fn a_reasoning_row_without_options_is_unknown_unless_it_says_none() {
    let catalog = models_dev(
        r#"{"openrouter": {"models": {
            "listed-nothing": {"reasoning": true, "reasoning_options": []},
            "absent": {"reasoning": true, "rig": {"reasoning_default": "medium"}},
            "unread-kind": {"reasoning": true, "reasoning_options": [{"type": "levels"}]},
            "rejects": {"reasoning": true, "reasoning_options": [], "rig": {"reasoning_control": "none"}}
        }}}"#,
    )
    .expect("parses");
    for model in ["listed-nothing", "absent", "unread-kind"] {
        let unknown = spec(&catalog, "openrouter", model);
        assert!(
            matches!(unknown.reasoning, ReasoningSupport::Unknown { .. }),
            "{model}: {:?}",
            unknown.reasoning
        );
        assert!(unknown.reasoning.supported() && unknown.reasoning.levels().is_none());
        assert_eq!(unknown.reasoning.can_disable(), None);
        for reasoning in [
            Reasoning::Off,
            Reasoning::Effort(Effort::XHigh),
            Reasoning::Budget { tokens: 1 },
        ] {
            assert!(unknown.validate(&options(reasoning)).is_ok(), "{model}");
        }
    }
    assert_eq!(
        spec(&catalog, "openrouter", "absent")
            .reasoning
            .default_effort(),
        Some(Effort::Medium)
    );

    let rejects = spec(&catalog, "openrouter", "rejects");
    assert_eq!(rejects.reasoning.levels(), Some(&[][..]));
    assert_eq!(rejects.reasoning.can_disable(), Some(false));
    for reasoning in [
        Reasoning::Off,
        Reasoning::Effort(Effort::High),
        Reasoning::Budget { tokens: 2048 },
    ] {
        assert!(rejects.validate(&options(reasoning)).is_err());
    }
}

/// The shipped rows keep the distinction: OpenAI's o1-mini rejects every
/// reasoning control, a gateway row with no options refuses none.
#[test]
fn the_builtin_catalog_tells_unknown_from_none() {
    let builtin = Catalog::builtin();
    let o1_mini = spec(builtin, "openai", "o1-mini");
    assert_eq!(o1_mini.reasoning.levels(), Some(&[][..]));
    assert!(o1_mini.validate(&options(Effort::Low)).is_err());
    let unknown = builtin
        .iter()
        .filter(|spec| matches!(spec.reasoning, ReasoningSupport::Unknown { .. }))
        .collect::<Vec<_>>();
    assert!(unknown.len() > 100, "{} unknown rows", unknown.len());
    assert!(
        unknown
            .iter()
            .all(|spec| spec.validate(&options(Effort::High)).is_ok())
    );
}

/// A spec's row keeps its reasoning state when laid over a row that says
/// otherwise.
#[test]
fn a_spec_row_carries_its_reasoning_state() {
    let openai = ProviderId::catalog("openai").expect("a known vendor");
    let states = [
        ReasoningSupport::Unknown {
            default: Some(Effort::Low),
        },
        ReasoningSupport::Listed {
            levels: Vec::new(),
            budget: None,
            can_disable: false,
            default: None,
        },
        ReasoningSupport::None,
    ];
    for state in states {
        let row = ModelSpec::new(openai, "o1-mini")
            .with_reasoning(state.clone())
            .to_row_json();
        let overrides =
            strict(&serde_json::json!({"openai": {"models": {"o1-mini": row}}}).to_string())
                .expect("parses");
        for base in [
            Catalog::builtin().clone(),
            models_dev(SAMPLE).expect("parses"),
        ] {
            let catalog = base.with_overrides(&overrides);
            assert_eq!(spec(&catalog, "openai", "o1-mini").reasoning, state);
        }
    }
}

#[test]
fn a_cache_retention_the_model_does_not_honour_is_refused() {
    let catalog = models_dev(r#"{"openai": {"models": {"m": {"rig": {"cache": ["short"]}}}}}"#)
        .expect("parses");
    let model = spec(&catalog, "openai", "m");
    let refused = model
        .validate(&GenerationOptions::default().cache(CacheRetention::Long))
        .expect_err("short only");
    assert_eq!(refused.option, "cache");
    assert!(refused.reason.contains("`long`"), "{}", refused.reason);
    assert!(
        model
            .validate(&GenerationOptions::default().cache(CacheRetention::Short))
            .is_ok()
    );
}

/// A reply never outgrows the window, so a listed output limit above it
/// is held to it; with no window known the listed limit stands.
#[test]
fn the_output_limit_is_held_to_the_window() {
    let ollama = ProviderId::catalog("ollama").expect("a known vendor");
    let spec = ModelSpec::new(ollama, "m").with_max_output_tokens(262_144);
    assert_eq!(spec.output_limit(), Some(262_144));
    assert_eq!(
        spec.with_context_window(131_072).output_limit(),
        Some(131_072)
    );
    assert_eq!(
        ModelSpec::new(ollama, "m")
            .with_context_window(8_192)
            .output_limit(),
        None
    );
}

/// A spec built in code starts with nothing known, is added whole by
/// `insert`, and takes an override field by field like any other row.
#[test]
fn a_spec_built_in_code_joins_the_catalog() {
    let ollama = ProviderId::catalog("ollama").expect("a known vendor");
    let bare = ModelSpec::new(ollama, "qwen3:4b");
    assert_eq!(bare.display_name, "qwen3:4b");
    assert_eq!((bare.context_window, bare.max_output_tokens), (None, None));
    assert!(bare.input.text && !bare.input.image);
    assert!(!bare.reasoning.supported() && !bare.tools && !bare.deprecated);
    assert_eq!((bare.pricing.as_ref(), bare.sampling), (None, None));
    assert_eq!(bare.compat, Compat::default());

    let mut catalog = Catalog::builtin().clone();
    catalog.insert(
        bare.with_context_window(32_768)
            .with_tools(true)
            .with_pricing(Pricing::new(0.1, 0.4).with_cache_read(0.01))
            .with_compat(
                Compat::default()
                    .with_reasoning_field("reasoning_content")
                    .with_prefill(true),
            ),
    );
    let qwen = spec(&catalog, "ollama", "qwen3:4b");
    assert_eq!(qwen.context_window, Some(32_768));
    assert!(qwen.tools && qwen.compat.prefill);
    assert_eq!(
        qwen.compat.reasoning_field.as_deref(),
        Some("reasoning_content")
    );
    assert!(
        Catalog::builtin()
            .get_exact(ollama, "qwen3:4b")
            .is_none_or(|listed| listed != qwen),
        "the built-in catalog is unchanged"
    );

    let overrides = Catalog::from_overrides(
        r#"{"ollama": {"models": {"qwen3:4b": {"limit": {"output": 8192}}}}}"#,
        &catalog,
    )
    .expect("the model is listed in the catalog it is laid over");
    let overridden = catalog.with_overrides(&overrides);
    let qwen = spec(&overridden, "ollama", "qwen3:4b");
    assert_eq!(qwen.max_output_tokens, Some(8192));
    assert_eq!(qwen.context_window, Some(32_768), "kept");
    assert!(qwen.compat.prefill, "kept");
    assert_eq!(
        qwen.pricing,
        Some(Pricing::new(0.1, 0.4).with_cache_read(0.01))
    );

    let mut sample = models_dev(SAMPLE).expect("parses");
    let anthropic = ProviderId::catalog("anthropic").expect("a known vendor");
    sample.insert(ModelSpec::new(anthropic, "claude-x"));
    let replaced = spec(&sample, "anthropic", "claude-x");
    assert_eq!(
        replaced,
        &ModelSpec::new(anthropic, "claude-x"),
        "replaced whole"
    );
    assert_eq!(sample.iter().count(), 4);
}

/// An override lifts a built-in Chat Completions tool rule with `any`.
#[test]
fn an_override_lifts_the_chat_tool_rule() {
    let builtin = Catalog::builtin();
    assert_eq!(
        spec(builtin, "openai", "gpt-6.1-terra").compat.chat_tools,
        Some(ChatTools::Never)
    );
    let overrides = Catalog::from_overrides(
        r#"{"openai": {"models": {"gpt-6.1-terra": {"rig": {"chat_tools": "any"}}}}}"#,
        builtin,
    )
    .expect("the model is listed in the built-in catalog");
    let lifted = builtin.with_overrides(&overrides);
    assert_eq!(
        spec(&lifted, "openai", "gpt-6.1-terra").compat.chat_tools,
        Some(ChatTools::Any)
    );
}

/// Every built-in spec reads back from its serde form and from its override
/// row, so a spec a program changed can be saved either way.
#[test]
fn every_spec_round_trips_through_serde_and_its_row() {
    for spec in Catalog::builtin().iter() {
        let json = serde_json::to_string(spec).expect("serializes");
        let read: ModelSpec = serde_json::from_str(&json).expect("reads back");
        assert_eq!(&read, spec, "{json}");

        let vendor = spec.provider.vendor();
        let file =
            serde_json::json!({ vendor: { "models": { spec.id.as_str(): spec.to_row_json() } } });
        let catalog = strict(&file.to_string()).expect("the row reads");
        assert_eq!(
            catalog.iter().collect::<Vec<_>>(),
            [spec],
            "{vendor}/{}",
            spec.id
        );
    }
}

/// A row from a spec replaces every fact the spec knows when laid over
/// another row, and keeps the facts it does not know.
#[test]
fn a_spec_row_overrides_what_the_spec_knows() {
    let anthropic = ProviderId::catalog("anthropic").expect("a known vendor");
    let row = ModelSpec::new(anthropic, "claude-x")
        .with_display_name("Claude X2")
        .to_row_json();
    let overrides =
        strict(&serde_json::json!({"anthropic": {"models": {"claude-x": row}}}).to_string())
            .expect("parses");
    let catalog = models_dev(SAMPLE)
        .expect("parses")
        .with_overrides(&overrides);
    let claude = spec(&catalog, "anthropic", "claude-x");
    assert_eq!(claude.display_name, "Claude X2");
    assert!(!claude.reasoning.supported() && !claude.tools && !claude.input.image);
    assert!(!claude.compat.adaptive_thinking);
    assert_eq!(
        claude.context_window,
        Some(200_000),
        "an unknown limit is kept"
    );
    assert!(claude.pricing.is_some(), "unknown prices are kept");
}

/// Claude models before 4.6 continue a prefilled reply; later ones refuse
/// it (Anthropic's prompting guide), and a gateway row carries the fact.
#[test]
fn the_catalog_says_which_models_continue_a_prefill() {
    let catalog = Catalog::builtin();
    for (vendor, model, prefill) in [
        ("anthropic", "claude-haiku-4-5", true),
        ("anthropic", "claude-opus-4-5", true),
        ("vertexai", "claude-haiku-4-5@20251001", true),
        ("anthropic", "claude-opus-4-6", false),
        ("anthropic", "claude-opus-5-5", false),
        ("openai", "gpt-5.4", false),
    ] {
        assert_eq!(
            spec(catalog, vendor, model).compat.prefill,
            prefill,
            "{vendor}/{model}"
        );
    }
}

/// A gateway row of a Claude model carries the Anthropic model's wire facts
/// itself, so no reader rewrites its id into Anthropic's spelling.
#[test]
fn gateway_rows_of_a_claude_model_carry_its_facts() {
    let catalog = Catalog::builtin();
    let anthropic = spec(catalog, "anthropic", "claude-opus-5-5");
    assert!(anthropic.compat.binds_context);
    for (vendor, model) in [
        ("aws_bedrock", "us.anthropic.claude-opus-5-5"),
        ("openrouter", "anthropic/claude-opus-5.5"),
        ("vertexai", "claude-opus-5-5@default"),
    ] {
        let gateway = spec(catalog, vendor, model);
        assert_eq!(gateway.compat, anthropic.compat, "{vendor}/{model}");
        assert_eq!(gateway.sampling, anthropic.sampling, "{vendor}/{model}");
    }
    assert_eq!(
        spec(catalog, "aws_bedrock", "us.anthropic.claude-opus-5-5").reasoning,
        anthropic.reasoning,
        "Bedrock takes Anthropic's own reasoning fields"
    );
}

/// A row's `rig.format` names the family its model is reached by; without
/// it the vendor's primary applies. A family the vendor is not registered
/// for is an error, and a spec's row carries its family over another row.
#[test]
fn a_row_names_the_family_its_model_is_reached_by() {
    use crate::providers::registry::Format;

    let catalog = models_dev(
        r#"{"zai": {"models": {
            "glm-x": {"name": "GLM X"},
            "glm-y": {"name": "GLM Y", "rig": {"format": "anthropic"}}
        }}}"#,
    )
    .expect("parses");
    let zai = ProviderId::catalog("zai").expect("known");
    let format = |model: &str| catalog.get(zai, model).map(|found| found.spec.format());
    assert_eq!(format("glm-x"), Some(Some(Format::OpenAi)));
    assert_eq!(format("glm-y"), Some(Some(Format::Anthropic)));
    assert_eq!(
        Catalog::builtin()
            .resolve("minimax/MiniMax-M2.7")
            .expect("listed")
            .spec
            .format(),
        Some(Format::Anthropic),
        "MiniMax's primary family is Anthropic's"
    );
    assert_eq!(
        Catalog::builtin()
            .resolve("aws_bedrock/us.anthropic.claude-sonnet-5")
            .expect("listed")
            .spec
            .format(),
        None
    );

    let file = r#"{"openai": {"models": {"gpt-x": {"rig": {"format": "gemini"}}}}}"#;
    let error = Catalog::from_overrides(file, Catalog::builtin())
        .expect_err("OpenAI speaks no Gemini endpoint");
    assert_eq!(
        error.0.iter().map(|e| e.path.as_str()).collect::<Vec<_>>(),
        ["openai.models.gpt-x.rig.format", "openai.models.gpt-x"],
        "{error}"
    );
    let (lenient, skipped) = Catalog::from_models_dev(file).expect("reads");
    assert_eq!(lenient.iter().count(), 0);
    assert_eq!(skipped.len(), 1, "the row is skipped: {skipped:?}");

    // The override replaces the family the base row names.
    let messages = catalog.get_exact(zai, "glm-y").expect("listed").clone();
    let mut chat = messages.clone();
    chat.provider = zai;
    let overrides = strict(&format!(
        r#"{{"zai": {{"models": {{"glm-y": {}}}}}}}"#,
        chat.to_row_json()
    ))
    .expect("parses");
    let laid = catalog.with_overrides(&overrides);
    assert_eq!(
        laid.get_exact(zai, "glm-y").map(ModelSpec::format),
        Some(Some(Format::OpenAi))
    );
    assert_eq!(
        catalog
            .with_overrides(
                &strict(&format!(
                    r#"{{"zai": {{"models": {{"glm-x": {}}}}}}}"#,
                    messages.to_row_json()
                ))
                .expect("parses")
            )
            .get_exact(zai, "glm-x")
            .map(ModelSpec::format),
        Some(Some(Format::Anthropic))
    );
}

/// `refusals` applies the sampling rule beside reasoning and cache: a model
/// that takes no sampling parameters refuses `temperature` and `top_p`, and
/// one that takes them only with reasoning off refuses them while it
/// reasons, which with no `reasoning` set it does when it names a default
/// effort. `validate` checks what the options hold, `top_p` included, and a
/// request whose options are default is not checked.
#[test]
fn refusals_apply_the_sampling_rule_beside_reasoning_and_cache() {
    use crate::completion::CompletionRequest;
    let names = |spec: &ModelSpec, request: &CompletionRequest| -> Vec<String> {
        spec.refusals(request)
            .into_iter()
            .map(|refusal| refusal.option.into_owned())
            .collect()
    };
    let openai = ProviderId::catalog("openai").expect("a known vendor");
    let thinker = ModelSpec::new(openai, "thinker")
        .with_reasoning(ReasoningSupport::Listed {
            levels: vec![Effort::Low, Effort::High],
            budget: None,
            can_disable: true,
            default: Some(Effort::Low),
        })
        .with_caching(CacheSupport {
            retention: vec![CacheRetention::Short],
        })
        .with_sampling(Sampling::ReasoningOff);
    let sampled = CompletionRequest::new("hi").temperature(0.2).top_p(0.9);
    assert_eq!(names(&thinker, &sampled), ["temperature", "top_p"]);
    assert_eq!(
        names(&thinker, &sampled.clone().reasoning(Reasoning::Off)),
        Vec::<String>::new()
    );
    let everything = sampled.clone().reasoning(Effort::Medium).options(
        GenerationOptions::default()
            .reasoning(Effort::Medium)
            .cache(CacheRetention::Long)
            .top_p(0.9),
    );
    assert_eq!(
        names(&thinker, &everything),
        ["reasoning", "cache", "temperature", "top_p"]
    );
    let refusal = &thinker.refusals(&everything)[2];
    assert_eq!(
        (refusal.provider.as_str(), refusal.model.as_str()),
        ("openai", "thinker")
    );
    assert_eq!(
        thinker
            .validate(&GenerationOptions::default().top_p(0.9))
            .map_err(|refusal| refusal.option),
        Err("top_p".into())
    );
    assert!(
        thinker
            .refusals(&CompletionRequest::new("hi").temperature(0.2))
            .is_empty(),
        "default options are not checked"
    );

    let fixed = thinker.clone().with_sampling(Sampling::Never);
    assert_eq!(
        names(&fixed, &sampled.clone().reasoning(Reasoning::Off)),
        ["temperature", "top_p"]
    );
    let undecided = thinker.with_reasoning(ReasoningSupport::Listed {
        levels: vec![Effort::Low],
        budget: None,
        can_disable: true,
        default: None,
    });
    assert!(
        names(&undecided, &sampled).is_empty(),
        "a model that names no default effort and can turn reasoning off is not reasoning"
    );
}

/// Fitting a request to a model takes out only what the model refuses,
/// reasoning first: once a refused effort is the provider default, a model
/// that then does not reason takes `temperature` again.
#[test]
fn fit_takes_out_only_what_the_model_refuses() {
    use crate::completion::CompletionRequest;
    let names = |dropped: Vec<crate::completion::UnsupportedOption>| -> Vec<String> {
        dropped
            .into_iter()
            .map(|refusal| refusal.option.into_owned())
            .collect()
    };
    let openai = ProviderId::catalog("openai").expect("a known vendor");
    let levels = |can_disable| ReasoningSupport::Listed {
        levels: vec![Effort::Low, Effort::High],
        budget: None,
        can_disable,
        default: None,
    };
    let thinker = ModelSpec::new(openai, "thinker")
        .with_reasoning(levels(false))
        .with_caching(CacheSupport {
            retention: vec![CacheRetention::Short],
        })
        .with_sampling(Sampling::ReasoningOff);
    let options = GenerationOptions::default()
        .reasoning(Effort::Medium)
        .cache(CacheRetention::Long)
        .top_p(0.9)
        .seed(7);
    let mut request = CompletionRequest::new("hi")
        .temperature(0.2)
        .options(options);
    assert_eq!(
        names(thinker.fit(&mut request)),
        ["reasoning", "cache", "temperature", "top_p"]
    );
    assert!(thinker.refusals(&request).is_empty());
    assert_eq!(request.options.seed, Some(7), "what it takes stays");

    let optional = thinker.with_reasoning(levels(true));
    let options = GenerationOptions::default().reasoning(Effort::Medium);
    let mut request = CompletionRequest::new("hi")
        .temperature(0.2)
        .options(options);
    assert_eq!(names(optional.fit(&mut request)), ["reasoning"]);
    assert_eq!(request.temperature, Some(0.2), "it no longer reasons");
    assert!(
        optional.fit(&mut request).is_empty(),
        "a fitted request stays"
    );
}

/// The requests the consistency test checks every row with: each reasoning
/// value, each cache retention, the sampling parameters with and without
/// reasoning, and `stop`.
fn option_matrix() -> Vec<crate::completion::CompletionRequest> {
    use crate::completion::CompletionRequest;
    let base = || CompletionRequest::new("hi").max_tokens(4096);
    let mut requests: Vec<CompletionRequest> = [
        Reasoning::Off,
        Reasoning::Effort(Effort::Minimal),
        Reasoning::Effort(Effort::Low),
        Reasoning::Effort(Effort::Medium),
        Reasoning::Effort(Effort::High),
        Reasoning::Effort(Effort::XHigh),
        Reasoning::Effort(Effort::Max),
        Reasoning::Budget { tokens: 2048 },
        Reasoning::Budget { tokens: 30_000 },
    ]
    .into_iter()
    .map(|reasoning| base().reasoning(reasoning))
    .collect();
    for cache in [
        CacheRetention::None,
        CacheRetention::Short,
        CacheRetention::Long,
    ] {
        requests.push(base().options(GenerationOptions::default().cache(cache)));
    }
    requests.push(base().top_p(0.9));
    requests.push(base().temperature(0.5).top_p(0.9));
    requests.push(base().temperature(0.5).reasoning(Effort::High));
    requests.push(base().temperature(0.5).reasoning(Reasoning::Off));
    requests.push(base().stop(["END"]));
    requests
}

/// The options `check` refuses for `request`, or `None` when the request
/// cannot be built for another reason.
fn checked(
    model: &crate::DynModel<crate::operation::Completion>,
    request: &crate::completion::CompletionRequest,
) -> Option<Vec<String>> {
    use crate::completion::CheckError;
    match model.check(request) {
        Ok(()) => Some(Vec::new()),
        Err(CheckError::Unsupported(refused)) => Some(
            refused
                .into_iter()
                .map(|refusal| refusal.option.into_owned())
                .collect(),
        ),
        Err(_) => None,
    }
}

/// `request` without the options in `dropped`, as `check` runs it, under
/// `OnUnsupported::Ignore`: the request the catalog's rules see once the
/// wire's refusals of `dropped` are applied.
fn without(
    request: &crate::completion::CompletionRequest,
    dropped: &[&String],
) -> crate::completion::CompletionRequest {
    let mut request = request.clone();
    if !request.options.is_default() {
        request.options.on_unsupported = Some(crate::completion::OnUnsupported::Ignore);
    }
    let drops = |option: &str| dropped.iter().any(|dropped| *dropped == option);
    let options = &mut request.options;
    if drops("reasoning") {
        options.reasoning = None;
    }
    if drops("cache") {
        options.cache = None;
    }
    if drops("top_p") {
        options.top_p = None;
    }
    if drops("stop") {
        options.stop.clear();
    }
    if drops("temperature") {
        request.temperature = None;
    }
    request
}

fn option_names(refusals: Vec<crate::completion::UnsupportedOption>) -> Vec<String> {
    refusals
        .into_iter()
        .map(|refusal| refusal.option.into_owned())
        .collect()
}

/// `validate` and the wires share one rule set. For every row rig-core
/// connects and a matrix of requests, on the row's own wire:
///
/// - a request [`ModelSpec::refusals`] refuses, `DynModel::check` refuses,
///   and `validate`'s refusal is one of them;
/// - every option the catalog's rules refuse once the wire's own refusals
///   are applied, `check` refuses too;
/// - every other option `check` refuses, the wire refuses for that model id
///   when the catalog lists nothing, so it is the wire's own rule (its
///   route, its API or its naming rule) and reads no catalog fact.
///
/// The providers only the catalog knows are served, and checked, by their
/// companion crates.
#[test]
fn check_refuses_what_the_catalog_refuses_and_the_rest_is_the_wires() {
    use crate::providers::registry::ConnectOptions;
    let http = crate::test_utils::RecordingHttpClient::new("{}");
    let options = || {
        ConnectOptions::new()
            .api_key("sk-test")
            .base_url("http://localhost")
            .http(http.clone())
    };
    let requests = option_matrix();
    let empty = Catalog::default();
    let (mut rows, mut cells) = (0, 0);
    let mut disagreements = Vec::new();
    for spec in Catalog::builtin().iter() {
        // A provider only the catalog knows is served by its companion crate.
        let Some(format) = spec.format() else {
            continue;
        };
        let model = Catalog::builtin()
            .connect_with(spec, options())
            .unwrap_or_else(|error| panic!("{}: {error}", spec.id));
        rows += 1;
        let reference = format!("{}/{}", spec.provider.vendor(), spec.id);
        let mut bare = None;
        for request in &requests {
            let Some(refused) = checked(&model, request) else {
                continue;
            };
            cells += 1;
            let mut disagree = |what: String| {
                disagreements.push(format!("{reference}: {what} ({:?})", request.options));
            };
            let catalog = option_names(spec.refusals(request));
            if !catalog.is_empty() && refused.is_empty() {
                disagree(format!("the catalog refuses {catalog:?}, check nothing"));
            }
            if let Err(first) = spec.validate(&request.options)
                && !catalog.contains(&first.option.clone().into_owned())
            {
                disagree(format!("validate's {} is not a refusal", first.option));
            }
            // What `check` refuses beyond the catalog's rules: the wire's own
            // refusals, and the catalog's once those are applied.
            let others: Vec<&String> = refused
                .iter()
                .filter(|option| !catalog.contains(option))
                .collect();
            let after = option_names(spec.refusals(&without(request, &others)));
            for option in after.iter().filter(|option| !refused.contains(option)) {
                disagree(format!("{option} refused by the catalog, not by check"));
            }
            let caught_after = |kept: &String| {
                let dropped: Vec<&String> = others
                    .iter()
                    .copied()
                    .filter(|other| *other != kept)
                    .collect();
                option_names(spec.refusals(&without(request, &dropped))).contains(kept)
            };
            let own: Vec<&String> = others
                .iter()
                .copied()
                .filter(|option| !caught_after(option))
                .collect();
            if own.is_empty() {
                continue;
            }
            let bare = bare.get_or_insert_with(|| {
                empty
                    .connect_with(reference.as_str(), options().format(format))
                    .expect("an unlisted model of a known vendor connects")
            });
            let wire = checked(bare, request).unwrap_or_default();
            for option in own.into_iter().filter(|option| !wire.contains(option)) {
                disagree(format!(
                    "{option} refused by check by a catalog fact `refusals` does not apply"
                ));
            }
        }
    }
    assert!(rows > 1000 && cells > 15_000, "{rows} rows, {cells} cells");
    assert!(
        disagreements.is_empty(),
        "{} disagreements:\n{}",
        disagreements.len(),
        disagreements.join("\n")
    );
}

/// The sync's time reads as a time in 2026 or later, so a file that does
/// not parse, which reads as the Unix epoch, fails here.
#[test]
fn the_generation_time_is_an_rfc_3339_utc_time() {
    let generated = Catalog::generated_at();
    assert!(
        generated > UNIX_EPOCH + Duration::from_secs(1_767_225_600),
        "after 2026"
    );
    assert!(generated <= SystemTime::now(), "not in the future");
}

/// A cache part with tokens and no listed rate is unknown, not priced at
/// the input rate: `total` sums the known parts and says it is a lower
/// bound. No tokens cost nothing whether or not the rate is listed.
#[test]
fn an_unlisted_cache_rate_leaves_its_part_unknown() {
    use crate::completion::Usage;
    let usage = Usage::new()
        .input_tokens(1_000_000)
        .output_tokens(1_000_000)
        .cached_input_tokens(500_000);

    let listed = Pricing::new(2.0, 8.0).with_cache_read(0.5);
    let cost = listed.cost(&usage).expect("input and output reported");
    assert_eq!(cost.cache_read, Some(0.25));
    assert_eq!(cost.cache_write, Some(0.0), "no cache writes");
    assert_eq!(cost.total, 1.0 + 8.0 + 0.25);
    assert!(cost.is_complete());

    let unlisted = Pricing::new(2.0, 8.0);
    let cost = unlisted.cost(&usage).expect("input and output reported");
    assert_eq!((cost.input, cost.output), (Some(1.0), Some(8.0)));
    assert_eq!(cost.cache_read, None, "not the input rate");
    assert_eq!(cost.total, 9.0, "the known parts");
    assert!(!cost.is_complete());

    let uncached = Usage::new().input_tokens(1_000).output_tokens(1_000);
    let cost = unlisted.cost(&uncached).expect("input and output reported");
    assert_eq!((cost.cache_read, cost.cache_write), (Some(0.0), Some(0.0)));
    assert!(cost.is_complete());
}

#[test]
fn a_response_aware_write_cost_preserves_other_parts_and_incompleteness() {
    use crate::completion::Usage;
    let pricing = Pricing::new(4.0, 20.0)
        .with_cache_read(0.2)
        .with_cache_write(5.0);
    let usage = Usage::new()
        .input_tokens(1_000_004)
        .output_tokens(8)
        .cached_input_tokens(400_000)
        .cache_creation_input_tokens(600_000);
    for (write, complete, total) in [(Some(4.8), true, 4.880176), (None, false, 0.080176)] {
        let Some(cost) = pricing.cost_with_cache_write(&usage, write) else {
            panic!("input and output are reported");
        };
        assert_eq!(cost.cache_write, write);
        assert_eq!(cost.is_complete(), complete);
        assert!((cost.total - total).abs() < 1e-12, "{cost:?}");
    }
    assert!(
        pricing
            .cost_with_cache_write(&Usage::new(), Some(0.0))
            .is_none()
    );
}

/// A fetched models.dev copy that contradicts every key the built-in data
/// pins: rig's facts gone, and each pinned value changed.
fn contradicting_models_dev() -> String {
    let mut document: serde_json::Value =
        serde_json::from_str(BUILTIN).expect("the checked-in data parses");
    let sections = document
        .as_object_mut()
        .into_iter()
        .flat_map(|s| s.values_mut());
    for row in sections.filter_map(|section| section.get_mut("models")?.as_object_mut()) {
        for row in row
            .values_mut()
            .filter_map(serde_json::Value::as_object_mut)
        {
            let pinned: Vec<String> = remove_preserving_order(row, "rig")
                .and_then(|mut facts| facts.get_mut("pinned").map(serde_json::Value::take))
                .and_then(|pinned| serde_json::from_value(pinned).ok())
                .unwrap_or_default();
            for key in pinned {
                let flip = |value: Option<&serde_json::Value>| {
                    serde_json::Value::Bool(
                        !value.and_then(serde_json::Value::as_bool).unwrap_or(false),
                    )
                };
                match key.split_once('.') {
                    Some((outer, part)) => {
                        let value = if outer == "cost" { 12345.0 } else { 1.0 };
                        row.entry(outer)
                            .or_insert_with(|| serde_json::json!({}))
                            .as_object_mut()
                            .map(|parts| parts.insert(part.to_owned(), value.into()));
                    }
                    None => {
                        let value = match key.as_str() {
                            "name" => "fetched".into(),
                            "reasoning_options" => serde_json::json!([]),
                            "modalities" => serde_json::json!({"input": ["video"]}),
                            "status" => match row.get("status").and_then(|s| s.as_str()) {
                                Some("deprecated") => "active".into(),
                                _ => "deprecated".into(),
                            },
                            _ => flip(row.get(&key)),
                        };
                        row.insert(key, value);
                    }
                }
            }
        }
    }
    document.to_string()
}

/// A refresh from models.dev keeps every fact the built-in data pins: laid
/// on with `with_models_dev`, a copy that contradicts each of them changes
/// no model, while `with_overrides` would take them all.
#[test]
fn a_models_dev_refresh_keeps_the_facts_rig_pins() {
    let builtin = Catalog::builtin();
    let fetched = models_dev(&contradicting_models_dev()).expect("reads");
    let refreshed = builtin.with_models_dev(&fetched);
    let overridden = builtin.with_overrides(&fetched);
    let mut changed_by_overrides = 0;
    for spec in builtin.iter() {
        let after = refreshed
            .get_exact(spec.provider, &spec.id)
            .expect("still listed");
        assert_eq!(after, spec, "{}/{}", spec.provider.vendor(), spec.id);
        let overridden = overridden.get_exact(spec.provider, &spec.id);
        changed_by_overrides += usize::from(overridden != Some(spec));
    }
    assert!(changed_by_overrides > 500, "{changed_by_overrides}");

    let claude = spec(&refreshed, "anthropic", "claude-haiku-4-5");
    assert_eq!(claude.reasoning.can_disable(), Some(true));
    assert!(
        spec(
            &refreshed,
            "aws_bedrock",
            "us.anthropic.claude-haiku-4-5-20251001-v1:0"
        )
        .validate(&options(Reasoning::Off))
        .is_ok(),
        "a joined fact survives too"
    );
}

/// What rig does not pin follows the fetched copy, and a model only the
/// copy lists is added.
#[test]
fn a_models_dev_refresh_updates_what_rig_does_not_pin() {
    let builtin = Catalog::builtin();
    let pinned = |vendor: &str, model: &str| {
        let provider = ProviderId::catalog(vendor).expect("a known vendor");
        let index = builtin.position(provider.vendor(), model).expect("listed");
        builtin.entries[index].row.pinned().to_vec()
    };
    assert_eq!(pinned("deepseek", "deepseek-v4-flash"), []);
    let fetched = models_dev(
        r#"{
          "deepseek": {"models": {
            "deepseek-v4-flash": {"cost": {"input": 9, "output": 18}, "limit": {"context": 4096}},
            "deepseek-x-rig-new": {"name": "New", "tool_call": true}
          }},
          "anthropic": {"models": {
            "claude-haiku-4-5": {"reasoning_options": [], "cost": {"input": 99, "output": 99}}
          }}
        }"#,
    )
    .expect("reads");
    let refreshed = builtin.with_models_dev(&fetched);
    let chat = spec(&refreshed, "deepseek", "deepseek-v4-flash");
    assert_eq!(
        chat.pricing.as_ref().map(|p| (p.input, p.output)),
        Some((9.0, 18.0))
    );
    assert_eq!(chat.context_window, Some(4096));
    assert_eq!(
        chat.max_output_tokens,
        spec(builtin, "deepseek", "deepseek-v4-flash").max_output_tokens
    );
    assert!(spec(&refreshed, "deepseek", "deepseek-x-rig-new").tools);

    assert_eq!(
        pinned("anthropic", "claude-haiku-4-5"),
        [row::Pinned::ReasoningOptions]
    );
    let before = spec(builtin, "anthropic", "claude-haiku-4-5");
    let after = spec(&refreshed, "anthropic", "claude-haiku-4-5");
    assert_eq!(after.reasoning, before.reasoning, "reviewed, so kept");
    assert_eq!(
        after.pricing.as_ref().map(|p| p.input),
        Some(99.0),
        "not pinned, so updated"
    );
}

#[test]
fn a_reasoning_setting_as_text_reads_and_prints_for_its_model() {
    let budgeted = ReasoningSupport::Listed {
        levels: Vec::new(),
        budget: Some(1024..=32000),
        can_disable: false,
        default: None,
    };
    let budget = |tokens| Ok(Some(Reasoning::Budget { tokens }));
    assert_eq!(budgeted.parse("high"), budget(16384));
    assert_eq!(budgeted.parse(" 4096 tokens "), budget(4096));
    assert_eq!(budgeted.parse("default"), Ok(None));
    for refused in ["999999 tokens", "hihg", "off", "xhigh", "4096"] {
        assert!(budgeted.parse(refused).is_err(), "{refused}");
    }
    let leveled = ReasoningSupport::Listed {
        levels: vec![Effort::Low, Effort::High],
        budget: None,
        can_disable: true,
        default: None,
    };
    assert_eq!(
        leveled.parse("high"),
        Ok(Some(Reasoning::Effort(Effort::High)))
    );
    assert!(leveled.parse("4096 tokens").is_err());
    // A model whose controls the catalog does not list refuses nothing.
    let unknown = ReasoningSupport::Unknown { default: None };
    assert_eq!(
        unknown.parse("xhigh"),
        Ok(Some(Reasoning::Effort(Effort::XHigh)))
    );
    assert!(unknown.parse("hihg").is_err());

    let settings = [
        None,
        Some(Reasoning::Budget { tokens: 2048 }),
        Some(Reasoning::Budget { tokens: 5000 }),
        Some(Reasoning::Budget { tokens: 16384 }),
    ];
    let names: Vec<String> = settings.iter().map(|&s| budgeted.name_of(s)).collect();
    assert_eq!(names, ["default", "low", "5000 tokens", "high"]);
    for setting in settings {
        assert_eq!(budgeted.parse(&budgeted.name_of(setting)), Ok(setting));
    }
    for choice in leveled.choices() {
        let name = leveled.name_of(choice.reasoning);
        assert_eq!(leveled.parse(&name), Ok(choice.reasoning), "{name}");
    }

    for text in ["default", "off", "max", "16384 tokens", " high "] {
        assert!(ReasoningSupport::reads(text), "{text}");
    }
    for text in ["hihg", "16384", "many tokens", ""] {
        assert!(!ReasoningSupport::reads(text), "{text}");
    }
}

#[test]
fn reasoning_choices_and_default_options_follow_the_spec() {
    let budgeted = ReasoningSupport::Listed {
        levels: Vec::new(),
        budget: Some(1024..=4096),
        can_disable: true,
        default: None,
    };
    let names: Vec<String> = budgeted
        .choices()
        .iter()
        .map(ReasoningChoice::label)
        .collect();
    assert_eq!(
        names,
        [
            "default",
            "off",
            "low (2048 tokens)",
            "medium (4096 tokens)",
            "high (4096 tokens)"
        ]
    );
    assert_eq!(ReasoningSupport::None.choices().len(), 1);
    let off = budgeted.named("off").map(|choice| choice.reasoning);
    assert_eq!(off, Ok(Some(Reasoning::Off)));
    assert_eq!(
        budgeted.named("xhigh").map_err(|why| why.to_string()),
        Err(
            "the reasoning settings are default, off, low, medium, high, or 1024 to 4096 tokens, \
             not `xhigh`"
                .to_owned()
        )
    );

    let provider = ProviderId::catalog("anthropic").expect("a known vendor");
    let cached = ModelSpec::new(provider, "claude-x")
        .with_caching(CacheSupport::new([CacheRetention::Short]));
    assert_eq!(cached.reference(), "anthropic/claude-x");
    let options = cached.default_options(Some(Reasoning::Effort(Effort::High)));
    assert_eq!(options.cache, Some(CacheRetention::Short));
    assert_eq!(options.reasoning, Some(Reasoning::Effort(Effort::High)));
    assert_eq!(
        ModelSpec::new(provider, "unknown").default_options(None),
        GenerationOptions::default()
    );
}

#[test]
fn the_builtin_catalog_lists_gemini_4_argon_and_gpt_6_input_limits() {
    let catalog = Catalog::builtin();
    for vendor in ["gcp.gemini", "vertexai"] {
        let argon = spec(catalog, vendor, "gemini-4-argon");
        assert_eq!(argon.display_name, "Gemini 4 Argon", "{vendor}");
        assert!(
            argon.reasoning.supported() && argon.pricing.is_some(),
            "{vendor}"
        );
        let neon = spec(catalog, vendor, "gemini-4-neon");
        assert_eq!(neon.display_name, "Gemini 4 Neon", "{vendor}");
        assert!(
            neon.reasoning.supported() && neon.pricing.is_some(),
            "{vendor}"
        );
    }
    for model in ["gemini-4-neon", "gemini-helium"] {
        let listed = spec(catalog, "gcp.gemini", model);
        assert_eq!(
            listed.reasoning.default_effort(),
            Some(Effort::High),
            "{model}"
        );
    }
    let grok_build = spec(catalog, "xai", "grok-build-0.1");
    assert_eq!(grok_build.context_window, Some(500_000));
    assert_eq!(grok_build.reasoning.default_effort(), Some(Effort::High));
    let astra = spec(catalog, "chatgpt", "gpt-6-astra");
    assert_eq!(astra.context_window, Some(1_050_000));
    assert_eq!(astra.input_limit(), Some(922_000));
}

/// A refresh that moves a model to another API moves it there, in models.dev's
/// own shape, which names a Chat Completions model's API base and no
/// package: out of the Messages family and off Responses as well as into
/// Messages. A row models.dev reaches only through Google's API at a vendor
/// rig reaches otherwise is skipped.
#[test]
fn a_models_dev_refresh_follows_the_api_a_model_moves_to() {
    use crate::providers::openai::{OpenAIConfig, wire::OPENCODE_GO, wire::OpenAiWire};
    use crate::providers::registry::Format;
    let builtin = Catalog::builtin();
    // The family a model is reached in, and whether its OpenAI-family wire
    // is Responses.
    let sent_to = |catalog: &Catalog, model: &str| {
        let spec = catalog
            .resolve(&format!("opencode-go/{model}"))
            .expect("listed")
            .spec;
        let facts = ModelFacts::new(spec.clone()).with_catalog(catalog);
        let wire = OpenAiWire::routed(OpenAIConfig::with_key(&OPENCODE_GO, "k"), model, &facts);
        (
            spec.provider.format(),
            matches!(wire, OpenAiWire::Responses(_)),
        )
    };
    assert_eq!(
        sent_to(builtin, "qwen3.8-flash"),
        (Some(Format::Anthropic), false)
    );
    assert_eq!(sent_to(builtin, "gpt-6-luna"), (Some(Format::OpenAi), true));
    assert_eq!(sent_to(builtin, "glm-5.3"), (Some(Format::OpenAi), false));
    let chat = r#"{"api": "https://opencode.ai/inference/go/openai/v1"}"#;
    let (fetched, skipped) = Catalog::from_models_dev(&format!(
        r#"{{"opencode-go": {{"models": {{
            "qwen3.8-flash": {{"provider": {chat}}},
            "gpt-6-luna": {{"provider": {chat}}},
            "glm-5.3": {{"provider": {{"npm": "@ai-sdk/anthropic"}}}},
            "gemini-x": {{"name": "Gemini X", "provider": {{"npm": "@ai-sdk/google"}}}}
        }}}}}}"#
    ))
    .expect("reads");
    assert_eq!(
        skipped
            .iter()
            .map(|skip| skip.path.as_str())
            .collect::<Vec<_>>(),
        ["opencode-go.models.gemini-x"]
    );
    let refreshed = builtin.with_models_dev(&fetched);
    assert_eq!(
        sent_to(&refreshed, "qwen3.8-flash"),
        (Some(Format::OpenAi), false)
    );
    assert_eq!(
        sent_to(&refreshed, "gpt-6-luna"),
        (Some(Format::OpenAi), false)
    );
    assert_eq!(
        sent_to(&refreshed, "glm-5.3"),
        (Some(Format::Anthropic), false)
    );
}

/// Every key a row declares but `rig` pins, `limit` and `cost` by part, each
/// under the name the row writes it by, and nothing else does.
#[test]
fn every_row_key_pins_and_nothing_else_does() {
    let fields = |path: &[&str]| row::known_fields(path).unwrap_or_default();
    let parts = |outer: &'static str| {
        fields(&[outer])
            .iter()
            .map(move |part| format!("{outer}.{part}"))
    };
    let keys: Vec<String> = fields(&[])
        .iter()
        .copied()
        .filter(|key| !matches!(*key, "limit" | "cost" | "rig"))
        .map(str::to_owned)
        .chain(parts("limit"))
        .chain(parts("cost"))
        .collect();
    assert!(
        ["canonical_model_id", "name", "limit.input", "cost.tiers"]
            .iter()
            .all(|key| keys.iter().any(|listed| listed == key)),
        "{keys:?}"
    );
    let mut pins = Vec::new();
    for key in &keys {
        let pin = serde_json::from_value::<row::Pinned>(key.as_str().into())
            .unwrap_or_else(|error| panic!("`{key}` does not pin: {error}"));
        let written = serde_json::to_value(pin).expect("a pin writes");
        assert_eq!(written, key.as_str(), "{key}");
        assert!(!pins.contains(&pin), "{key} pins what another key does");
        pins.push(pin);
    }
    for key in ["rig", "limit", "cost", "limit.size", "name.first", "id"] {
        let read = serde_json::from_value::<row::Pinned>(key.into());
        assert!(read.is_err(), "{key}");
    }
}

/// A pinned key stays through a refresh, `canonical_model_id` and a part of
/// `limit` among them, and what is not pinned follows the fetched copy.
#[test]
fn a_pinned_canonical_model_id_and_limit_part_stay_through_a_refresh() {
    let base = strict(
        r#"{"anthropic": {"models": {"claude-x-pin": {
          "name": "X", "canonical_model_id": "claude-x", "tool_call": true,
          "reasoning": false, "modalities": {"input": ["text"]},
          "limit": {"context": 1000, "output": 100},
          "rig": {"pinned": ["canonical_model_id", "limit.context"]}
        }}}}"#,
    )
    .expect("reads");
    let fetched = models_dev(
        r#"{"anthropic": {"models": {"claude-x-pin": {
          "name": "Y", "canonical_model_id": "other", "limit": {"context": 5, "output": 7}
        }}}}"#,
    )
    .expect("reads");
    let refreshed = base.with_models_dev(&fetched);
    let after = spec(&refreshed, "anthropic", "claude-x-pin");
    assert_eq!(
        after.details.canonical_model_id.as_deref(),
        Some("claude-x")
    );
    assert_eq!(
        (after.context_window, after.max_output_tokens),
        (Some(1000), Some(7))
    );
    assert_eq!(after.display_name, "Y");
    assert!(after.tools, "a key the copy leaves out stays");
}

/// A name-only override keeps what the row under it holds that JSON spells
/// as `null`: a provider body that is `null`, and a price that is not
/// finite.
#[test]
fn a_name_only_override_keeps_a_null_provider_body_and_a_non_finite_price() {
    let ollama = ProviderId::catalog("ollama").expect("a known vendor");
    let details = ModelDetails {
        provider: Some(ProviderOverride {
            body: Some(serde_json::Value::Null),
            ..ProviderOverride::default()
        }),
        ..ModelDetails::default()
    };
    let mut catalog = Catalog::default();
    catalog.insert(
        ModelSpec::new(ollama, "m")
            .with_details(details)
            .with_pricing(Pricing::new(f64::INFINITY, 1.0)),
    );
    let overrides =
        Catalog::from_overrides(r#"{"ollama": {"models": {"m": {"name": "M"}}}}"#, &catalog)
            .expect("the model is listed in the catalog it is laid over");
    let overridden = catalog.with_overrides(&overrides);
    let named = spec(&overridden, "ollama", "m");
    assert_eq!(named.display_name, "M");
    assert_eq!(
        named.details.provider.as_ref().map(|p| p.body.clone()),
        Some(Some(serde_json::Value::Null))
    );
    assert_eq!(named.pricing, Some(Pricing::new(f64::INFINITY, 1.0)));
}

/// A spec that takes no input writes its row with the empty list, as
/// models.dev spells a row's modalities.
#[test]
fn a_spec_with_no_input_writes_an_empty_input_list() {
    let ollama = ProviderId::catalog("ollama").expect("a known vendor");
    let mut bare = ModelSpec::new(ollama, "m");
    bare.input = Modalities::default();
    assert_eq!(
        bare.to_row_json().get("modalities"),
        Some(&serde_json::json!({"input": []}))
    );
}

/// Decisions requests bill input and cache only (never output), Fast
/// (`priority`) tier bills the tier's published rates, long-context requests
/// above the model's threshold bill the long-context tier, live sessions bill
/// linearly per active minute, audio tokens bill at audio rates, and unpriced
/// models or parts never produce zero.
#[test]
fn extended_pricing_decisions_tiers_long_context_live_and_audio() {
    use crate::completion::Usage;
    use std::time::Duration;

    let builtin = Catalog::builtin();

    // 1. Decisions request on gpt-6-luna (below the 272k long-context
    //    threshold) with input, cache, and output tokens costs input and cache
    //    only (never output).
    let luna = spec(builtin, "openai", "gpt-6-luna");
    let luna_pricing = luna.pricing.as_ref().expect("gpt-6-luna is priced");
    let decide_usage = Usage::new()
        .input_tokens(100_000)
        .cached_input_tokens(20_000)
        .output_tokens(50_000);
    let decide_cost = luna_pricing
        .cost_for(&decide_usage, BilledOperation::Decisions, None)
        .expect("decisions request is priced");
    // Uncached input = 80k * $0.10/M = $0.008; cache read = 20k * $0.01/M = $0.0002; output = $0.
    assert!((decide_cost.input.unwrap_or(-1.0) - 0.008).abs() < 1e-12);
    assert!((decide_cost.cache_read.unwrap_or(-1.0) - 0.0002).abs() < 1e-12);
    assert_eq!(decide_cost.output, Some(0.0));
    assert!((decide_cost.total - 0.0082).abs() < 1e-12);
    assert!(decide_cost.is_complete());

    // A Decisions response that omits output_tokens still prices cleanly.
    let decide_no_out = Usage::new()
        .input_tokens(100_000)
        .cached_input_tokens(20_000);
    let decide_no_out_cost = luna_pricing
        .cost_for(&decide_no_out, BilledOperation::Decisions, None)
        .expect("output_tokens not required for Decisions");
    assert!((decide_no_out_cost.total - 0.0082).abs() < 1e-12);

    // Pricing with bills_output = false also skips output on Completion.
    let no_out_pricing = luna_pricing.clone().with_bills_output(false);
    let no_out_cost = no_out_pricing
        .cost(&decide_usage)
        .expect("bills_output=false prices input and cache only");
    assert!((no_out_cost.total - 0.0082).abs() < 1e-12);

    // 2. Same Decisions request at the Fast (`priority`) tier costs the tier's rate (2x).
    let fast_decide = luna_pricing
        .cost_for(&decide_usage, BilledOperation::Decisions, Some("priority"))
        .expect("gpt-6-luna has priority tier pricing");
    // Uncached input = 80k * $0.20/M = $0.016; cache read = 20k * $0.02/M = $0.0004; output = $0.
    assert!((fast_decide.input.unwrap_or(-1.0) - 0.016).abs() < 1e-12);
    assert!((fast_decide.cache_read.unwrap_or(-1.0) - 0.0004).abs() < 1e-12);
    assert_eq!(fast_decide.output, Some(0.0));
    assert!((fast_decide.total - 0.0164).abs() < 1e-12);

    // Standard tier synonyms ("default", "standard", "auto") resolve to base rates.
    for standard in ["default", "standard", "auto"] {
        let same = luna_pricing
            .cost_for(&decide_usage, BilledOperation::Decisions, Some(standard))
            .expect("standard synonym prices at base");
        assert!((same.total - 0.0082).abs() < 1e-12);
    }

    // An unlisted non-standard tier returns None, never standard rates or zero.
    assert!(
        luna_pricing
            .cost_for(
                &decide_usage,
                BilledOperation::Completion,
                Some("ultrafast")
            )
            .is_none()
    );

    // 3. Long-context tier: requests above the 272k threshold bill at
    //    the long-context rate; requests at or below stay at the base rate.
    let at_threshold = Usage::new().input_tokens(272_000).output_tokens(100_000);
    let base_cost = luna_pricing.cost(&at_threshold).expect("base tier priced");
    assert!((base_cost.total - (272_000.0 * 0.1 + 100_000.0 * 0.5) / 1_000_000.0).abs() < 1e-12);

    let over_threshold = Usage::new()
        .input_tokens(300_000)
        .cached_input_tokens(100_000)
        .output_tokens(100_000);
    let lc_cost = luna_pricing
        .cost(&over_threshold)
        .expect("long-context tier priced");
    // Uncached 200k * $0.20/M = $0.04; cached 100k * $0.02/M = $0.002; output 100k * $0.75/M = $0.075.
    assert!((lc_cost.total - (0.04 + 0.002 + 0.075)).abs() < 1e-12);
    assert!(lc_cost.is_complete());

    // Factor tiers scale long-context rates cleanly too.
    let factored = Pricing::new(1.0, 4.0)
        .with_long_context(LongContext::new(
            200_000,
            Rates {
                input: Some(2.0),
                output: Some(6.0),
                ..Rates::default()
            },
        ))
        .with_tier(TierPricing::factor("priority", 2.0));
    let factored_lc = factored
        .cost_for(
            &Usage::new().input_tokens(250_000).output_tokens(50_000),
            BilledOperation::Completion,
            Some("priority"),
        )
        .expect("factor tier scales long-context");
    assert!((factored_lc.total - (250_000.0 * 4.0 + 50_000.0 * 12.0) / 1_000_000.0).abs() < 1e-12);

    // 4. Live voice session pricing on gpt-live-1.1 and gpt-live-1:
    //    90 s active costs 1.5x the per-minute price; token cost is None, never 0.
    let live_1_1 = spec(builtin, "openai", "gpt-live-1.1");
    assert!(!live_1_1.deprecated);
    let live_pricing = live_1_1.pricing.as_ref().expect("gpt-live-1.1 is priced");
    let per_minute = live_pricing
        .session_per_minute
        .expect("gpt-live-1.1 lists session_per_minute");
    assert!((per_minute - 0.05).abs() < 1e-12);
    let ninety_secs = live_pricing
        .session_cost(Duration::from_secs(90))
        .expect("session cost priced");
    assert!((ninety_secs - 1.5 * per_minute).abs() < 1e-12);
    assert!(
        live_pricing.cost(&decide_usage).is_none(),
        "session-only model has no token price, never zero"
    );

    let live_1 = spec(builtin, "openai", "gpt-live-1");
    assert!(live_1.deprecated);
    let live_1_pricing = live_1.pricing.as_ref().expect("gpt-live-1 is priced");
    assert_eq!(live_1_pricing.session_per_minute, Some(0.05));

    // 5. Audio token pricing (input: 32, cache_read: 0.4, output: 64).
    let mut rt_pricing = Pricing::new(4.0, 24.0);
    rt_pricing.audio = Some(AudioPricing {
        input: Some(32.0),
        cache_read: Some(0.4),
        output: Some(64.0),
    });
    let audio_usage = AudioUsage::new()
        .input_tokens(500_000)
        .cached_input_tokens(250_000)
        .output_tokens(125_000);
    let audio_cost = rt_pricing
        .audio_cost(&audio_usage)
        .expect("audio tokens priced");
    // 0.5M * $32 = $16; 0.25M * $0.4 = $0.10; 0.125M * $64 = $8 -> $24.10.
    assert!((audio_cost.input.unwrap_or(-1.0) - 16.0).abs() < 1e-12);
    assert!((audio_cost.cache_read.unwrap_or(-1.0) - 0.10).abs() < 1e-12);
    assert!((audio_cost.output.unwrap_or(-1.0) - 8.0).abs() < 1e-12);
    assert!((audio_cost.total - 24.10).abs() < 1e-12);
    assert!(audio_cost.is_complete());

    // 6. Unpriced models and unpriced audio components return None, never 0.
    let unpriced_model = spec(builtin, "openai", "tts-1");
    assert_eq!(unpriced_model.pricing, None);
    assert!(
        luna_pricing.audio_cost(&audio_usage).is_none(),
        "model without audio rates returns None"
    );
    assert!(
        luna_pricing.session_cost(Duration::from_secs(60)).is_none(),
        "model without session rate returns None"
    );
    let partial_audio = Pricing::new(1.0, 2.0).with_audio(AudioPricing::new().with_input(32.0));
    assert!(
        partial_audio
            .audio_cost(&AudioUsage::new().input_tokens(1000).output_tokens(1000))
            .is_none(),
        "unpriced audio output component must return None, never zero"
    );
    assert!(
        partial_audio
            .audio_cost(&AudioUsage::new().input_tokens(1_000_000))
            .is_some_and(|cost| (cost.total - 32.0).abs() < 1e-12),
        "zero output tokens do not require an audio output rate"
    );
}

/// Multi-bracket long-context schedules (e.g. 32k and 128k) select the highest
/// exceeded threshold, and `CostDetails::tier_for` matches `Pricing::for_input_tokens`.
#[test]
fn multi_bracket_long_context_picks_the_highest_exceeded_threshold() {
    let builtin = Catalog::builtin();
    let qwen = spec(builtin, "openrouter", "qwen/qwen3-coder-flash");
    let pricing = qwen.pricing.as_ref().expect("priced");
    assert_eq!(qwen.details.cost.tier_for(32_000), None);
    let mid = qwen
        .details
        .cost
        .tier_for(50_000)
        .expect("above 32k bracket");
    let high = qwen
        .details
        .cost
        .tier_for(200_000)
        .expect("above 128k bracket");
    assert_eq!(
        pricing.for_input_tokens(50_000).input,
        mid.input.unwrap_or(-1.0)
    );
    assert_eq!(
        pricing.for_input_tokens(200_000).input,
        high.input.unwrap_or(-1.0)
    );
    assert!(high.input > mid.input);
}

/// Session-only pricing round-trips through `Catalog::insert` without
/// fabricating zero token rates.
#[test]
fn session_only_pricing_round_trips_through_catalog_insert() {
    let openai = ProviderId::catalog("openai").expect("known vendor");
    let mut catalog = Catalog::default();
    catalog.insert(ModelSpec::new(openai, "custom-live").with_pricing(Pricing::session(0.08)));
    let stored = spec(&catalog, "openai", "custom-live");
    let pricing = stored.pricing.as_ref().expect("pricing preserved");
    assert!(!pricing.has_token_rates());
    assert_eq!(pricing.session_per_minute, Some(0.08));
    assert!(
        pricing
            .cost(
                &crate::completion::Usage::new()
                    .input_tokens(100)
                    .output_tokens(50)
            )
            .is_none()
    );
    let reloaded = Catalog::from_overrides(
        &serde_json::json!({
            "openai": { "models": { "custom-live": stored.to_row_json() } }
        })
        .to_string(),
        &catalog,
    )
    .expect("row json reloads");
    let reloaded_spec = spec(&reloaded, "openai", "custom-live");
    assert_eq!(
        reloaded_spec
            .pricing
            .as_ref()
            .and_then(|p| p.session_per_minute),
        Some(0.08)
    );
    assert!(
        reloaded_spec
            .pricing
            .as_ref()
            .is_some_and(|p| !p.has_token_rates())
    );
}

/// Flattening via `for_input_tokens` must agree with direct `cost_for` across
/// sparse brackets, Decisions, factor tiers, and explicit-rate tiers.
#[test]
fn flattened_and_direct_pricing_agree_on_sparse_brackets_and_tiers() {
    use crate::completion::Usage;

    // Sparse long-context bracket: only input is listed (output is omitted).
    let sparse = Pricing::new(1.0, 2.0).with_long_context(LongContext::new(
        100_000,
        Rates {
            input: Some(4.0),
            output: None,
            ..Rates::default()
        },
    ));
    let over = Usage::new().input_tokens(150_000).output_tokens(1_000);
    assert_eq!(sparse.cost(&over), None);
    assert_eq!(sparse.for_input_tokens(150_000).cost(&over), None);
    // Decisions does not require output, so both paths price input identically.
    let direct_dec = sparse
        .cost_for(&over, BilledOperation::Decisions, None)
        .expect("decisions needs only input");
    let flat_dec = sparse
        .for_input_tokens(150_000)
        .cost_for(&over, BilledOperation::Decisions, None)
        .expect("flattened decisions needs only input");
    assert_eq!(direct_dec, flat_dec);

    // On gpt-6-luna above 272k, priority tier has no long-context schedule:
    // both direct and flattened pricing must return None (never short-context rates).
    let luna = spec(Catalog::builtin(), "openai", "gpt-6-luna")
        .pricing
        .as_ref()
        .expect("priced");
    let over_luna = Usage::new().input_tokens(300_000).output_tokens(1_000);
    assert_eq!(
        luna.cost_for(&over_luna, BilledOperation::Completion, Some("priority")),
        None
    );
    assert_eq!(
        luna.for_input_tokens(300_000).cost_for(
            &over_luna,
            BilledOperation::Completion,
            Some("priority")
        ),
        None
    );

    // Explicit tier with its own long-context threshold (100k) while base has none.
    let tier_only_lc = Pricing::new(1.0, 2.0).with_tier(
        TierPricing::rates(
            "priority",
            Rates {
                input: Some(2.0),
                output: Some(4.0),
                ..Rates::default()
            },
        )
        .with_long_context(LongContext::new(
            100_000,
            Rates {
                input: Some(6.0),
                output: Some(12.0),
                ..Rates::default()
            },
        )),
    );
    let direct = tier_only_lc
        .cost_for(&over, BilledOperation::Completion, Some("priority"))
        .expect("tier long-context applies even without base long-context");
    let flat = tier_only_lc
        .for_input_tokens(150_000)
        .cost_for(&over, BilledOperation::Completion, Some("priority"))
        .expect("flattened tier long-context agrees");
    assert_eq!(direct, flat);
    assert!((direct.total - (150_000.0 * 6.0 + 1_000.0 * 12.0) / 1_000_000.0).abs() < 1e-12);

    // Base threshold 100k, tier threshold 200k: at 150k the tier stays in its own base bracket.
    let higher_tier_lc = Pricing::new(1.0, 2.0)
        .with_long_context(LongContext::new(
            100_000,
            Rates {
                input: Some(3.0),
                output: Some(6.0),
                ..Rates::default()
            },
        ))
        .with_tier(
            TierPricing::rates(
                "priority",
                Rates {
                    input: Some(2.0),
                    output: Some(4.0),
                    ..Rates::default()
                },
            )
            .with_long_context(LongContext::new(
                200_000,
                Rates {
                    input: Some(8.0),
                    output: Some(16.0),
                    ..Rates::default()
                },
            )),
        );
    let mid = higher_tier_lc
        .cost_for(&over, BilledOperation::Completion, Some("priority"))
        .expect("tier schedule puts 150k in its flat bracket");
    let mid_flat = higher_tier_lc
        .for_input_tokens(150_000)
        .cost_for(&over, BilledOperation::Completion, Some("priority"))
        .expect("flattened agrees");
    assert_eq!(mid, mid_flat);
    assert!((mid.total - (150_000.0 * 2.0 + 1_000.0 * 4.0) / 1_000_000.0).abs() < 1e-12);
}

/// Overflowing scaled rates, overflowing session durations, negative external
/// write costs, and inconsistent cache counters never produce NaN, Inf, or an
/// overcharge.
#[test]
fn invalid_rates_overflows_and_inconsistent_cache_counters_are_rejected() {
    use crate::completion::Usage;
    use std::time::Duration;

    // Session rate overflow -> None, never Inf.
    assert_eq!(
        Pricing::session(f64::MAX).session_cost(Duration::from_secs(120)),
        None
    );

    // Factor overflow with 0 tokens -> None, never NaN (0.0 * Inf).
    let huge = Pricing::new(f64::MAX, 1.0).with_tier(TierPricing::factor("priority", 2.0));
    let zero_tokens = Usage::new().input_tokens(0).output_tokens(0);
    assert_eq!(
        huge.cost_for(&zero_tokens, BilledOperation::Completion, Some("priority")),
        None
    );

    // Inconsistent cache counters (read + written > input) -> None.
    let p = Pricing::new(1.0, 2.0)
        .with_cache_read(0.1)
        .with_cache_write(1.25);
    let exact_partition = Usage::new()
        .input_tokens(10)
        .cached_input_tokens(6)
        .cache_creation_input_tokens(4)
        .output_tokens(5);
    assert!(p.cost(&exact_partition).is_some());
    let over_partition = Usage::new()
        .input_tokens(10)
        .cached_input_tokens(8)
        .cache_creation_input_tokens(8)
        .output_tokens(5);
    assert_eq!(p.cost(&over_partition), None);

    // Negative external write_cost becomes unknown (incomplete), never negative.
    let neg_write = p
        .cost_with_cache_write(&exact_partition, Some(-5.0))
        .expect("other parts still priced");
    assert_eq!(neg_write.cache_write, None);
    assert!(!neg_write.is_complete());
}

/// Edited Pricing (including bills_output=false, factor tiers, tier-specific
/// long-context, audio, and session rates) survives Catalog::insert followed by
/// an unrelated name-only overlay and to_row_json reload with identical charges.
#[test]
fn edited_pricing_survives_name_only_overlay_and_row_reload() {
    use crate::completion::Usage;

    let openai = ProviderId::catalog("openai").expect("known vendor");
    let custom_pricing = Pricing::new(1.0, 10.0)
        .with_cache_read(0.1)
        .with_bills_output(false)
        .with_audio(AudioPricing::new().with_input(20.0).with_output(40.0))
        .with_tier(TierPricing::factor("priority", 2.0))
        .with_tier(
            TierPricing::rates(
                "flex",
                Rates {
                    input: Some(0.5),
                    output: Some(5.0),
                    cache_read: Some(0.05),
                    ..Rates::default()
                },
            )
            .with_long_context(LongContext::new(
                100_000,
                Rates {
                    input: Some(1.5),
                    output: Some(7.5),
                    ..Rates::default()
                },
            )),
        );
    let mut catalog = Catalog::builtin().clone();
    let base = spec(&catalog, "openai", "gpt-6-luna").clone();
    catalog.insert(base.with_pricing(custom_pricing.clone()));

    let name_only = Catalog::from_overrides(
        r#"{"openai": {"models": {"gpt-6-luna": {"name": "Renamed Luna"}}}}"#,
        &catalog,
    )
    .expect("valid override");
    let overlaid = catalog.with_overrides(&name_only);
    let after = spec(&overlaid, "openai", "gpt-6-luna");
    assert_eq!(after.display_name, "Renamed Luna");
    let after_pricing = after.pricing.as_ref().expect("pricing preserved");
    assert_eq!(after_pricing, &custom_pricing);

    let small = Usage::new()
        .input_tokens(50_000)
        .cached_input_tokens(10_000)
        .output_tokens(20_000);
    let large = Usage::new().input_tokens(150_000).output_tokens(20_000);
    assert_eq!(after_pricing.cost(&small), custom_pricing.cost(&small));
    assert_eq!(
        after_pricing.cost_for(&small, BilledOperation::Completion, Some("priority")),
        custom_pricing.cost_for(&small, BilledOperation::Completion, Some("priority"))
    );
    assert_eq!(
        after_pricing.cost_for(&large, BilledOperation::Completion, Some("flex")),
        custom_pricing.cost_for(&large, BilledOperation::Completion, Some("flex"))
    );
    let audio = AudioUsage::new().input_tokens(1000).output_tokens(500);
    assert_eq!(
        after_pricing.audio_cost(&audio),
        custom_pricing.audio_cost(&audio)
    );

    // Exported row JSON reloads cleanly into an empty catalog.
    let mut fresh = Catalog::default();
    fresh.insert(ModelSpec::new(openai, "m").with_pricing(custom_pricing.clone()));
    let exported = spec(&fresh, "openai", "m").to_row_json();
    let reloaded = Catalog::from_overrides(
        &serde_json::json!({ "openai": { "models": { "m": exported } } }).to_string(),
        &Catalog::default(),
    )
    .expect("exported row reloads strictly");
    assert_eq!(
        spec(&reloaded, "openai", "m").pricing.as_ref(),
        Some(&custom_pricing)
    );
}

/// Mode-only priced rows, explicit audio tiers without base audio, Anthropic
/// `speed` mode tiers, and conflicting mode aliases behave safely.
#[test]
fn mode_only_rows_audio_tiers_anthropic_speed_and_alias_collisions() {
    use crate::completion::Usage;

    // Anthropic `speed: "fast"` maps to served tier "fast".
    let opus = spec(Catalog::builtin(), "anthropic", "claude-opus-5-5");
    let opus_pricing = opus.pricing.as_ref().expect("priced");
    let u = Usage::new().input_tokens(100_000).output_tokens(10_000);
    let std_cost = opus_pricing.cost(&u).expect("standard priced");
    let fast_cost = opus_pricing
        .cost_for(&u, BilledOperation::Completion, Some("fast"))
        .expect("Anthropic fast mode priced");
    assert!(fast_cost.total > std_cost.total);

    // Mode-only row with no base input/output still prices that explicit tier
    // (and returns None at standard tier).
    let mode_only = models_dev(
        r#"{"openai": {"models": {
            "mode-only": {
                "name": "Mode Only",
                "experimental": {
                    "modes": {
                        "fast": {
                            "cost": {"input": 2.0, "output": 8.0, "input_audio": 16.0},
                            "provider": {"body": {"service_tier": null, "speed": "fast"}}
                        }
                    }
                }
            }
        }}}"#,
    )
    .expect("parses");
    let mode_pricing = spec(&mode_only, "openai", "mode-only")
        .pricing
        .as_ref()
        .expect("mode-only row is priced");
    assert_eq!(mode_pricing.cost(&u), None);
    let priced_fast = mode_pricing
        .cost_for(&u, BilledOperation::Completion, Some("fast"))
        .expect("explicit tier works without base token rates");
    assert!((priced_fast.total - (100_000.0 * 2.0 + 10_000.0 * 8.0) / 1_000_000.0).abs() < 1e-12);
    let audio = AudioUsage::new().input_tokens(1_000_000);
    let audio_fast = mode_pricing
        .audio_cost_for(&audio, Some("fast"))
        .expect("explicit audio tier works without base audio rates");
    assert!((audio_fast.total - 16.0).abs() < 1e-12);

    // Audio-only constructor prices audio and never bills text as zero.
    let audio_only = Pricing::audio_only(AudioPricing::new().with_input(10.0).with_output(20.0));
    assert_eq!(audio_only.cost(&u), None);
    assert!(
        audio_only
            .audio_cost(&audio)
            .is_some_and(|c| (c.total - 10.0).abs() < 1e-12)
    );

    // Conflicting mode aliases mapping to the same wire tier drop that ambiguous tier.
    let colliding = models_dev(
        r#"{"openai": {"models": {
            "clash": {
                "name": "Clash",
                "cost": {"input": 1.0, "output": 2.0},
                "experimental": {
                    "modes": {
                        "fast": {"cost": {"input": 2.0, "output": 4.0}, "provider": {"body": {"service_tier": "priority"}}},
                        "priority": {"cost": {"input": 3.0, "output": 6.0}, "provider": {"body": {"service_tier": "PRIORITY"}}}
                    }
                }
            }
        }}}"#,
    )
    .expect("parses");
    let clash_pricing = spec(&colliding, "openai", "clash")
        .pricing
        .as_ref()
        .expect("base priced");
    assert_eq!(
        clash_pricing.cost_for(&u, BilledOperation::Completion, Some("priority")),
        None,
        "conflicting aliases must not silently pick an arbitrary price"
    );
}

#[test]
fn audio_cost_for_applies_long_context_and_matches_for_input_tokens() {
    let lc_rates = Rates {
        input: Some(2.0),
        output: Some(8.0),
        input_audio: Some(30.0),
        output_audio: Some(60.0),
        ..Rates::default()
    };
    let pricing = Pricing::new(1.0, 4.0)
        .with_audio(AudioPricing::new().with_input(10.0).with_output(20.0))
        .with_long_context(LongContext::new(100_000, lc_rates))
        .with_tier(TierPricing::factor("priority", 2.0));

    let under = AudioUsage::new().input_tokens(50_000).output_tokens(10_000);
    let over = AudioUsage::new()
        .input_tokens(150_000)
        .output_tokens(10_000);

    // Below threshold: uses base audio rates (10 / 20).
    let under_std = pricing.audio_cost(&under);
    assert_eq!(
        under_std,
        pricing.for_input_tokens(50_000).audio_cost(&under)
    );
    assert!(
        under_std
            .is_some_and(|c| (c.total - (50_000.0 * 10.0 + 10_000.0 * 20.0) / 1e6).abs() < 1e-12)
    );

    // Above threshold: uses long-context audio rates (30 / 60), matching for_input_tokens.
    let over_std = pricing.audio_cost(&over);
    assert_eq!(
        over_std,
        pricing.for_input_tokens(150_000).audio_cost(&over)
    );
    assert!(
        over_std
            .is_some_and(|c| (c.total - (150_000.0 * 30.0 + 10_000.0 * 60.0) / 1e6).abs() < 1e-12)
    );

    // Above threshold + factor tier: scales long-context audio rates by 2x.
    let over_prio = pricing.audio_cost_for(&over, Some("priority"));
    assert_eq!(
        over_prio,
        pricing
            .for_input_tokens(150_000)
            .audio_cost_for(&over, Some("priority"))
    );
    assert!(over_prio.is_some_and(|c| {
        (c.total - 2.0 * (150_000.0 * 30.0 + 10_000.0 * 60.0) / 1e6).abs() < 1e-12
    }));

    // Unused invalid audio rate (output = NaN with 0 output tokens) still prices input.
    let sparse_bad_output =
        Pricing::audio_only(AudioPricing::new().with_input(10.0).with_output(f64::NAN));
    let input_only = AudioUsage::new().input_tokens(1_000_000);
    assert!(
        sparse_bad_output
            .audio_cost(&input_only)
            .is_some_and(|c| (c.total - 10.0).abs() < 1e-12)
    );

    // Flattening an explicit "default" tier without its own long_context schedule
    // preserves its unavailability instead of falling back to the base bracket.
    let shadowed = Pricing::new(1.0, 4.0)
        .with_audio(AudioPricing::new().with_input(10.0))
        .with_long_context(LongContext::new(100_000, lc_rates))
        .with_tier(TierPricing::rates(
            "default",
            Rates {
                input: Some(1.5),
                output: Some(5.0),
                input_audio: Some(12.0),
                ..Rates::default()
            },
        ));
    assert_eq!(shadowed.audio_cost_for(&over, Some("default")), None);
    assert_eq!(
        shadowed
            .for_input_tokens(150_000)
            .audio_cost_for(&over, Some("default")),
        None
    );

    // Mixed text + audio prompt exceeding threshold uses for_input_tokens(total_prompt).
    let mixed_audio = AudioUsage::new().input_tokens(20_000);
    let mixed_flat = pricing.for_input_tokens(110_000);
    assert!(
        mixed_flat
            .audio_cost(&mixed_audio)
            .is_some_and(|c| (c.total - (20_000.0 * 30.0) / 1e6).abs() < 1e-12)
    );
}

#[test]
fn agent_and_subagent_default_cache_and_parsing_follow_model_capabilities() {
    use std::time::Duration;

    let catalog = Catalog::builtin();

    // Anthropic (including Haiku 5.5): root defaults to 1h (Long), subagent to 5m (Short).
    for id in ["claude-sonnet-4-6", "claude-haiku-5-5"] {
        let claude = spec(catalog, "anthropic", id);
        assert_eq!(
            claude.agent_default_cache(),
            Some(CacheRetention::Long),
            "{id}"
        );
        assert_eq!(
            claude.subagent_default_cache(),
            Some(CacheRetention::Short),
            "{id}"
        );
        assert_eq!(
            claude.cache_ttl_label(CacheRetention::Short),
            Some("5m"),
            "{id}"
        );
        assert_eq!(
            claude.cache_ttl_label(CacheRetention::Long),
            Some("1h"),
            "{id}"
        );
        assert_eq!(claude.parse_cache("default"), Ok(None), "{id}");
        assert_eq!(claude.parse_cache("auto"), Ok(None), "{id}");
        assert_eq!(
            claude.parse_cache("off"),
            Ok(Some(CacheRetention::None)),
            "{id}"
        );
        assert_eq!(
            claude.parse_cache("5m"),
            Ok(Some(CacheRetention::Short)),
            "{id}"
        );
        assert_eq!(
            claude.parse_cache("1h"),
            Ok(Some(CacheRetention::Long)),
            "{id}"
        );
        assert!(claude.parse_cache("30m").is_err(), "{id}");
        assert_eq!(claude.cache_label_of(None), "default (1h)", "{id}");
    }

    // OpenAI GPT-5.6+ / GPT-6.x: root and subagent default to 30m (Short); custom durations parse.
    let gpt6 = spec(catalog, "openai", "gpt-6.2-sol");
    assert_eq!(gpt6.agent_default_cache(), Some(CacheRetention::Short));
    assert_eq!(gpt6.subagent_default_cache(), Some(CacheRetention::Short));
    assert_eq!(gpt6.cache_ttl_label(CacheRetention::Short), Some("30m"));
    assert_eq!(gpt6.cache_ttl_label(CacheRetention::Long), Some("12h"));
    assert_eq!(gpt6.parse_cache("30m"), Ok(Some(CacheRetention::Short)));
    assert_eq!(gpt6.parse_cache("12h"), Ok(Some(CacheRetention::Long)));
    assert_eq!(
        gpt6.parse_cache("2h"),
        Ok(Some(CacheRetention::For(Duration::from_secs(7200))))
    );
    assert_eq!(
        gpt6.cache_name_of(Some(CacheRetention::For(Duration::from_secs(7200)))),
        "2h"
    );
    assert_eq!(gpt6.cache_label_of(None), "default (30m)");

    // Pre-5.6 OpenAI: root defaults to 24h (Long), subagent to Short.
    let gpt52 = spec(catalog, "openai", "gpt-5.2");
    assert_eq!(gpt52.agent_default_cache(), Some(CacheRetention::Long));
    assert_eq!(gpt52.subagent_default_cache(), Some(CacheRetention::Short));
    assert_eq!(gpt52.parse_cache("24h"), Ok(Some(CacheRetention::Long)));

    // ChatGPT: Long-only (24h) for both root and subagent.
    let chatgpt = spec(catalog, "chatgpt", "gpt-6-astra");
    assert_eq!(chatgpt.agent_default_cache(), Some(CacheRetention::Long));
    assert_eq!(chatgpt.subagent_default_cache(), Some(CacheRetention::Long));
    assert_eq!(chatgpt.cache_ttl_label(CacheRetention::Long), Some("24h"));
    assert_eq!(chatgpt.parse_cache("24h"), Ok(Some(CacheRetention::Long)));
    assert!(chatgpt.parse_cache("30m").is_err());

    assert!(CacheSupport::reads("default"));
    assert!(CacheSupport::reads("1h"));
    assert!(CacheSupport::reads("30m"));
    assert!(!CacheSupport::reads("0m"));
    assert!(!CacheSupport::reads("forever"));
}
