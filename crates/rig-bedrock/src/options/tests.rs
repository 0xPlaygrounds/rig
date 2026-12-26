use rig_core::catalog::ModelSpec;
use rig_core::completion::options::Mapping;
use rig_core::completion::{
    CacheRetention, CompletionRequest, Effort, GenerationOptions, Message, Reasoning,
};
use rig_core::error::ProviderError;
use rig_core::operation::Completion;
use rig_core::wire::{Mode, Operation, Wire};
use serde_json::{Value, json};

use crate::completion::{
    AMAZON_NOVA_LITE, ANTHROPIC_CLAUDE_HAIKU_4_5, ANTHROPIC_CLAUDE_OPUS_4_5,
    ANTHROPIC_CLAUDE_SONNET_5, Converse, Family, LLAMA_3_8B_INSTRUCT,
};

fn sent(model: &str, request: CompletionRequest) -> Result<Value, ProviderError> {
    let wire = Converse::new(model);
    let request = Completion::prepare(request, &wire.describe())?;
    let encoded = wire.encode(request, Mode::Unary)?;
    Ok(serde_json::to_value(&encoded.body)?)
}

fn with(options: GenerationOptions) -> CompletionRequest {
    CompletionRequest::new("hi")
        .max_tokens(4096)
        .options(options)
}

fn refused(result: Result<Value, ProviderError>) -> Option<&'static str> {
    match result {
        Err(ProviderError::UnsupportedOption(option)) => match option.option {
            std::borrow::Cow::Borrowed(name) => Some(name),
            std::borrow::Cow::Owned(name) => panic!("a GenerationOptions field, got {name}"),
        },
        _ => None,
    }
}

#[test]
fn reasoning_goes_in_the_models_own_fields() {
    let body = sent(
        ANTHROPIC_CLAUDE_SONNET_5,
        with(GenerationOptions::default().reasoning(Effort::Low)).additional_params(json!({
            "anthropic_beta": ["interleaved-thinking-2025-05-14"],
            "thinking": {"display": "summarized"},
        })),
    )
    .expect("Sonnet 5 takes an effort");
    assert_eq!(
        body["additionalModelRequestFields"],
        json!({
            "thinking": {"type": "adaptive", "display": "summarized"},
            "output_config": {"effort": "low"},
            "anthropic_beta": ["interleaved-thinking-2025-05-14"],
        })
    );
    let body = sent(
        ANTHROPIC_CLAUDE_HAIKU_4_5,
        with(GenerationOptions::default().reasoning(Reasoning::Budget { tokens: 2048 })),
    )
    .expect("Haiku 4.5 takes a budget");
    assert_eq!(
        body["additionalModelRequestFields"]["thinking"],
        json!({"type": "enabled", "budget_tokens": 2048})
    );
    let body = sent(
        ANTHROPIC_CLAUDE_OPUS_4_5,
        with(GenerationOptions::default().reasoning(Reasoning::Off)),
    )
    .expect("Opus 4.5 does not think unless asked");
    assert!(body.get("additionalModelRequestFields").is_none(), "{body}");
    for (model, reasoning) in [
        (ANTHROPIC_CLAUDE_HAIKU_4_5, Reasoning::Effort(Effort::High)),
        (
            ANTHROPIC_CLAUDE_SONNET_5,
            Reasoning::Budget { tokens: 2048 },
        ),
        (ANTHROPIC_CLAUDE_SONNET_5, Reasoning::Effort(Effort::Max)),
        (LLAMA_3_8B_INSTRUCT, Reasoning::Effort(Effort::Low)),
    ] {
        assert_eq!(
            refused(sent(
                model,
                with(GenerationOptions::default().reasoning(reasoning))
            )),
            Some("reasoning"),
            "{model}: {reasoning:?}"
        );
    }
}

#[test]
fn off_on_a_claude_profile_the_table_does_not_name_sends_disabled() {
    let profile = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/a1b2c3";
    let wire = Converse::new(profile).with_family(Family::Claude);
    let request = with(GenerationOptions::default().reasoning(Reasoning::Off));
    let request = Completion::prepare(request, &wire.describe()).expect("Off is answered");
    let encoded = wire
        .encode(request, Mode::Unary)
        .expect("the request encodes");
    let body = serde_json::to_value(&encoded.body).expect("the body serializes");
    assert_eq!(
        body["additionalModelRequestFields"],
        json!({"thinking": {"type": "disabled"}})
    );
}

#[test]
fn checkpoints_follow_the_cache_retention() {
    let request = |cache| {
        CompletionRequest::from(vec![Message::system("Be brief."), Message::user("hi")])
            .cache(cache)
    };
    let body = sent(ANTHROPIC_CLAUDE_SONNET_5, request(CacheRetention::Long)).expect("1h");
    assert_eq!(
        body["system"][1],
        json!({"cachePoint": {"type": "default", "ttl": "1h"}})
    );
    assert_eq!(
        body["messages"][0]["content"][1],
        json!({"cachePoint": {"type": "default", "ttl": "1h"}})
    );
    let body = sent(AMAZON_NOVA_LITE, request(CacheRetention::Short)).expect("Nova caches");
    assert_eq!(
        body["system"][1],
        json!({"cachePoint": {"type": "default"}})
    );
    assert_eq!(
        refused(sent(LLAMA_3_8B_INSTRUCT, request(CacheRetention::Short))),
        Some("cache")
    );
}

#[test]
fn checkpoints_accept_exact_five_minute_and_one_hour_durations() {
    use std::time::Duration;

    let request = |cache| {
        CompletionRequest::from(vec![Message::system("Be brief."), Message::user("hi")])
            .cache(cache)
    };
    let five_m = sent(
        ANTHROPIC_CLAUDE_SONNET_5,
        request(CacheRetention::For(Duration::from_secs(300))),
    )
    .expect("5m");
    assert_eq!(
        five_m.pointer("/system/1"),
        Some(&json!({"cachePoint": {"type": "default"}}))
    );
    let one_h = sent(
        ANTHROPIC_CLAUDE_SONNET_5,
        request(CacheRetention::For(Duration::from_secs(3600))),
    )
    .expect("1h");
    assert_eq!(
        one_h.pointer("/system/1"),
        Some(&json!({"cachePoint": {"type": "default", "ttl": "1h"}}))
    );
    assert_eq!(
        refused(sent(
            ANTHROPIC_CLAUDE_SONNET_5,
            request(CacheRetention::For(Duration::from_secs(600))),
        )),
        Some("cache")
    );
    assert_eq!(
        refused(sent(
            "us.anthropic.claude-3-7-sonnet-20250219-v1:0",
            request(CacheRetention::For(Duration::from_secs(3600))),
        )),
        Some("cache")
    );
}

/// A Claude model the catalog says does not reason (an override can say
/// so) is answered by the shared rule: `Off` sends no thinking, and an
/// effort or budget is refused because the model does not reason.
#[test]
fn a_claude_model_that_does_not_reason_is_answered_by_the_shared_rule() {
    use rig_core::catalog::{ModelFacts, ModelSpec, ReasoningSupport};
    use rig_core::providers::registry::ProviderId;

    let bedrock = ProviderId::catalog("aws_bedrock").expect("a known vendor");
    let spec =
        ModelSpec::new(bedrock, ANTHROPIC_CLAUDE_HAIKU_4_5).with_reasoning(ReasoningSupport::None);
    let wire = Converse::new(ANTHROPIC_CLAUDE_HAIKU_4_5).with_facts(ModelFacts::new(spec));
    let send = |reasoning: Reasoning| -> Result<Value, ProviderError> {
        let request = Completion::prepare(
            with(GenerationOptions::default().reasoning(reasoning)),
            &wire.describe(),
        )?;
        Ok(serde_json::to_value(
            &wire.encode(request, Mode::Unary)?.body,
        )?)
    };

    let off = send(Reasoning::Off).expect("off is taken");
    assert_eq!(off.get("additionalModelRequestFields"), None, "{off}");

    for reasoning in [Reasoning::Budget { tokens: 1024 }, Effort::High.into()] {
        match send(reasoning) {
            Err(ProviderError::UnsupportedOption(option)) => {
                assert_eq!(option.option, "reasoning");
                assert_eq!(option.reason, "the model does not reason", "{reasoning:?}");
            }
            other => panic!("expected a refusal of {reasoning:?}, got {other:?}"),
        }
    }
}

fn check_claude(spec: Option<&ModelSpec>, setting: Reasoning, cap: Option<u64>, expected: Mapping) {
    assert_eq!(
        super::claude_reasoning(spec, &setting, cap),
        expected,
        "{spec:?} {setting:?} max_tokens={cap:?}"
    );
}

#[test]
fn converse_claude_reasoning_by_catalog_facts() -> anyhow::Result<()> {
    use Mapping::{Omit, Send};
    use rig_core::catalog::ReasoningSupport;
    use rig_core::providers::registry::ProviderId;

    let provider = ProviderId::catalog("aws_bedrock").ok_or_else(|| anyhow::anyhow!("Bedrock"))?;
    let mut spec = ModelSpec::new(provider, "claude");
    let sent = |fields: Value| Send(json!({"additionalModelRequestFields": fields}));
    let no_effort = Mapping::unsupported("this model takes a thinking budget, not an effort level");
    let no_budget = Mapping::unsupported("this model takes an effort level, not a thinking budget");
    let omitted = Omit("thinking is off unless the request asks for it");
    let off = Reasoning::Off;
    let low = Reasoning::Effort(Effort::Low);
    let budget = Reasoning::Budget { tokens: 1024 };
    let enabled = sent(json!({"thinking":{"type":"enabled","budget_tokens":1024}}));
    check_claude(
        None,
        off,
        None,
        sent(json!({"thinking":{"type":"disabled"}})),
    );
    check_claude(None, low, None, no_effort.clone());
    check_claude(None, budget, None, enabled.clone());

    check_claude(Some(&spec), off, None, Omit("the model does not reason"));
    for setting in [Effort::Minimal.into(), low, Effort::Max.into(), budget] {
        check_claude(
            Some(&spec),
            setting,
            None,
            Mapping::unsupported("the model does not reason"),
        );
    }
    spec.reasoning = ReasoningSupport::Unknown { default: None };
    check_claude(Some(&spec), off, None, omitted.clone());
    check_claude(Some(&spec), low, None, no_effort.clone());
    check_claude(Some(&spec), budget, Some(1025), enabled.clone());

    spec.reasoning = ReasoningSupport::Listed {
        levels: vec![],
        budget: Some(1024..=4096),
        can_disable: false,
        default: None,
    };
    check_claude(
        Some(&spec),
        off,
        None,
        Mapping::unsupported("thinking cannot be disabled on this model"),
    );
    check_claude(Some(&spec), low, None, no_effort);
    check_claude(
        Some(&spec),
        Reasoning::Budget { tokens: 1023 },
        Some(1023),
        Mapping::unsupported("a thinking budget must be at least 1024 tokens"),
    );
    for cap in [1023, 1024] {
        check_claude(
            Some(&spec),
            budget,
            Some(cap),
            Mapping::unsupported("a thinking budget must be below `max_tokens`"),
        );
    }
    check_claude(Some(&spec), budget, Some(1025), enabled);

    spec.reasoning = ReasoningSupport::Listed {
        levels: vec![Effort::High],
        budget: None,
        can_disable: true,
        default: None,
    };
    check_claude(
        Some(&spec),
        Reasoning::Budget { tokens: 1 },
        None,
        no_budget,
    );
    check_claude(Some(&spec), off, None, omitted);
    check_claude(
        Some(&spec),
        low,
        None,
        sent(json!({"output_config":{"effort":"low"}})),
    );
    spec.compat.adaptive_thinking = true;
    spec.compat.thinking_off = Some("off".into());
    check_claude(
        Some(&spec),
        off,
        None,
        sent(json!({"thinking":{"type":"off"}})),
    );
    for effort in [Effort::Low, Effort::Medium, Effort::High] {
        check_claude(
            Some(&spec),
            effort.into(),
            None,
            sent(json!({
                "thinking":{"type":"adaptive"}, "output_config":{"effort":effort.as_str()}
            })),
        );
    }
    for entry in [None, Some(&spec)] {
        check_claude(
            entry,
            Effort::Minimal.into(),
            None,
            Mapping::unsupported("no Bedrock model lists a `minimal` effort level"),
        );
        for effort in [Effort::XHigh, Effort::Max] {
            check_claude(
                entry,
                effort.into(),
                None,
                Mapping::unsupported(format!(
                    "unverified for aws_bedrock: which Claude models take `{}` on Bedrock",
                    effort.as_str()
                )),
            );
        }
    }
    Ok(())
}
