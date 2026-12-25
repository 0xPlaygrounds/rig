//! How Bedrock Converse answers
//! [`GenerationOptions`](rig_core::completion::GenerationOptions): reasoning
//! goes in the model's own request fields (`additionalModelRequestFields`)
//! and depends on the model's family and catalog entry; the rest are
//! Converse fields or checkpoints the base builder places.

use rig_core::catalog::{ModelSpec, Sampling};
use rig_core::completion::options::{Mapping, SetOption};
use rig_core::completion::{CacheRetention, CompletionRequest, Effort, Reasoning, ServiceTier};
use rig_core::providers::anthropic;
use serde_json::json;

use crate::completion::Family;

/// `value` under `additionalModelRequestFields`.
fn model_fields(value: serde_json::Value) -> Mapping {
    Mapping::Send(json!({ "additionalModelRequestFields": value }))
}

/// Whether `model` is Amazon Nova 2, which takes a reasoning effort.
fn nova_2(model: &str) -> bool {
    model.contains("nova-2")
}

/// Claude's reasoning on Bedrock, for the model `spec` describes (`None`: a
/// model the catalog does not list, such as an application inference
/// profile).
fn claude_reasoning(
    spec: Option<&ModelSpec>,
    reasoning: &Reasoning,
    max_tokens: Option<u64>,
) -> Mapping {
    let mapping = match reasoning {
        _ if spec.is_some_and(|spec| !spec.reasoning.supported()) => {
            return Mapping::does_not_reason(reasoning);
        }
        // Any nonempty list enables all three verified levels on Converse.
        Reasoning::Effort(effort @ (Effort::Low | Effort::Medium | Effort::High)) => match spec {
            Some(spec) if matches!(spec.reasoning.levels(), Some([_, ..])) => {
                anthropic::claude_effort(Some(spec), *effort)
            }
            _ => Mapping::unsupported("this model takes a thinking budget, not an effort level"),
        },
        Reasoning::Effort(Effort::Minimal) => {
            Mapping::unsupported("no Bedrock model lists a `minimal` effort level")
        }
        Reasoning::Effort(effort) => Mapping::unsupported(format!(
            "unverified for aws_bedrock: which Claude models take `{}` on Bedrock",
            effort.as_str()
        )),
        Reasoning::Off | Reasoning::Budget { .. } => {
            anthropic::claude_reasoning(spec, reasoning, max_tokens)
        }
        _ => Mapping::unsupported(NO_FORM),
    };
    match mapping {
        Mapping::Send(_)
            if matches!(reasoning, Reasoning::Off)
                && spec.is_some_and(|spec| !spec.compat.adaptive_thinking) =>
        {
            Mapping::Omit("thinking is off unless the request asks for it")
        }
        Mapping::Send(fields) => model_fields(fields),
        other => other,
    }
}

/// The answer for a setting a later rig adds that this crate has no form
/// for: refused, never dropped.
const NO_FORM: &str = "this setting has no Converse form";

/// Nova 2's reasoning. `high` takes no sampling or output cap beside it.
fn nova_reasoning(request: &CompletionRequest, reasoning: &Reasoning) -> Mapping {
    match reasoning {
        Reasoning::Off => model_fields(json!({"reasoningConfig": {"type": "disabled"}})),
        Reasoning::Effort(Effort::High)
            if request.temperature.is_some() || request.max_tokens.is_some() =>
        {
            Mapping::unsupported("Nova 2 at `high` effort takes no temperature or max_tokens")
        }
        Reasoning::Effort(effort @ (Effort::Low | Effort::Medium | Effort::High)) => {
            model_fields(json!({"reasoningConfig": {
                "type": "enabled",
                "maxReasoningEffort": effort.as_str(),
            }}))
        }
        Reasoning::Effort(effort) => {
            Mapping::unsupported(format!("Nova 2 has no `{}` effort level", effort.as_str()))
        }
        Reasoning::Budget { .. } => {
            Mapping::unsupported("Nova 2 takes an effort level, not a budget")
        }
        _ => Mapping::unsupported(NO_FORM),
    }
}

/// How Converse answers `option` for `request` to `model`, of `family`.
pub(crate) fn converse(
    wire: &crate::completion::Converse,
    family: Family,
    model: &str,
    request: &CompletionRequest,
    option: SetOption<'_>,
) -> Mapping {
    let spec = (family == Family::Claude)
        .then(|| wire.spec(model))
        .flatten();
    let always_reasons = model.contains("deepseek.r1");
    let caches = family == Family::Claude || family == Family::Nova;
    let short_ttl_only = ["claude-3-7", "claude-3-5-sonnet-20241022-v2"]
        .iter()
        .any(|id| model.contains(id));
    match option {
        SetOption::Reasoning(reasoning) => match family {
            Family::Claude => claude_reasoning(spec, reasoning, request.max_tokens),
            Family::Nova if nova_2(model) => nova_reasoning(request, reasoning),
            _ if always_reasons => {
                Mapping::unsupported("this model always reasons and takes no setting")
            }
            _ => Mapping::does_not_reason(reasoning),
        },
        SetOption::Cache(cache) => {
            let five_m = Some(std::time::Duration::from_secs(300));
            let one_h = std::time::Duration::from_secs(3600);
            match cache.tiered(five_m, one_h) {
                CacheRetention::None => Mapping::Omit("no cache checkpoint is placed"),
                _ if !caches => Mapping::unsupported("this model has no explicit prompt caching"),
                CacheRetention::Long if short_ttl_only => {
                    Mapping::unsupported("this model takes five minute checkpoints only")
                }
                CacheRetention::Short | CacheRetention::Long => Mapping::Place,
                _ => Mapping::unsupported(NO_FORM),
            }
        }
        SetOption::CacheMode(_) => Mapping::no_cache_mode(),
        SetOption::ServiceTier(tier) => match tier {
            ServiceTier::Auto => Mapping::Omit("Bedrock picks the tier unless one is named"),
            ServiceTier::Default => Mapping::Send(json!({"serviceTier": {"type": "default"}})),
            ServiceTier::Flex => Mapping::Send(json!({"serviceTier": {"type": "flex"}})),
            ServiceTier::Priority => Mapping::Send(json!({"serviceTier": {"type": "priority"}})),
            _ => Mapping::unsupported(NO_FORM),
        },
        SetOption::Verbosity(_) => Mapping::unsupported("Converse has no verbosity setting"),
        SetOption::ParallelToolCalls(_) => {
            Mapping::unsupported("Converse's `toolConfig` has no parallel tool call switch")
        }
        SetOption::TopP(top_p) => match spec.and_then(|spec| spec.sampling) {
            Some(Sampling::Never) => {
                Mapping::unsupported("this Claude model does not take `top_p`")
            }
            _ => Mapping::Send(json!({"inferenceConfig": {"topP": top_p}})),
        },
        SetOption::Seed(_) => Mapping::unsupported("Converse's `inferenceConfig` has no seed"),
        SetOption::Stop(stop) => Mapping::Send(json!({"inferenceConfig": {"stopSequences": stop}})),
        SetOption::CacheKey(_) => Mapping::unrouted(),
    }
}

#[cfg(test)]
mod tests;
