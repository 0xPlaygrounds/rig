//! How each Messages-format dialect answers [`GenerationOptions`]: the JSON
//! it merges into the request body, the default it relies on, or the reason
//! it refuses. Anthropic's own answers depend on the model's catalog entry:
//! the effort levels and budget it takes, whether thinking turns off and
//! how, and whether it fixes its sampling.
//!
//! [`GenerationOptions`]: crate::completion::GenerationOptions

use serde_json::{Map, Value, json};

use crate::catalog::{ModelSpec, Sampling};
use crate::completion::history::declares_tools;
use crate::completion::options::{Mapping, OptionPolicy, SetOption};
use crate::completion::{CacheRetention, CompletionRequest, Effort, Reasoning, ServiceTier};
use crate::message::ToolChoice;
use crate::providers::minimax::{Family as MiniMaxFamily, family as minimax_family, takes_effort};

use super::wire::Messages;

/// The provider fields Anthropic's own API refuses for `request`: `top_k`
/// on a model that fixes its sampling, and fast mode on a listed model that
/// does not offer it. A model the catalog does not list is sent everything.
pub(super) fn claude_refused_fields(
    wire: &Messages,
    _request: &CompletionRequest,
    fields: &Map<String, Value>,
) -> Vec<(&'static str, String)> {
    let Some(spec) = wire.facts.for_model(super::PROVIDER_NAME, &wire.model) else {
        return Vec::new();
    };
    let mut refused = Vec::new();
    if fields.contains_key("top_k") && spec.sampling == Some(Sampling::Never) {
        refused.push(("top_k", "this model does not take `top_k`".to_owned()));
    }
    if fields.get("speed").and_then(Value::as_str) == Some("fast")
        && !spec.details.modes.contains_key("fast")
    {
        refused.push(("speed", "this model does not offer fast mode".to_owned()));
    }
    refused
}

/// The provider fields Ollama's Messages-format route refuses: `keep_alive`,
/// which its body has no field for.
pub(super) fn ollama_refused_fields(fields: &Map<String, Value>) -> Vec<(&'static str, String)> {
    match fields.contains_key("keep_alive") {
        true => vec![(
            "keep_alive",
            "Ollama's Anthropic-compatible API does not read it".to_owned(),
        )],
        false => Vec::new(),
    }
}

/// The `thinking` and `output_config` Anthropic's Messages API takes for
/// `reasoning` on the model `spec` describes (`None`: a model the catalog
/// does not list, which gets the newest models' shapes), with `max_tokens`
/// the request's output cap.
///
/// For rig's own crates; not covered by semver.
pub fn claude_reasoning(
    spec: Option<&ModelSpec>,
    reasoning: &Reasoning,
    max_tokens: Option<u64>,
) -> Mapping {
    let support = spec.map(|spec| &spec.reasoning);
    if support.is_some_and(|support| !support.supported()) {
        return Mapping::does_not_reason(reasoning);
    }
    match reasoning {
        Reasoning::Off => match spec {
            Some(spec) if spec.reasoning.can_disable() == Some(false) => {
                Mapping::unsupported("thinking cannot be disabled on this model")
            }
            _ => {
                let off = spec
                    .and_then(|spec| spec.compat.thinking_off.as_deref())
                    .unwrap_or("disabled");
                Mapping::Send(json!({"thinking": {"type": off}}))
            }
        },
        Reasoning::Effort(Effort::Minimal) => {
            Mapping::unsupported("Claude has no `minimal` effort level")
        }
        Reasoning::Effort(effort) => match support.and_then(|support| support.levels()) {
            Some([]) => {
                Mapping::unsupported("this model takes a thinking budget, not an effort level")
            }
            Some(levels) if !levels.contains(effort) => Mapping::unsupported(format!(
                "this model has no `{}` effort level",
                effort.as_str()
            )),
            _ => claude_effort(spec, *effort),
        },
        Reasoning::Budget { tokens } => match support {
            // Known levels with no budget: the catalog says it takes none.
            Some(support) if support.levels().is_some() && support.budget().is_none() => {
                Mapping::unsupported("this model takes an effort level, not a thinking budget")
            }
            _ if *tokens < 1024 => {
                Mapping::unsupported("a thinking budget must be at least 1024 tokens")
            }
            _ if max_tokens.is_some_and(|cap| u64::from(*tokens) >= cap) => {
                Mapping::unsupported("a thinking budget must be below `max_tokens`")
            }
            _ => Mapping::Send(json!({
                "thinking": {"type": "enabled", "budget_tokens": tokens},
            })),
        },
    }
}

/// The Messages fields for an effort the endpoint has already accepted.
/// Adaptive models, and one the catalog does not list (`None`), also need
/// `thinking` enabled.
///
/// For rig's own crates; not covered by semver.
pub fn claude_effort(spec: Option<&ModelSpec>, effort: Effort) -> Mapping {
    if spec.is_some_and(|spec| !spec.compat.adaptive_thinking) {
        return Mapping::Send(json!({"output_config": {"effort": effort.as_str()}}));
    }
    Mapping::Send(json!({
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": effort.as_str()},
    }))
}

/// `top_p` on the model `spec` describes: refused by its catalog entry's
/// sampling rule (the one [`ModelSpec::refusals`] applies) for a model
/// that fixes its sampling, and otherwise taken only without
/// `temperature`.
fn claude_top_p(
    spec: Option<&ModelSpec>,
    reasoning: Option<&Reasoning>,
    top_p: f64,
    temperature: bool,
) -> Mapping {
    if let Some(reason) =
        spec.and_then(|spec| spec.sampling_refusal("top_p", spec.reasons_with(reasoning)))
    {
        return Mapping::unsupported(reason);
    }
    match temperature {
        true => Mapping::unsupported("this model takes `temperature` or `top_p`, not both"),
        false => Mapping::Send(json!({"top_p": top_p})),
    }
}

/// `parallel_tool_calls` on the Messages API: `false` sets
/// `disable_parallel_tool_use` on the request's tool choice, the default
/// `auto` when it names none. Count raw tools as well as declared functions.
fn parallel_tool_calls(request: &CompletionRequest, parallel: bool) -> Mapping {
    if parallel {
        return Mapping::Omit("parallel tool use is the default");
    }
    if !declares_tools(request) {
        return Mapping::Omit("the request declares no tools to call in parallel");
    }
    match &request.tool_choice {
        None | Some(ToolChoice::Auto) => Mapping::Send(json!({
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": true},
        })),
        Some(ToolChoice::Required | ToolChoice::Specific { .. }) => Mapping::Send(json!({
            "tool_choice": {"disable_parallel_tool_use": true},
        })),
        Some(ToolChoice::None) => Mapping::Omit("the request calls no tools"),
    }
}

/// The `stop_sequences` a dialect that takes them sends.
fn stop_sequences(stop: &[String]) -> Mapping {
    Mapping::Send(json!({"stop_sequences": stop}))
}

// Each Messages-format dialect's option policy, which its
// `Quirks::option_policy` names.
pub(super) static ANTHROPIC: OptionPolicy<Messages> = OptionPolicy(anthropic);
pub(super) static MINIMAX: OptionPolicy<Messages> =
    OptionPolicy(|wire, _, option| minimax(wire, option));
pub(super) static XIAOMIMIMO: OptionPolicy<Messages> =
    OptionPolicy(|_, request, option| xiaomimimo(request, option));
pub(super) static OLLAMA: OptionPolicy<Messages> = OptionPolicy(|_, _, option| ollama(option));
pub(super) static IMPLICIT_CACHE: OptionPolicy<Messages> =
    OptionPolicy(|_, _, option| implicit_cache_gateway(option));
/// A gateway's: no option mapping is known, so every option set but
/// `cache_key` is refused, and `cache_key` is omitted from the request body.
pub(super) static GATEWAY: OptionPolicy<Messages> = OptionPolicy(|_, _, option| {
    crate::providers::internal::refuse_all(
        option,
        "no option mapping is known for this Messages-format provider",
    )
});

/// OpenCode's gateways: a gateway's, plus the effort levels and prompt-cache
/// retentions the catalog lists for a model there.
pub(super) static OPENCODE: OptionPolicy<Messages> = OptionPolicy(|wire, request, option| {
    if let SetOption::Cache(cache) = option
        && wire
            .facts
            .for_model(wire.provider.dialect.name, &wire.model)
            .is_some_and(|spec| !spec.caching.retention.is_empty())
    {
        return claude_cache(wire, cache);
    }
    Mapping::listed_effort(wire, option, |spec, effort| {
        claude_reasoning(Some(spec), &effort.into(), None)
    })
    .unwrap_or_else(|| (GATEWAY.0)(wire, request, option))
});

/// Anthropic's prompt-cache option mapping (five-minute and one-hour tiers).
fn claude_cache(wire: &Messages, cache: &CacheRetention) -> Mapping {
    let places = wire.prompt_caching || wire.static_prefix_cache_ttl.is_some();
    let five_m = Some(std::time::Duration::from_secs(300));
    let one_h = std::time::Duration::from_secs(3600);
    match cache.tiered(five_m, one_h) {
        CacheRetention::None if places => Mapping::unsupported(
            "the wire places cache markers (`with_prompt_caching` or \
             `with_static_prefix_cache_ttl`)",
        ),
        CacheRetention::None => Mapping::Omit("no cache marker is sent"),
        CacheRetention::Short => Mapping::Send(json!({"cache_control": {"type": "ephemeral"}})),
        CacheRetention::Long => {
            Mapping::Send(json!({"cache_control": {"type": "ephemeral", "ttl": "1h"}}))
        }
        CacheRetention::For(_) => Mapping::unsupported(
            "Anthropic takes only the five-minute and one-hour cache retentions",
        ),
    }
}

/// Anthropic's own API (section 2.1 of `TYPED_OPTIONS.md`).
fn anthropic(wire: &Messages, request: &CompletionRequest, option: SetOption<'_>) -> Mapping {
    let model = &wire.model;
    let spec = || super::completion::spec(&wire.facts, model);
    match option {
        SetOption::Reasoning(reasoning) => {
            claude_reasoning(spec(), reasoning, wire.max_tokens(request, model))
        }
        SetOption::Cache(cache) => claude_cache(wire, cache),
        SetOption::CacheMode(_) => Mapping::no_cache_mode(),
        SetOption::ServiceTier(tier) => match tier {
            ServiceTier::Auto => Mapping::Send(json!({"service_tier": "auto"})),
            ServiceTier::Default => Mapping::Send(json!({"service_tier": "standard_only"})),
            // Its faster, dearer processing is a speed, not a tier.
            ServiceTier::Priority => match spec() {
                Some(spec) if !spec.details.modes.contains_key("fast") => {
                    Mapping::unsupported("this model does not offer fast mode")
                }
                _ => Mapping::Send(json!({"speed": "fast"})),
            },
            ServiceTier::Flex => Mapping::unsupported("Anthropic has no flex tier"),
        },
        SetOption::Verbosity(_) => Mapping::unsupported("Anthropic has no verbosity setting"),
        SetOption::ParallelToolCalls(parallel) => parallel_tool_calls(request, parallel),
        SetOption::TopP(top_p) => claude_top_p(
            spec(),
            request.options.reasoning.as_ref(),
            top_p,
            request.temperature.is_some(),
        ),
        SetOption::Seed(_) => Mapping::unsupported("Anthropic has no seed parameter"),
        SetOption::Stop(stop) => stop_sequences(stop),
        SetOption::CacheKey(_) => Mapping::unrouted(),
    }
}

/// MiniMax's Messages endpoint: block-level cache markers, thinking off only
/// on M3, and the effort levels the model takes.
fn minimax(wire: &Messages, option: SetOption<'_>) -> Mapping {
    let family = minimax_family(&wire.model);
    match option {
        SetOption::Reasoning(reasoning) => match reasoning {
            Reasoning::Off if family == MiniMaxFamily::M3 => {
                Mapping::Send(json!({"thinking": {"type": "disabled"}}))
            }
            Reasoning::Off => Mapping::unsupported("thinking cannot be disabled on this model"),
            Reasoning::Effort(Effort::Minimal) => {
                Mapping::unsupported("MiniMax has no `minimal` effort level")
            }
            Reasoning::Effort(effort) if takes_effort(&wire.facts, &wire.model, effort) => {
                Mapping::Send(json!({"output_config": {"effort": effort.as_str()}}))
            }
            Reasoning::Effort(_) => Mapping::unsupported("this model takes no effort level"),
            Reasoning::Budget { .. } => Mapping::unsupported("unverified for minimax"),
        },
        SetOption::Cache(cache) => match cache {
            CacheRetention::None => {
                Mapping::Omit("passive caching cannot be turned off; no marker is sent")
            }
            CacheRetention::Short => Mapping::Place,
            CacheRetention::Long | CacheRetention::For(_) => {
                Mapping::unsupported("MiniMax caches for five minutes only")
            }
        },
        SetOption::CacheMode(_) => Mapping::no_cache_mode(),
        SetOption::ServiceTier(tier) => {
            let refusal = "MiniMax takes only the standard and priority tiers";
            crate::providers::minimax::service_tier(family, tier, refusal)
        }
        SetOption::Verbosity(_) => Mapping::unsupported("MiniMax has no verbosity setting"),
        SetOption::ParallelToolCalls(parallel) => match parallel {
            true => Mapping::Omit("parallel tool use is the default"),
            false => Mapping::unsupported("unverified for minimax"),
        },
        SetOption::TopP(top_p) => Mapping::Send(json!({"top_p": top_p})),
        SetOption::Seed(_) => Mapping::unsupported("MiniMax has no seed parameter"),
        SetOption::Stop(_) => Mapping::unsupported("MiniMax documents `stop_sequences` as ignored"),
        SetOption::CacheKey(_) => Mapping::unrouted(),
    }
}

/// Xiaomi MiMo's Messages endpoint: thinking on or off, implicit caching.
fn xiaomimimo(request: &CompletionRequest, option: SetOption<'_>) -> Mapping {
    match option {
        SetOption::Reasoning(reasoning) => match reasoning {
            Reasoning::Off => Mapping::Send(json!({"thinking": {"type": "disabled"}})),
            _ => Mapping::unsupported("MiMo takes only thinking enabled or disabled"),
        },
        SetOption::Cache(cache) => implicit_cache(cache),
        SetOption::CacheMode(_) => Mapping::no_cache_mode(),
        SetOption::ServiceTier(_) | SetOption::Verbosity(_) | SetOption::Seed(_) => {
            Mapping::unsupported("unverified for xiaomimimo")
        }
        SetOption::ParallelToolCalls(parallel) => parallel_tool_calls(request, parallel),
        SetOption::TopP(top_p) => {
            if (0.01..=1.0).contains(&top_p) {
                Mapping::Send(json!({"top_p": top_p}))
            } else {
                Mapping::unsupported("MiMo takes `top_p` from 0.01 to 1.0")
            }
        }
        SetOption::Stop(stop) => stop_sequences(stop),
        SetOption::CacheKey(_) => Mapping::unrouted(),
    }
}

/// An Ollama daemon's Messages endpoint, which reads `thinking` as on or
/// off, `output_config.effort`, `top_p` and `stop_sequences`.
fn ollama(option: SetOption<'_>) -> Mapping {
    const UNSUPPORTED: &str = "Ollama's Anthropic-compatible API does not support it";
    match option {
        SetOption::Reasoning(reasoning) => match reasoning {
            Reasoning::Off => Mapping::Send(json!({"thinking": {"type": "disabled"}})),
            Reasoning::Effort(effort @ (Effort::Low | Effort::Medium | Effort::High)) => {
                Mapping::Send(json!({"output_config": {"effort": effort.as_str()}}))
            }
            Reasoning::Effort(_) => {
                Mapping::unsupported("Ollama takes only low, medium or high effort")
            }
            Reasoning::Budget { .. } => {
                Mapping::unsupported("Ollama takes an effort level, not a budget")
            }
        },
        SetOption::Cache(cache) => match cache {
            CacheRetention::Short => Mapping::Omit("Ollama reuses the loaded prompt"),
            CacheRetention::None | CacheRetention::Long | CacheRetention::For(_) => {
                Mapping::unsupported(UNSUPPORTED)
            }
        },
        SetOption::CacheMode(_) => Mapping::no_cache_mode(),
        SetOption::ServiceTier(_)
        | SetOption::Verbosity(_)
        | SetOption::ParallelToolCalls(_)
        | SetOption::Seed(_) => Mapping::unsupported(UNSUPPORTED),
        SetOption::TopP(top_p) => Mapping::Send(json!({"top_p": top_p})),
        SetOption::Stop(stop) => stop_sequences(stop),
        SetOption::CacheKey(_) => Mapping::unrouted(),
    }
}

/// A cache that is implicit and cannot be turned off or lengthened.
fn implicit_cache(cache: &CacheRetention) -> Mapping {
    match cache {
        CacheRetention::None => {
            Mapping::Omit("caching is implicit and cannot be turned off; no marker is sent")
        }
        CacheRetention::Short => Mapping::Omit("caching is implicit"),
        CacheRetention::Long | CacheRetention::For(_) => {
            Mapping::unsupported("the provider has no retention control")
        }
    }
}

/// Z.AI and Moonshot's Messages endpoints: implicit caching, and no other
/// option a vendor page or recording confirms.
fn implicit_cache_gateway(option: SetOption<'_>) -> Mapping {
    const UNVERIFIED: &str = "unverified for this Messages-format provider";
    match option {
        SetOption::Reasoning(_)
        | SetOption::ServiceTier(_)
        | SetOption::Verbosity(_)
        | SetOption::TopP(_)
        | SetOption::Seed(_)
        | SetOption::Stop(_) => Mapping::unsupported(UNVERIFIED),
        SetOption::Cache(cache) => implicit_cache(cache),
        SetOption::CacheMode(_) => Mapping::no_cache_mode(),
        SetOption::ParallelToolCalls(parallel) => match parallel {
            true => Mapping::Omit("parallel tool use is the default"),
            false => Mapping::unsupported(UNVERIFIED),
        },
        SetOption::CacheKey(_) => Mapping::unrouted(),
    }
}

#[cfg(test)]
mod tests;
