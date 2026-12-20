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
use crate::completion::options::{Mapping, OptionFields, OptionMap, OptionPolicy};
use crate::completion::{CacheRetention, CompletionRequest, Effort, Reasoning, ServiceTier};
use crate::message::ToolChoice;
use crate::providers::minimax::{Family as MiniMaxFamily, family as minimax_family};
use crate::providers::opencode::UNMAPPED;

use super::wire::Messages;

/// The models fast mode runs on.
const FAST_MODELS: &[&str] = &[
    super::completion::CLAUDE_FABLE_5_2,
    super::completion::CLAUDE_OPUS_5_5,
    super::completion::CLAUDE_OPUS_5,
    super::completion::CLAUDE_OPUS_4_8,
];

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
        && !FAST_MODELS.contains(&spec.id.as_str())
    {
        refused.push((
            "speed",
            "fast mode runs on Claude Fable 5.2, Opus 5.5, Opus 5 and Opus 4.8 only".to_owned(),
        ));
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

/// The `thinking` and `output_config` the Messages API takes for
/// `reasoning` on the model `spec` describes (`None`: a model the catalog
/// does not list, which gets the newest models' shapes), with `max_tokens`
/// the request's output cap.
fn claude_reasoning(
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
            _ if spec.is_some_and(|spec| !spec.compat.adaptive_thinking) => {
                Mapping::Send(json!({"output_config": {"effort": effort.as_str()}}))
            }
            _ => Mapping::Send(json!({
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": effort.as_str()},
            })),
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
    OptionPolicy(|wire, _, fields| minimax(&wire.model, fields));
pub(super) static XIAOMIMIMO: OptionPolicy<Messages> =
    OptionPolicy(|_, request, fields| xiaomimimo(request, fields));
pub(super) static OLLAMA: OptionPolicy<Messages> = OptionPolicy(|_, _, fields| ollama(fields));
pub(super) static IMPLICIT_CACHE: OptionPolicy<Messages> =
    OptionPolicy(|_, _, fields| implicit_cache_gateway(fields));
/// A gateway's: no option mapping is known, so every option set but
/// `cache_key` is refused, and `cache_key` is omitted from the request body.
pub(super) static GATEWAY: OptionPolicy<Messages> = OptionPolicy(|_, _, fields| {
    crate::providers::internal::refuse_all(
        fields,
        "no option mapping is known for this Messages-format provider",
    )
});

/// OpenCode Zen's and Go's Messages routes: Anthropic's reasoning shapes by the
/// gateway's own catalog row, and the gateway's answer for every other option.
pub(super) static OPENCODE: OptionPolicy<Messages> =
    OptionPolicy(|wire, request, fields| OptionMap {
        reasoning: Mapping::of(fields.reasoning, |reasoning| {
            let vendor = wire.provider.dialect.name;
            claude_reasoning(
                wire.facts.for_model(vendor, &wire.model),
                reasoning,
                wire.max_tokens(request, &wire.model),
            )
        }),
        cache: Mapping::refuse(fields.cache, UNMAPPED),
        cache_mode: Mapping::refuse(fields.cache_mode, UNMAPPED),
        service_tier: Mapping::refuse(fields.service_tier, UNMAPPED),
        verbosity: Mapping::refuse(fields.verbosity, UNMAPPED),
        parallel_tool_calls: Mapping::refuse(fields.parallel_tool_calls, UNMAPPED),
        top_p: Mapping::refuse(fields.top_p, UNMAPPED),
        seed: Mapping::refuse(fields.seed, UNMAPPED),
        stop: Mapping::of_stop(fields.stop, |_| Mapping::unsupported(UNMAPPED)),
        cache_key: Mapping::unrouted(fields.cache_key),
    });

/// Anthropic's own API (section 2.1 of `TYPED_OPTIONS.md`).
fn anthropic(wire: &Messages, request: &CompletionRequest, fields: OptionFields<'_>) -> OptionMap {
    let model = &wire.model;
    let spec = std::cell::LazyCell::new(|| super::completion::spec(&wire.facts, model));
    let places = wire.prompt_caching || wire.static_prefix_cache_ttl.is_some();
    OptionMap {
        reasoning: Mapping::of(fields.reasoning, |reasoning| {
            claude_reasoning(*spec, reasoning, wire.max_tokens(request, model))
        }),
        cache: Mapping::of(fields.cache, |cache| match cache {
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
        }),
        cache_mode: Mapping::no_cache_mode(fields.cache_mode),
        service_tier: Mapping::of(fields.service_tier, |tier| match tier {
            ServiceTier::Auto => Mapping::Send(json!({"service_tier": "auto"})),
            ServiceTier::Default => Mapping::Send(json!({"service_tier": "standard_only"})),
            ServiceTier::Priority => Mapping::unsupported(
                "Anthropic has no priority-only tier; `auto` uses Priority capacity under a \
                 commitment",
            ),
            ServiceTier::Flex => Mapping::unsupported("Anthropic has no flex tier"),
        }),
        verbosity: Mapping::refuse(fields.verbosity, "Anthropic has no verbosity setting"),
        parallel_tool_calls: Mapping::of(fields.parallel_tool_calls, |parallel| {
            parallel_tool_calls(request, parallel)
        }),
        top_p: Mapping::of(fields.top_p, |top_p| {
            claude_top_p(
                *spec,
                fields.reasoning,
                top_p,
                request.temperature.is_some(),
            )
        }),
        seed: Mapping::refuse(fields.seed, "Anthropic has no seed parameter"),
        stop: Mapping::of_stop(fields.stop, stop_sequences),
        cache_key: Mapping::unrouted(fields.cache_key),
    }
}

/// MiniMax's Messages endpoint: block-level cache markers, and reasoning
/// only on the M3 models.
fn minimax(model: &str, fields: OptionFields<'_>) -> OptionMap {
    let family = minimax_family(model);
    OptionMap {
        reasoning: Mapping::of(fields.reasoning, |reasoning| match reasoning {
            Reasoning::Off if family == MiniMaxFamily::M3 => {
                Mapping::Send(json!({"thinking": {"type": "disabled"}}))
            }
            Reasoning::Off => Mapping::unsupported("thinking cannot be disabled on this model"),
            Reasoning::Effort(Effort::Minimal) => {
                Mapping::unsupported("MiniMax has no `minimal` effort level")
            }
            Reasoning::Effort(effort) if family == MiniMaxFamily::M31Flash => {
                Mapping::Send(json!({"output_config": {"effort": effort.as_str()}}))
            }
            Reasoning::Effort(_) => Mapping::unsupported("this model takes no effort level"),
            Reasoning::Budget { .. } => Mapping::unsupported("unverified for minimax"),
        }),
        cache: Mapping::of(fields.cache, |cache| match cache {
            CacheRetention::None => {
                Mapping::Omit("passive caching cannot be turned off; no marker is sent")
            }
            CacheRetention::Short => Mapping::Place,
            CacheRetention::Long | CacheRetention::For(_) => {
                Mapping::unsupported("MiniMax caches for five minutes only")
            }
        }),
        cache_mode: Mapping::no_cache_mode(fields.cache_mode),
        service_tier: Mapping::of(fields.service_tier, |tier| match tier {
            ServiceTier::Default => Mapping::Send(json!({"service_tier": "standard"})),
            ServiceTier::Priority => Mapping::Send(json!({"service_tier": "priority"})),
            ServiceTier::Auto | ServiceTier::Flex => {
                Mapping::unsupported("MiniMax takes only the standard and priority tiers")
            }
        }),
        verbosity: Mapping::refuse(fields.verbosity, "MiniMax has no verbosity setting"),
        parallel_tool_calls: Mapping::of(fields.parallel_tool_calls, |parallel| match parallel {
            true => Mapping::Omit("parallel tool use is the default"),
            false => Mapping::unsupported("unverified for minimax"),
        }),
        top_p: Mapping::of(fields.top_p, |top_p| Mapping::Send(json!({"top_p": top_p}))),
        seed: Mapping::refuse(fields.seed, "MiniMax has no seed parameter"),
        stop: Mapping::of_stop(fields.stop, |_| {
            Mapping::unsupported("MiniMax documents `stop_sequences` as ignored")
        }),
        cache_key: Mapping::unrouted(fields.cache_key),
    }
}

/// Xiaomi MiMo's Messages endpoint: thinking on or off, implicit caching.
fn xiaomimimo(request: &CompletionRequest, fields: OptionFields<'_>) -> OptionMap {
    OptionMap {
        reasoning: Mapping::of(fields.reasoning, |reasoning| match reasoning {
            Reasoning::Off => Mapping::Send(json!({"thinking": {"type": "disabled"}})),
            _ => Mapping::unsupported("MiMo takes only thinking enabled or disabled"),
        }),
        cache: Mapping::of(fields.cache, implicit_cache),
        cache_mode: Mapping::no_cache_mode(fields.cache_mode),
        service_tier: Mapping::refuse(fields.service_tier, "unverified for xiaomimimo"),
        verbosity: Mapping::refuse(fields.verbosity, "unverified for xiaomimimo"),
        parallel_tool_calls: Mapping::of(fields.parallel_tool_calls, |parallel| {
            parallel_tool_calls(request, parallel)
        }),
        top_p: Mapping::of(fields.top_p, |top_p| {
            if (0.01..=1.0).contains(&top_p) {
                Mapping::Send(json!({"top_p": top_p}))
            } else {
                Mapping::unsupported("MiMo takes `top_p` from 0.01 to 1.0")
            }
        }),
        seed: Mapping::refuse(fields.seed, "unverified for xiaomimimo"),
        stop: Mapping::of_stop(fields.stop, stop_sequences),
        cache_key: Mapping::unrouted(fields.cache_key),
    }
}

/// An Ollama daemon's Messages endpoint, which reads `thinking` as on or
/// off, `output_config.effort`, `top_p` and `stop_sequences`.
fn ollama(fields: OptionFields<'_>) -> OptionMap {
    const UNSUPPORTED: &str = "Ollama's Anthropic-compatible API does not support it";
    OptionMap {
        reasoning: Mapping::of(fields.reasoning, |reasoning| match reasoning {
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
        }),
        cache: Mapping::of(fields.cache, |cache| match cache {
            CacheRetention::Short => Mapping::Omit("Ollama reuses the loaded prompt"),
            CacheRetention::None | CacheRetention::Long | CacheRetention::For(_) => {
                Mapping::unsupported(UNSUPPORTED)
            }
        }),
        cache_mode: Mapping::no_cache_mode(fields.cache_mode),
        service_tier: Mapping::refuse(fields.service_tier, UNSUPPORTED),
        verbosity: Mapping::refuse(fields.verbosity, UNSUPPORTED),
        parallel_tool_calls: Mapping::refuse(fields.parallel_tool_calls, UNSUPPORTED),
        top_p: Mapping::of(fields.top_p, |top_p| Mapping::Send(json!({"top_p": top_p}))),
        seed: Mapping::refuse(fields.seed, UNSUPPORTED),
        stop: Mapping::of_stop(fields.stop, stop_sequences),
        cache_key: Mapping::unrouted(fields.cache_key),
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
fn implicit_cache_gateway(fields: OptionFields<'_>) -> OptionMap {
    const UNVERIFIED: &str = "unverified for this Messages-format provider";
    OptionMap {
        reasoning: Mapping::refuse(fields.reasoning, UNVERIFIED),
        cache: Mapping::of(fields.cache, implicit_cache),
        cache_mode: Mapping::no_cache_mode(fields.cache_mode),
        service_tier: Mapping::refuse(fields.service_tier, UNVERIFIED),
        verbosity: Mapping::refuse(fields.verbosity, UNVERIFIED),
        parallel_tool_calls: Mapping::of(fields.parallel_tool_calls, |parallel| match parallel {
            true => Mapping::Omit("parallel tool use is the default"),
            false => Mapping::unsupported(UNVERIFIED),
        }),
        top_p: Mapping::refuse(fields.top_p, UNVERIFIED),
        seed: Mapping::refuse(fields.seed, UNVERIFIED),
        stop: Mapping::of_stop(fields.stop, |_| Mapping::unsupported(UNVERIFIED)),
        cache_key: Mapping::unrouted(fields.cache_key),
    }
}

#[cfg(test)]
mod tests;
