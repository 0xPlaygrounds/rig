//! How the OpenAI-shaped wires answer
//! [`GenerationOptions`](crate::completion::GenerationOptions): Chat
//! Completions per dialect, and the OpenAI and xAI model facts Chat and
//! Responses share, which the catalog holds: whether a model reasons, the
//! effort levels it takes, its sampling rule and its prompt cache.

use serde_json::json;

use crate::catalog::{ChatTools, ModelFacts, ModelSpec, ReasoningSupport, Sampling};
use crate::completion::options::{
    BodyRefusal, FinalBody, Mapping, OptionFields, OptionMap, OptionPolicy,
};
use crate::completion::{
    CacheMode, CacheRetention, CompletionRequest, Effort, Reasoning, ReplayTarget, ServiceTier,
    Verbosity,
};
use crate::error::EncodeError;
use crate::providers::internal::refuse_all;
use crate::providers::minimax::{Family as MiniMaxFamily, family as minimax_family};

use super::wire::Chat;

type Policy = OptionPolicy<Chat>;

/// Parsed OpenAI model identifier for catalog-absent fallbacks, parsed once
/// from the last `/`-separated segment.
#[derive(Clone, Copy)]
struct OpenAiName<'a> {
    name: &'a str,
    version: Option<(u32, u32)>,
    reasons_by_name: bool,
    o_series: bool,
    pro: bool,
}

impl<'a> OpenAiName<'a> {
    fn parse(model: &'a str) -> Self {
        let name = model.rsplit('/').next().unwrap_or(model);
        let (version, single_digit_gpt_5_plus) = parse_gpt(name);
        let o_series = matches!(
            name.as_bytes(),
            [b'o', b'0'..=b'9'] | [b'o', b'0'..=b'9', b'-' | b'0'..=b'9', ..]
        );
        let pro = name.ends_with("-pro") || name.contains("-pro-");
        Self {
            name,
            version,
            reasons_by_name: single_digit_gpt_5_plus || o_series,
            o_series,
            pro,
        }
    }

    /// Whether `self` reasons by its id alone: `Some(true)` for a single-digit
    /// GPT major of 5 or more and the o-series, `Some(false)` for any other
    /// numbered GPT, `None` for an id that names neither.
    fn reasons(self) -> Option<bool> {
        if self.reasons_by_name {
            Some(true)
        } else {
            self.version.map(|_| false)
        }
    }

    /// Whether an unlisted model can turn reasoning off on Chat or Responses:
    /// non-reasoning and unknown ids always can; o-series, `-pro`, GPT-5.0,
    /// GPT-6 Astra, GPT-6.1 Sol, and GPT-6.2 cannot.
    fn can_disable(self) -> bool {
        if self.reasons() != Some(true) {
            return true;
        }
        let gpt6_always_on = [
            super::completion::GPT_6_ASTRA,
            super::completion::GPT_6_1_SOL,
            super::completion::GPT_6_2_ASTRA,
            super::completion::GPT_6_2_SOL,
        ]
        .iter()
        .any(|prefix| self.name.starts_with(prefix));
        !(self.o_series || self.pro || self.version == Some((5, 0)) || gpt6_always_on)
    }

    fn caches_by_options(self) -> bool {
        self.version.is_some_and(|version| version >= (5, 6))
    }
}

/// Parses `gpt-<major>[.<minor>]` in one pass, returning `(version, single_digit_gpt_5_plus)`.
fn parse_gpt(name: &str) -> (Option<(u32, u32)>, bool) {
    let Some(rest) = name.strip_prefix("gpt-") else {
        return (None, false);
    };
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    let Some(major) = rest.get(..end).and_then(|s| s.parse::<u32>().ok()) else {
        return (None, false);
    };
    let single_digit_sep = end == 1
        && rest
            .as_bytes()
            .get(1)
            .is_none_or(|b| matches!(b, b'.' | b'-'));
    let minor = rest
        .get(end..)
        .and_then(|rest| rest.strip_prefix('.'))
        .and_then(|rest| {
            let mend = rest
                .find(|c: char| !c.is_ascii_digit())
                .unwrap_or(rest.len());
            rest.get(..mend)?.parse().ok()
        })
        .unwrap_or(0);
    (Some((major, minor)), single_digit_sep && major >= 5)
}

/// The catalog entry of OpenAI's `model`, read past a `vendor/` prefix and
/// a dated snapshot suffix. `None` for a model the catalog does not list (an
/// Azure deployment name, a fine-tune).
pub(crate) fn openai_spec<'f>(facts: &'f ModelFacts, model: &str) -> Option<&'f ModelSpec> {
    let name = model.rsplit('/').next().unwrap_or(model);
    facts.for_model(super::wire::OPENAI.name, name)
}

/// Whether OpenAI's `model` reasons, as its catalog entry says, else by its
/// id ([`OpenAiName::reasons`]).
pub(crate) fn reasons(facts: &ModelFacts, model: &str) -> Option<bool> {
    openai_reasons(openai_spec(facts, model), OpenAiName::parse(model))
}

fn openai_reasons(spec: Option<&ModelSpec>, parsed: OpenAiName<'_>) -> Option<bool> {
    match spec {
        Some(spec) => Some(spec.reasoning.supported()),
        None => parsed.reasons(),
    }
}

/// `top_p` on OpenAI's Chat Completions and Responses: the catalog's
/// sampling rule, or a model id's generation rule when the catalog has no
/// rule for it.
fn openai_top_p(
    spec: Option<&ModelSpec>,
    parsed: OpenAiName<'_>,
    top_p: f64,
    reasoning: Option<&Reasoning>,
) -> Mapping {
    let reasoning_off = matches!(reasoning, Some(Reasoning::Off));
    if let Some(spec) = spec
        && let Some(sampling) = spec.sampling
    {
        return match sampling {
            Sampling::Any => send("top_p", top_p),
            Sampling::Never => Mapping::unsupported("this model takes no sampling parameters"),
            Sampling::ReasoningOff if reasoning_off || !spec.reasons_by_default() => {
                send("top_p", top_p)
            }
            Sampling::ReasoningOff => {
                Mapping::unsupported("a reasoning model takes `top_p` only at effort `none`")
            }
        };
    }
    match parsed.reasons() {
        Some(false) | None => send("top_p", top_p),
        Some(true) if !parsed.can_disable() => {
            Mapping::unsupported("this model takes no sampling parameters")
        }
        Some(true) if parsed.version == Some((5, 5)) => {
            Mapping::unsupported("GPT-5.5 rejects `top_p`")
        }
        Some(true) if reasoning_off => send("top_p", top_p),
        Some(true) => Mapping::unsupported("a reasoning model takes `top_p` only at effort `none`"),
    }
}

/// `stop` on OpenAI's Chat Completions: at most 4 sequences, and none on a
/// reasoning model (the o-series and the GPT-5 family), at any effort.
fn openai_stop(reasons: Option<bool>, stop: &[String]) -> Mapping {
    match reasons {
        Some(true) => Mapping::unsupported("an OpenAI reasoning model takes no `stop`"),
        Some(false) | None => stop_list(stop, Some(4)),
    }
}

/// `verbosity` on OpenAI's Chat Completions and Responses. A model that
/// does not reason takes only `medium`, its default, so `Medium` sends
/// nothing there and the other levels are refused.
fn openai_verbosity(reasons: Option<bool>, verbosity: &Verbosity, endpoint: Endpoint) -> Mapping {
    match (reasons, verbosity) {
        (Some(false), Verbosity::Medium) => Mapping::Omit("`medium` is the model's only verbosity"),
        (Some(false), Verbosity::Low | Verbosity::High) => {
            Mapping::unsupported("this model takes only `medium` verbosity")
        }
        (Some(true) | None, _) => endpoint.verbosity(verbosity),
    }
}

/// Why OpenAI's `model` cannot turn reasoning off, or `None` when it can (or
/// does not reason): its catalog entry's `can_disable`, else its parsed id.
fn off_refusal(spec: Option<&ModelSpec>, parsed: OpenAiName<'_>) -> Option<Mapping> {
    let can_disable = spec
        .and_then(|spec| spec.reasoning.can_disable())
        .unwrap_or_else(|| parsed.can_disable());
    (!can_disable).then(|| Mapping::unsupported("this model cannot turn reasoning off"))
}

/// Whether `model`'s prompt cache takes `prompt_cache_options` (GPT-5.6 and
/// later).
pub(crate) fn caches_by_options(facts: &ModelFacts, model: &str) -> bool {
    openai_caches_by_options(openai_spec(facts, model), OpenAiName::parse(model))
}

fn openai_caches_by_options(spec: Option<&ModelSpec>, parsed: OpenAiName<'_>) -> bool {
    match spec {
        Some(spec) => spec.compat.prompt_cache_options,
        None => parsed.caches_by_options(),
    }
}

/// Format a positive whole-second duration as an OpenAI `prompt_cache_options.ttl`
/// string (`"30m"`, `"12h"`, `"90s"`).
fn format_openai_ttl(duration: std::time::Duration) -> Result<String, &'static str> {
    if duration.is_zero() || duration.subsec_nanos() != 0 {
        return Err("prompt cache retention duration must be a positive whole number of seconds");
    }
    let secs = duration.as_secs();
    if secs.is_multiple_of(3600) {
        Ok(format!("{}h", secs / 3600))
    } else if secs.is_multiple_of(60) {
        Ok(format!("{}m", secs / 60))
    } else {
        Ok(format!("{secs}s"))
    }
}

/// OpenAI's prompt cache retention for `model`, from its catalog entry or
/// parsed GPT generation.
fn openai_cache(
    spec: Option<&ModelSpec>,
    parsed: OpenAiName<'_>,
    cache: &CacheRetention,
    long: Mapping,
    allow_custom_ttl: bool,
) -> Mapping {
    let options = openai_caches_by_options(spec, parsed);
    let honours = |retention: CacheRetention| match spec.map(|spec| &spec.caching.retention) {
        Some(listed) if !listed.is_empty() => listed.contains(&retention),
        Some(_) => retention == CacheRetention::Short,
        None => match retention {
            CacheRetention::Short => parsed.version != Some((5, 5)),
            CacheRetention::Long => parsed
                .version
                .is_some_and(|version| version == (4, 1) || version.0 == 5),
            CacheRetention::None | CacheRetention::For(_) => false,
        },
    };
    match cache {
        CacheRetention::None if options => {
            Mapping::Send(json!({"prompt_cache_options": {"mode": "explicit"}}))
        }
        CacheRetention::None => Mapping::unsupported("prompt caching is always on before GPT-5.6"),
        CacheRetention::Short if options => {
            Mapping::Omit("30 minutes is the default retention from GPT-5.6 on")
        }
        CacheRetention::Short if !honours(CacheRetention::Short) => {
            Mapping::unsupported("this model keeps its prompt cache for 24 hours only")
        }
        CacheRetention::Short => Mapping::Send(json!({"prompt_cache_retention": "in_memory"})),
        CacheRetention::Long if options => long,
        CacheRetention::Long if honours(CacheRetention::Long) => {
            Mapping::Send(json!({"prompt_cache_retention": "24h"}))
        }
        CacheRetention::Long => Mapping::unsupported("this model has no extended cache retention"),
        CacheRetention::For(duration) if options && allow_custom_ttl => {
            match format_openai_ttl(*duration) {
                Ok(ttl) => Mapping::Send(json!({"prompt_cache_options": {"ttl": ttl}})),
                Err(reason) => Mapping::unsupported(reason),
            }
        }
        CacheRetention::For(_) if options => Mapping::unsupported(
            "custom prompt cache retention durations are supported on Responses only",
        ),
        CacheRetention::For(_) => {
            Mapping::unsupported("custom prompt cache retention durations require GPT-5.6 or later")
        }
    }
}

/// OpenAI's prompt cache mode (`prompt_cache_options.mode`) for GPT-5.6+.
fn openai_cache_mode(
    spec: Option<&ModelSpec>,
    parsed: OpenAiName<'_>,
    cache: Option<&CacheRetention>,
    mode: CacheMode,
    allow_options: bool,
) -> Mapping {
    if !allow_options || !openai_caches_by_options(spec, parsed) {
        return Mapping::unsupported("prompt cache mode requires GPT-5.6 or later on Responses");
    }
    if matches!(cache, Some(CacheRetention::None)) && mode == CacheMode::Implicit {
        return Mapping::unsupported("CacheMode::Implicit conflicts with CacheRetention::None");
    }
    Mapping::Send(json!({"prompt_cache_options": {"mode": mode.as_str()}}))
}

/// The OpenAI-shaped endpoint a request or option mapping targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Endpoint {
    ChatCompletions,
    Responses,
}

impl Endpoint {
    fn effort(self, effort: &str) -> Mapping {
        match self {
            Self::ChatCompletions => send("reasoning_effort", effort),
            Self::Responses => reasoning_object(effort),
        }
    }

    fn verbosity(self, verbosity: &Verbosity) -> Mapping {
        match self {
            Self::ChatCompletions => send("verbosity", verbosity.as_str()),
            Self::Responses => text_verbosity(verbosity),
        }
    }

    fn seed(self, seed: Option<u64>, chat: impl FnOnce(u64) -> Mapping) -> Mapping {
        match self {
            Self::ChatCompletions => Mapping::of(seed, chat),
            Self::Responses => no_seed(seed),
        }
    }

    fn stop(self, stop: &[String], chat: impl FnOnce(&[String]) -> Mapping) -> Mapping {
        match self {
            Self::ChatCompletions => Mapping::of_stop(stop, chat),
            Self::Responses => no_stop(stop),
        }
    }
}

/// OpenAI's own endpoints plus Azure Chat Completions.
#[derive(Clone, Copy)]
enum OpenAiRoute {
    Chat,
    Azure { dated: bool },
    Responses,
}

impl OpenAiRoute {
    fn endpoint(self) -> Endpoint {
        match self {
            Self::Chat | Self::Azure { .. } => Endpoint::ChatCompletions,
            Self::Responses => Endpoint::Responses,
        }
    }
}

/// `body` after the refusals of OpenAI's catalog entry for its model, by
/// its exact id (an OpenRouter `openai/` id is the gateway's to check),
/// reported through the request's policy by
/// [`catalog_refusals`](crate::completion::options::catalog_refusals): a
/// request that sets no generation options is sent as built. It applies
/// the [`Sampling::ReasoningOff`] rule of [`ModelSpec::refusals`] to the
/// final body, which also holds what `additional_params` and the provider
/// options set, with the effort the body asks for: while the model reasons
/// it takes no `temperature`, `top_p` or `top_logprobs` (nor, on Chat
/// Completions, `logprobs`). One rule is the route's own: a model whose
/// `chat_tools` is [`ChatTools::Never`], or [`ChatTools::ReasoningOff`]
/// while its reasoning cannot be turned off, takes no tools on Chat
/// Completions at all.
///
/// # Errors
///
/// A refusal under [`OnUnsupported::Error`](crate::completion::OnUnsupported::Error).
pub(crate) fn check_body(
    target: &dyn ReplayTarget,
    facts: &ModelFacts,
    request: &CompletionRequest,
    body: FinalBody,
    endpoint: Endpoint,
) -> Result<FinalBody, EncodeError> {
    let refusals = body_refusals(facts, &body, endpoint);
    crate::completion::options::catalog_refusals(target, request, body, refusals)
}

/// The parts of `body` the catalog entry of its model refuses on
/// `endpoint`, as [`check_body`] describes.
fn body_refusals(facts: &ModelFacts, body: &FinalBody, endpoint: Endpoint) -> Vec<BodyRefusal> {
    let Some(model) = body.get("model").and_then(serde_json::Value::as_str) else {
        return Vec::new();
    };
    let Some(spec) = facts.for_model(super::wire::OPENAI.name, model) else {
        return Vec::new();
    };
    let (effort, effort_field, sampling): (_, _, &[&'static str]) = match endpoint {
        Endpoint::ChatCompletions => (
            body.get("reasoning_effort"),
            "reasoning_effort",
            &["temperature", "top_p", "top_logprobs", "logprobs"],
        ),
        Endpoint::Responses => (
            body.pointer("/reasoning/effort"),
            "reasoning.effort",
            &["temperature", "top_p", "top_logprobs"],
        ),
    };
    let reasons = effort
        .and_then(serde_json::Value::as_str)
        .map_or_else(|| spec.reasons_by_default(), |effort| effort != "none");
    let present = |field: &str| body.get(field).is_some_and(|value| !value.is_null());
    // `Sampling::Never` is the shared rule's alone: it refuses the typed
    // fields before the wire encodes.
    let sampling_refusals = (reasons && spec.sampling == Some(Sampling::ReasoningOff))
        .then(|| {
            sampling
                .iter()
                .copied()
                .filter(|field| present(field))
                .map(|field| {
                    let fix = match spec.reasoning.can_disable() == Some(true) {
                        true => format!("remove `{field}` or set `{effort_field}` to `none`"),
                        false => format!("remove `{field}`"),
                    };
                    BodyRefusal {
                        field,
                        reason: format!(
                            "the model rejects `{field}` while it reasons, which it does unless \
                             `{effort_field}` is `none`; {fix}"
                        ),
                    }
                })
        })
        .into_iter()
        .flatten();
    let carries_tools = body
        .get("tools")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|tools| !tools.is_empty());
    let tools_refused = match spec.compat.chat_tools {
        Some(ChatTools::Never) => true,
        Some(ChatTools::ReasoningOff) => spec.reasoning.can_disable() == Some(false),
        Some(ChatTools::Any) | None => false,
    };
    let tool_refusal = (endpoint == Endpoint::ChatCompletions && carries_tools && tools_refused)
        .then(|| BodyRefusal {
            field: "tools",
            reason: "the model cannot call tools through Chat Completions; use the Responses API"
                .to_owned(),
        });
    sampling_refusals.chain(tool_refusal).collect()
}

/// Why the model `spec` describes cannot take effort `effort`, from its
/// catalog levels, or `None` when it can or the catalog does not list it or
/// its levels.
fn effort_refusal(spec: Option<&ModelSpec>, effort: &Effort) -> Option<Mapping> {
    let levels = spec?.reasoning.levels()?;
    (!levels.contains(effort)).then(|| {
        Mapping::unsupported(format!(
            "this model has no `{}` effort level",
            effort.as_str()
        ))
    })
}

/// The reasoning a gateway dialect's catalog row gives for `model`, or
/// `None` when the catalog does not list it.
fn catalog_reasoning<'f>(
    facts: &'f ModelFacts,
    dialect: &str,
    model: &str,
) -> Option<&'f ReasoningSupport> {
    Some(&facts.for_model(dialect, model)?.reasoning)
}

/// Why `dialect`'s `model` cannot take `reasoning`, as its catalog row says,
/// or `None` when it can, the catalog does not list it or does not know its
/// reasoning controls.
fn catalog_refusal(
    facts: &ModelFacts,
    dialect: &str,
    model: &str,
    reasoning: &Reasoning,
) -> Option<Mapping> {
    catalog_reasoning(facts, dialect, model)?
        .refusal(reasoning)
        .map(Mapping::unsupported)
}

/// `cache_key` as `prompt_cache_key`, the key the provider routes cached
/// prompts by.
fn prompt_cache_key(cache_key: Option<&str>) -> Mapping {
    send_opt(cache_key, "prompt_cache_key")
}

/// Reasoning effort on a dialect whose catalog rows decide the levels a
/// model takes and whether it can turn reasoning off, `none` for `Off`.
fn catalog_level(
    facts: &ModelFacts,
    dialect: &str,
    model: &str,
    reasoning: &Reasoning,
    budget: &str,
    endpoint: Endpoint,
) -> Mapping {
    match reasoning {
        Reasoning::Budget { .. } => Mapping::unsupported(budget),
        Reasoning::Off => catalog_refusal(facts, dialect, model, reasoning)
            .unwrap_or_else(|| endpoint.effort("none")),
        Reasoning::Effort(level) => catalog_refusal(facts, dialect, model, reasoning)
            .unwrap_or_else(|| endpoint.effort(level.as_str())),
    }
}

/// A `stop` list, refused past `limit` sequences.
fn stop_list(stop: &[String], limit: Option<usize>) -> Mapping {
    match limit {
        Some(limit) if stop.len() > limit => {
            Mapping::unsupported(format!("at most {limit} stop sequences are taken"))
        }
        _ => send("stop", stop),
    }
}

/// `value` sent under `key`.
fn send(key: &str, value: impl Into<serde_json::Value>) -> Mapping {
    Mapping::Send(json!({ key: value.into() }))
}

/// Sends `value` under `key` when set.
fn send_opt<T: Into<serde_json::Value>>(value: Option<T>, key: &str) -> Mapping {
    Mapping::of(value, |value| send(key, value))
}

/// Refuses an optional field with `reason` when set.
fn refuse<T>(value: Option<T>, reason: &str) -> Mapping {
    Mapping::of(value, |_| Mapping::unsupported(reason))
}

/// Refuses `stop` with `reason` when non-empty.
fn refuse_stop(stop: &[String], reason: &str) -> Mapping {
    Mapping::of_stop(stop, |_| Mapping::unsupported(reason))
}

/// Maps `stop` to a stop list with optional sequence `limit`.
fn stop_opt(stop: &[String], limit: Option<usize>) -> Mapping {
    Mapping::of_stop(stop, |stop| stop_list(stop, limit))
}

/// `parallel_tool_calls` sent as set.
fn send_parallel(parallel: bool) -> Mapping {
    send("parallel_tool_calls", parallel)
}

/// The `service_tier` OpenAI names each tier by.
fn openai_tier(tier: &ServiceTier) -> Mapping {
    let tier = match tier {
        ServiceTier::Auto => "auto",
        ServiceTier::Default => "default",
        ServiceTier::Flex => "flex",
        ServiceTier::Priority => "priority",
    };
    send("service_tier", tier)
}

/// `reasoning_effort` set to the level's word.
fn reasoning_effort(effort: &Effort) -> Mapping {
    send("reasoning_effort", effort.as_str())
}

/// `reasoning` on the Responses API, as `reasoning.effort`.
fn reasoning_object(effort: &str) -> Mapping {
    send("reasoning", json!({"effort": effort}))
}

/// `verbosity` for the Responses API, inside `text`.
fn text_verbosity(verbosity: &Verbosity) -> Mapping {
    send("text", json!({"verbosity": verbosity.as_str()}))
}

fn no_seed(seed: Option<u64>) -> Mapping {
    refuse(seed, "Responses has no seed parameter")
}

fn no_stop(stop: &[String]) -> Mapping {
    refuse_stop(stop, "Responses has no stop parameter")
}

/// `thinking: enabled` paired with `reasoning_effort` for DeepSeek and Z.AI.
fn thinking_effort(effort: &Effort) -> Mapping {
    Mapping::Send(json!({
        "thinking": {"type": "enabled"},
        "reasoning_effort": effort.as_str(),
    }))
}

/// Effort-only Chat reasoning that maps `Off` to `none` and refuses budgets.
fn effort_only(reasoning: &Reasoning, budget: &str) -> Mapping {
    match reasoning {
        Reasoning::Off => send("reasoning_effort", "none"),
        Reasoning::Effort(effort) => reasoning_effort(effort),
        Reasoning::Budget { .. } => Mapping::unsupported(budget),
    }
}

/// A passive short-only cache: omits `Short` and refuses `None` and `Long`.
fn passive_cache(cache: &CacheRetention, omit: &'static str, unsupported: &str) -> Mapping {
    match cache {
        CacheRetention::Short => Mapping::Omit(omit),
        CacheRetention::None | CacheRetention::Long | CacheRetention::For(_) => {
            Mapping::unsupported(unsupported)
        }
    }
}

/// A cache that is always on at its default retention: `Short` sends
/// nothing; `None` and `Long` cannot be honoured.
fn automatic_cache(cache: &CacheRetention) -> Mapping {
    passive_cache(
        cache,
        "prompt caching is automatic",
        "prompt caching is automatic, with no retention setting",
    )
}

fn effective_model<'a>(request: &'a CompletionRequest, default: &'a str) -> &'a str {
    request
        .model
        .as_deref()
        .filter(|model| !model.is_empty())
        .unwrap_or(default)
}

/// The model `request` names, else the one `chat` was built for.
fn model<'a>(chat: &'a Chat, request: &'a CompletionRequest) -> &'a str {
    effective_model(request, &chat.model)
}

// Each dialect's Chat Completions option policy (section 2.2 of
// `TYPED_OPTIONS.md`), which its `Quirks::option_policy` names.
pub(crate) static OPENAI: Policy =
    OptionPolicy(|c, r, f| openai(&c.facts, model(c, r), f, OpenAiRoute::Chat));
pub(crate) static AZURE: Policy = OptionPolicy(|chat, request, fields| {
    let dated = chat
        .provider
        .api_version
        .as_deref()
        .is_some_and(|version| version <= super::wire::AZURE_DEFAULT_API_VERSION);
    openai(
        &chat.facts,
        model(chat, request),
        fields,
        OpenAiRoute::Azure { dated },
    )
});
pub(crate) static OPENROUTER: Policy =
    OptionPolicy(|c, r, f| openrouter(&c.facts, model(c, r), f, Endpoint::ChatCompletions));
pub(crate) static DEEPSEEK: Policy = OptionPolicy(|_, _, fields| deepseek(fields));
pub(crate) static MISTRAL: Policy = OptionPolicy(|c, r, f| mistral(&c.facts, model(c, r), f));
pub(crate) static GROQ: Policy =
    OptionPolicy(|c, r, f| groq(&c.facts, model(c, r), f, Endpoint::ChatCompletions));
pub(crate) static XAI: Policy =
    OptionPolicy(|c, r, f| xai(&c.facts, model(c, r), f, Endpoint::ChatCompletions));
pub(crate) static TOGETHER: Policy = OptionPolicy(|_, _, fields| together(fields));
pub(crate) static VENICE: Policy = OptionPolicy(|c, r, f| venice(&c.facts, model(c, r), f));
pub(crate) static MOONSHOT: Policy =
    OptionPolicy(|c, r, f| moonshot(model(c, r), f, Endpoint::ChatCompletions));
pub(crate) static ZAI: Policy = OptionPolicy(|c, r, f| zai(model(c, r), f));
pub(crate) static LLAMACPP: Policy = OptionPolicy(|_, _, fields| llamacpp(fields));
pub(crate) static OLLAMA: Policy = OptionPolicy(|_, _, fields| ollama(fields));
pub(crate) static COHERE: Policy = OptionPolicy(|c, r, f| cohere(&c.facts, model(c, r), f));
pub(crate) static PERPLEXITY: Policy = OptionPolicy(|c, r, f| perplexity(model(c, r), f));
pub(crate) static MINIMAX: Policy =
    OptionPolicy(|c, r, f| minimax(model(c, r), f, Endpoint::ChatCompletions));
pub(crate) static XIAOMIMIMO: Policy = OptionPolicy(|_, _, fields| xiaomimimo(fields));
pub(crate) static MIRA: Policy =
    OptionPolicy(|_, _, fields| refuse_all(fields, "Mira rejects every pass-through parameter"));
pub(crate) static UNVERIFIED: Policy =
    OptionPolicy(|_, _, fields| refuse_all(fields, "unverified for this provider"));
pub(crate) static COPILOT: Policy =
    OptionPolicy(|_, _, fields| refuse_all(fields, "unverified for copilot"));
/// A gateway's: no option mapping is known, so every option set but
/// `cache_key` is refused, and `cache_key` is omitted from the request body.
pub(crate) static GATEWAY: Policy = OptionPolicy(|_, _, fields| {
    refuse_all(
        fields,
        "no option mapping is known for this gateway; send it through `additional_params`",
    )
});

/// OpenAI's Chat Completions, Azure Chat Completions, and Responses routes.
fn openai(
    facts: &ModelFacts,
    model: &str,
    fields: OptionFields<'_>,
    route: OpenAiRoute,
) -> OptionMap {
    let endpoint = route.endpoint();
    // rig's default Azure `api-version` predates these fields.
    let dated = matches!(route, OpenAiRoute::Azure { dated: true });
    let refuse_dated = || {
        Mapping::unsupported(format!(
            "unverified on Azure `api-version` {}; set a later one",
            super::wire::AZURE_DEFAULT_API_VERSION
        ))
    };
    let spec = openai_spec(facts, model);
    let parsed = OpenAiName::parse(model);
    let reasons = openai_reasons(spec, parsed);
    OptionMap {
        reasoning: Mapping::of(fields.reasoning, |reasoning| {
            if dated {
                return refuse_dated();
            }
            match reasoning {
                Reasoning::Budget { .. } => Mapping::unsupported(match route {
                    OpenAiRoute::Responses => "Responses takes an effort level, not a budget",
                    OpenAiRoute::Chat | OpenAiRoute::Azure { .. } => {
                        "Chat Completions takes an effort level, not a budget"
                    }
                }),
                Reasoning::Off | Reasoning::Effort(_) if reasons == Some(false) => {
                    Mapping::does_not_reason(reasoning)
                }
                Reasoning::Off => {
                    off_refusal(spec, parsed).unwrap_or_else(|| endpoint.effort("none"))
                }
                Reasoning::Effort(Effort::Max) if matches!(route, OpenAiRoute::Azure { .. }) => {
                    Mapping::unsupported("Azure takes `max` effort only on Responses")
                }
                Reasoning::Effort(effort) => {
                    effort_refusal(spec, effort).unwrap_or_else(|| endpoint.effort(effort.as_str()))
                }
            }
        }),
        cache: Mapping::of(fields.cache, |cache| {
            if dated {
                return refuse_dated();
            }
            let allow_custom_ttl = matches!(route, OpenAiRoute::Responses);
            let long = match route {
                OpenAiRoute::Responses => send("prompt_cache_options", json!({"ttl": "12h"})),
                OpenAiRoute::Chat | OpenAiRoute::Azure { .. } => {
                    Mapping::unsupported("Chat Completions has no longer retention from GPT-5.6 on")
                }
            };
            openai_cache(spec, parsed, cache, long, allow_custom_ttl)
        }),
        cache_mode: Mapping::of(fields.cache_mode, |mode| {
            if dated {
                return refuse_dated();
            }
            openai_cache_mode(
                spec,
                parsed,
                fields.cache,
                mode,
                matches!(route, OpenAiRoute::Responses),
            )
        }),
        service_tier: match route {
            OpenAiRoute::Azure { .. } => refuse(fields.service_tier, "unverified for azure.openai"),
            OpenAiRoute::Chat | OpenAiRoute::Responses => {
                Mapping::of(fields.service_tier, openai_tier)
            }
        },
        verbosity: Mapping::of(fields.verbosity, |verbosity| {
            if dated {
                return refuse_dated();
            }
            openai_verbosity(reasons, verbosity, endpoint)
        }),
        parallel_tool_calls: Mapping::of(fields.parallel_tool_calls, send_parallel),
        top_p: Mapping::of(fields.top_p, |top_p| {
            openai_top_p(spec, parsed, top_p, fields.reasoning)
        }),
        seed: endpoint.seed(fields.seed, |seed| send("seed", seed)),
        stop: endpoint.stop(fields.stop, |stop| openai_stop(reasons, stop)),
        cache_key: match route {
            OpenAiRoute::Azure { .. } => Mapping::unrouted(fields.cache_key),
            OpenAiRoute::Chat | OpenAiRoute::Responses => prompt_cache_key(fields.cache_key),
        },
    }
}

/// The OpenRouter upstreams that cache automatically, by `vendor/` prefix.
const AUTOMATIC_UPSTREAMS: [&str; 4] = ["openai/", "deepseek/", "x-ai/", "groq/"];

/// OpenRouter's `cache` for `model`, shared by its Chat and Responses
/// routes: a top-level marker for an upstream that takes one, nothing for
/// one that caches by itself.
fn openrouter_cache(model: &str, cache: &CacheRetention) -> Mapping {
    let automatic = AUTOMATIC_UPSTREAMS
        .iter()
        .any(|prefix| model.starts_with(prefix));
    match (cache, automatic) {
        (CacheRetention::None, true) => {
            Mapping::unsupported("this upstream caches automatically and cannot be stopped")
        }
        (CacheRetention::None, false) => Mapping::Omit("no cache marker is sent"),
        (CacheRetention::Short, true) => Mapping::Omit("this upstream caches automatically"),
        (CacheRetention::Short, false) => send("cache_control", json!({"type": "ephemeral"})),
        (CacheRetention::Long, true) => {
            Mapping::unsupported("this upstream has no one-hour cache retention")
        }
        (CacheRetention::Long, false) => {
            send("cache_control", json!({"type": "ephemeral", "ttl": "1h"}))
        }
        (CacheRetention::For(_), _) => {
            Mapping::unsupported("OpenRouter does not take custom cache retention durations")
        }
    }
}

/// OpenRouter's `reasoning` object for `model`, shared by its two routes.
/// `Off` is refused where the upstream's catalog row lists its reasoning
/// options and none turns reasoning off.
fn openrouter_reasoning(facts: &ModelFacts, model: &str, reasoning: &Reasoning) -> Mapping {
    let cannot_disable = || {
        catalog_reasoning(facts, super::wire::OPENROUTER.name, model).is_some_and(|reasoning| {
            reasoning.supported() && reasoning.can_disable() == Some(false)
        })
    };
    match reasoning {
        Reasoning::Off if cannot_disable() => {
            Mapping::unsupported("this upstream cannot turn reasoning off")
        }
        Reasoning::Off => send("reasoning", json!({"effort": "none"})),
        Reasoning::Effort(effort) => send("reasoning", json!({"effort": effort.as_str()})),
        Reasoning::Budget { .. } if model.starts_with("openai/") || model.starts_with("x-ai/") => {
            Mapping::unsupported("this upstream takes an effort level, not a budget")
        }
        Reasoning::Budget { tokens } => send("reasoning", json!({"max_tokens": tokens})),
    }
}

/// OpenRouter's `service_tier`, which has no `auto` value.
fn openrouter_tier(tier: &ServiceTier) -> Mapping {
    match tier {
        ServiceTier::Auto => Mapping::Omit("requests use the standard tier unless one is named"),
        tier => openai_tier(tier),
    }
}

fn openrouter(
    facts: &ModelFacts,
    model: &str,
    fields: OptionFields<'_>,
    endpoint: Endpoint,
) -> OptionMap {
    OptionMap {
        reasoning: Mapping::of(fields.reasoning, |reasoning| {
            openrouter_reasoning(facts, model, reasoning)
        }),
        cache: Mapping::of(fields.cache, |cache| match (endpoint, cache) {
            (Endpoint::Responses, CacheRetention::None)
                if model.starts_with("openai/") && caches_by_options(facts, model) =>
            {
                send("prompt_cache_options", json!({"mode": "explicit"}))
            }
            (_, cache) => openrouter_cache(model, cache),
        }),
        cache_mode: Mapping::no_cache_mode(fields.cache_mode),
        service_tier: Mapping::of(fields.service_tier, openrouter_tier),
        verbosity: Mapping::of(fields.verbosity, |verbosity| endpoint.verbosity(verbosity)),
        parallel_tool_calls: Mapping::of(fields.parallel_tool_calls, send_parallel),
        top_p: send_opt(fields.top_p, "top_p"),
        seed: endpoint.seed(fields.seed, |seed| send("seed", seed)),
        stop: endpoint.stop(fields.stop, |stop| stop_list(stop, Some(4))),
        cache_key: Mapping::unrouted(fields.cache_key),
    }
}

fn deepseek(fields: OptionFields<'_>) -> OptionMap {
    const UNDOCUMENTED: &str = "DeepSeek does not document this parameter";
    OptionMap {
        reasoning: Mapping::of(fields.reasoning, |reasoning| match reasoning {
            Reasoning::Off => send("thinking", json!({"type": "disabled"})),
            Reasoning::Effort(effort @ (Effort::Low | Effort::High | Effort::Max)) => {
                thinking_effort(effort)
            }
            Reasoning::Effort(effort) => Mapping::unsupported(format!(
                "DeepSeek takes `low`, `high` and `max`, not `{}`",
                effort.as_str()
            )),
            Reasoning::Budget { .. } => {
                Mapping::unsupported("DeepSeek takes an effort level, not a budget")
            }
        }),
        cache: Mapping::of(fields.cache, |cache| {
            passive_cache(
                cache,
                "the disk cache is always on",
                "the disk cache is always on, with a fixed retention",
            )
        }),
        cache_mode: Mapping::no_cache_mode(fields.cache_mode),
        service_tier: refuse(fields.service_tier, UNDOCUMENTED),
        verbosity: refuse(fields.verbosity, UNDOCUMENTED),
        parallel_tool_calls: refuse(fields.parallel_tool_calls, UNDOCUMENTED),
        top_p: send_opt(fields.top_p, "top_p"),
        seed: refuse(fields.seed, UNDOCUMENTED),
        stop: stop_opt(fields.stop, Some(16)),
        cache_key: Mapping::unrouted(fields.cache_key),
    }
}

fn mistral(facts: &ModelFacts, model: &str, fields: OptionFields<'_>) -> OptionMap {
    OptionMap {
        reasoning: Mapping::of(fields.reasoning, |reasoning| {
            catalog_level(
                facts,
                super::wire::MISTRAL.name,
                model,
                reasoning,
                "Mistral takes an effort level, not a budget",
                Endpoint::ChatCompletions,
            )
        }),
        cache: Mapping::of(fields.cache, automatic_cache),
        cache_mode: Mapping::no_cache_mode(fields.cache_mode),
        service_tier: Mapping::of(fields.service_tier, |tier| match tier {
            ServiceTier::Auto => send("service_tier", "auto"),
            ServiceTier::Default => send("service_tier", "standard_only"),
            ServiceTier::Flex | ServiceTier::Priority => {
                Mapping::unsupported("Mistral takes the `auto` and standard tiers only")
            }
        }),
        verbosity: refuse(fields.verbosity, "Mistral has no verbosity setting"),
        parallel_tool_calls: Mapping::of(fields.parallel_tool_calls, send_parallel),
        top_p: send_opt(fields.top_p, "top_p"),
        seed: send_opt(fields.seed, "random_seed"),
        stop: stop_opt(fields.stop, None),
        cache_key: prompt_cache_key(fields.cache_key),
    }
}

/// Groq's `reasoning` on either route.
fn groq_reasoning(
    facts: &ModelFacts,
    model: &str,
    reasoning: &Reasoning,
    endpoint: Endpoint,
) -> Mapping {
    match reasoning {
        // An id the catalog does not list keeps the name rule.
        Reasoning::Off
            if model.contains("gpt-oss")
                && facts.for_model(super::wire::GROQ.name, model).is_none() =>
        {
            Mapping::unsupported("GPT-OSS cannot turn reasoning off")
        }
        reasoning => catalog_level(
            facts,
            super::wire::GROQ.name,
            model,
            reasoning,
            "Groq takes an effort level, not a budget",
            endpoint,
        ),
    }
}

fn groq(
    facts: &ModelFacts,
    model: &str,
    fields: OptionFields<'_>,
    endpoint: Endpoint,
) -> OptionMap {
    OptionMap {
        reasoning: Mapping::of(fields.reasoning, |reasoning| {
            groq_reasoning(facts, model, reasoning, endpoint)
        }),
        cache: Mapping::of(fields.cache, automatic_cache),
        cache_mode: Mapping::no_cache_mode(fields.cache_mode),
        service_tier: Mapping::of(fields.service_tier, |tier| match tier {
            ServiceTier::Auto => send("service_tier", "auto"),
            ServiceTier::Default => send("service_tier", "on_demand"),
            ServiceTier::Flex => send("service_tier", "flex"),
            ServiceTier::Priority => send("service_tier", "performance"),
        }),
        verbosity: refuse(fields.verbosity, "Groq has no verbosity setting"),
        parallel_tool_calls: Mapping::of(fields.parallel_tool_calls, send_parallel),
        top_p: send_opt(fields.top_p, "top_p"),
        seed: endpoint.seed(fields.seed, |seed| send("seed", seed)),
        stop: endpoint.stop(fields.stop, |stop| stop_list(stop, Some(4))),
        cache_key: Mapping::unrouted(fields.cache_key),
    }
}

/// Whether xAI's `model` reasons, as its catalog entry says; a Grok model
/// the catalog does not list reasons unless its id says `non-reasoning`.
fn grok_reasons(spec: Option<&ModelSpec>, model: &str) -> bool {
    spec.map_or(!model.contains("non-reasoning"), |spec| {
        spec.reasoning.supported()
    })
}

/// xAI's `reasoning` on either route. The levels a model takes are its
/// catalog entry's; one whose entry does not list them takes every xAI level.
fn xai_reasoning(
    spec: Option<&ModelSpec>,
    model: &str,
    reasoning: &Reasoning,
    endpoint: Endpoint,
) -> Mapping {
    match reasoning {
        Reasoning::Off if spec.is_some_and(|spec| spec.reasoning.can_disable() == Some(true)) => {
            endpoint.effort("none")
        }
        Reasoning::Off if grok_reasons(spec, model) => {
            Mapping::unsupported("a reasoning Grok model cannot turn reasoning off")
        }
        Reasoning::Off => Mapping::Omit("the model does not reason"),
        Reasoning::Effort(level @ (Effort::Minimal | Effort::Max)) => {
            Mapping::unsupported(format!("xAI has no `{}` effort level", level.as_str()))
        }
        Reasoning::Effort(level) => {
            effort_refusal(spec, level).unwrap_or_else(|| endpoint.effort(level.as_str()))
        }
        Reasoning::Budget { .. } => Mapping::unsupported("xAI takes an effort level, not a budget"),
    }
}

/// xAI's `service_tier` on either route.
fn xai_tier(tier: &ServiceTier) -> Mapping {
    match tier {
        ServiceTier::Default => send("service_tier", "default"),
        ServiceTier::Priority => send("service_tier", "priority"),
        ServiceTier::Auto | ServiceTier::Flex => {
            Mapping::unsupported("xAI takes the default and priority tiers only")
        }
    }
}

fn xai(facts: &ModelFacts, model: &str, fields: OptionFields<'_>, endpoint: Endpoint) -> OptionMap {
    const RESPONSES_UNSUPPORTED: &str = "xAI's Responses API does not support it";
    let spec = facts.for_model(crate::providers::xai::DIALECT.name, model);
    OptionMap {
        reasoning: Mapping::of(fields.reasoning, |reasoning| {
            xai_reasoning(spec, model, reasoning, endpoint)
        }),
        cache: Mapping::of(fields.cache, automatic_cache),
        cache_mode: Mapping::no_cache_mode(fields.cache_mode),
        service_tier: Mapping::of(fields.service_tier, xai_tier),
        verbosity: refuse(
            fields.verbosity,
            match endpoint {
                Endpoint::ChatCompletions => "xAI has no verbosity setting",
                Endpoint::Responses => RESPONSES_UNSUPPORTED,
            },
        ),
        parallel_tool_calls: Mapping::of(fields.parallel_tool_calls, send_parallel),
        top_p: send_opt(fields.top_p, "top_p"),
        seed: refuse(
            fields.seed,
            match endpoint {
                Endpoint::ChatCompletions => "unverified for xai",
                Endpoint::Responses => RESPONSES_UNSUPPORTED,
            },
        ),
        stop: match endpoint {
            Endpoint::ChatCompletions => {
                Mapping::of_stop(fields.stop, |stop| match grok_reasons(spec, model) {
                    true => Mapping::unsupported("a reasoning Grok model takes no stop sequences"),
                    false => stop_list(stop, None),
                })
            }
            Endpoint::Responses => refuse_stop(fields.stop, RESPONSES_UNSUPPORTED),
        },
        cache_key: prompt_cache_key(fields.cache_key),
    }
}

fn together(fields: OptionFields<'_>) -> OptionMap {
    OptionMap {
        reasoning: Mapping::of(fields.reasoning, |reasoning| match reasoning {
            Reasoning::Off => send("reasoning", json!({"enabled": false})),
            Reasoning::Effort(effort @ (Effort::Low | Effort::Medium | Effort::High)) => {
                Mapping::Send(json!({
                    "reasoning": {"enabled": true},
                    "reasoning_effort": effort.as_str(),
                }))
            }
            Reasoning::Effort(effort) => Mapping::unsupported(format!(
                "Together has no `{}` effort level",
                effort.as_str()
            )),
            Reasoning::Budget { .. } => {
                Mapping::unsupported("Together takes an effort level, not a budget")
            }
        }),
        cache: Mapping::of(fields.cache, automatic_cache),
        cache_mode: Mapping::no_cache_mode(fields.cache_mode),
        service_tier: refuse(fields.service_tier, "Together has no service tiers"),
        verbosity: refuse(fields.verbosity, "Together has no verbosity setting"),
        parallel_tool_calls: refuse(fields.parallel_tool_calls, "unverified for together"),
        top_p: send_opt(fields.top_p, "top_p"),
        seed: send_opt(fields.seed, "seed"),
        stop: stop_opt(fields.stop, None),
        cache_key: Mapping::unrouted(fields.cache_key),
    }
}

fn venice(facts: &ModelFacts, model: &str, fields: OptionFields<'_>) -> OptionMap {
    OptionMap {
        reasoning: Mapping::of(fields.reasoning, |reasoning| {
            catalog_level(
                facts,
                super::wire::VENICE.name,
                model,
                reasoning,
                "Venice takes an effort level, not a budget",
                Endpoint::ChatCompletions,
            )
        }),
        cache: Mapping::of(fields.cache, |cache| match cache {
            CacheRetention::None => {
                Mapping::unsupported("Venice caching cannot be turned off per request")
            }
            CacheRetention::Short => send("prompt_cache_retention", "default"),
            CacheRetention::Long => send("prompt_cache_retention", "24h"),
            CacheRetention::For(_) => {
                Mapping::unsupported("Venice does not take custom cache retention durations")
            }
        }),
        cache_mode: Mapping::no_cache_mode(fields.cache_mode),
        service_tier: refuse(fields.service_tier, "Venice has no service tiers"),
        verbosity: refuse(fields.verbosity, "Venice has no verbosity setting"),
        parallel_tool_calls: Mapping::of(fields.parallel_tool_calls, send_parallel),
        top_p: send_opt(fields.top_p, "top_p"),
        seed: send_opt(fields.seed, "seed"),
        stop: stop_opt(fields.stop, Some(4)),
        cache_key: prompt_cache_key(fields.cache_key),
    }
}

/// Moonshot's `prompt_cache_options` on either route.
fn moonshot_cache(cache: &CacheRetention) -> Mapping {
    match cache {
        CacheRetention::None => {
            Mapping::unsupported("Moonshot caching cannot be turned off per request")
        }
        CacheRetention::Short => send(
            "prompt_cache_options",
            json!({"mode": "implicit", "ttl": "5m"}),
        ),
        CacheRetention::Long => send(
            "prompt_cache_options",
            json!({"mode": "implicit", "ttl": "1h"}),
        ),
        CacheRetention::For(_) => {
            Mapping::unsupported("Moonshot does not take custom cache retention durations")
        }
    }
}

fn moonshot(model: &str, fields: OptionFields<'_>, endpoint: Endpoint) -> OptionMap {
    let unsupported = match endpoint {
        Endpoint::ChatCompletions => "unverified for moonshot",
        Endpoint::Responses => "Moonshot's Responses API does not take it",
    };
    let name = model.rsplit('/').next().unwrap_or(model);
    let k3 = name.starts_with(crate::providers::moonshot::KIMI_K3);
    let k2_6 = name.starts_with(crate::providers::moonshot::KIMI_K2_6);
    OptionMap {
        reasoning: Mapping::of(fields.reasoning, |reasoning| match reasoning {
            Reasoning::Off if endpoint == Endpoint::ChatCompletions && k2_6 => {
                send("thinking", json!({"type": "disabled"}))
            }
            Reasoning::Off => Mapping::unsupported("this model cannot turn thinking off"),
            Reasoning::Effort(effort @ (Effort::Low | Effort::High | Effort::Max)) if k3 => {
                endpoint.effort(effort.as_str())
            }
            Reasoning::Effort(_) => Mapping::unsupported("this model takes no such effort level"),
            Reasoning::Budget { .. } => {
                Mapping::unsupported("Moonshot takes an effort level, not a budget")
            }
        }),
        cache: Mapping::of(fields.cache, moonshot_cache),
        cache_mode: Mapping::no_cache_mode(fields.cache_mode),
        service_tier: refuse(fields.service_tier, unsupported),
        verbosity: refuse(fields.verbosity, unsupported),
        parallel_tool_calls: refuse(fields.parallel_tool_calls, unsupported),
        top_p: refuse(fields.top_p, unsupported),
        seed: endpoint.seed(fields.seed, |_| Mapping::unsupported(unsupported)),
        stop: endpoint.stop(fields.stop, |stop| {
            if stop.iter().any(|sequence| sequence.len() > 32) {
                Mapping::unsupported("Moonshot takes stop sequences of at most 32 bytes")
            } else {
                stop_list(stop, Some(5))
            }
        }),
        cache_key: prompt_cache_key(fields.cache_key),
    }
}

fn zai(model: &str, fields: OptionFields<'_>) -> OptionMap {
    const UNSUPPORTED: &str = "Z.AI has no such parameter";
    // GLM 4 models switch thinking on and off and take no level.
    let toggle_only = model.starts_with("glm-4");
    OptionMap {
        reasoning: Mapping::of(fields.reasoning, |reasoning| match reasoning {
            Reasoning::Off => send("thinking", json!({"type": "disabled"})),
            Reasoning::Effort(effort @ (Effort::Low | Effort::High | Effort::Max))
                if !toggle_only =>
            {
                thinking_effort(effort)
            }
            Reasoning::Effort(_) => Mapping::unsupported("this model takes no such effort level"),
            Reasoning::Budget { .. } => {
                Mapping::unsupported("Z.AI takes an effort level, not a budget")
            }
        }),
        cache: Mapping::of(fields.cache, automatic_cache),
        cache_mode: Mapping::no_cache_mode(fields.cache_mode),
        service_tier: refuse(fields.service_tier, UNSUPPORTED),
        verbosity: refuse(fields.verbosity, UNSUPPORTED),
        parallel_tool_calls: refuse(fields.parallel_tool_calls, UNSUPPORTED),
        top_p: Mapping::of(fields.top_p, |top_p| {
            if (0.01..=1.0).contains(&top_p) {
                send("top_p", top_p)
            } else {
                Mapping::unsupported("Z.AI takes `top_p` from 0.01 to 1.0")
            }
        }),
        seed: refuse(fields.seed, UNSUPPORTED),
        stop: stop_opt(fields.stop, Some(4)),
        cache_key: Mapping::unrouted(fields.cache_key),
    }
}

fn llamacpp(fields: OptionFields<'_>) -> OptionMap {
    OptionMap {
        reasoning: Mapping::of(fields.reasoning, |reasoning| {
            effort_only(
                reasoning,
                "llama.cpp sets a reasoning budget per server, not per request",
            )
        }),
        cache: Mapping::of(fields.cache, |cache| match cache {
            CacheRetention::None => send("cache_prompt", false),
            CacheRetention::Short => Mapping::Omit("llama-server reuses the prompt cache"),
            CacheRetention::Long | CacheRetention::For(_) => {
                Mapping::unsupported("llama.cpp has no cache retention")
            }
        }),
        cache_mode: Mapping::no_cache_mode(fields.cache_mode),
        service_tier: refuse(fields.service_tier, "llama.cpp has no service tiers"),
        verbosity: refuse(fields.verbosity, "llama.cpp has no verbosity setting"),
        parallel_tool_calls: Mapping::of(fields.parallel_tool_calls, send_parallel),
        top_p: send_opt(fields.top_p, "top_p"),
        seed: send_opt(fields.seed, "seed"),
        stop: stop_opt(fields.stop, None),
        cache_key: Mapping::unrouted(fields.cache_key),
    }
}

fn ollama(fields: OptionFields<'_>) -> OptionMap {
    const UNSUPPORTED: &str = "Ollama's OpenAI-compatible API does not support it";
    OptionMap {
        reasoning: Mapping::of(fields.reasoning, |reasoning| {
            effort_only(reasoning, "Ollama takes an effort level, not a budget")
        }),
        cache: Mapping::of(fields.cache, |cache| {
            passive_cache(cache, "Ollama reuses the loaded prompt", UNSUPPORTED)
        }),
        cache_mode: Mapping::no_cache_mode(fields.cache_mode),
        service_tier: refuse(fields.service_tier, UNSUPPORTED),
        verbosity: refuse(fields.verbosity, UNSUPPORTED),
        parallel_tool_calls: refuse(fields.parallel_tool_calls, UNSUPPORTED),
        top_p: send_opt(fields.top_p, "top_p"),
        seed: send_opt(fields.seed, "seed"),
        stop: stop_opt(fields.stop, None),
        cache_key: Mapping::unrouted(fields.cache_key),
    }
}

fn cohere(facts: &ModelFacts, model: &str, fields: OptionFields<'_>) -> OptionMap {
    const UNSUPPORTED: &str = "Cohere's Compatibility API does not support it";
    OptionMap {
        reasoning: Mapping::of(fields.reasoning, |reasoning| match reasoning {
            Reasoning::Off => send("reasoning_effort", "none"),
            Reasoning::Effort(Effort::High)
                if crate::providers::cohere::thinks(facts, model) == Some(false) =>
            {
                Mapping::unsupported("the model does not think")
            }
            Reasoning::Effort(Effort::High) => send("reasoning_effort", "high"),
            Reasoning::Effort(_) => {
                Mapping::unsupported("the Compatibility API takes only `none` and `high`")
            }
            Reasoning::Budget { .. } => {
                Mapping::unsupported("the Compatibility API takes no thinking budget")
            }
        }),
        cache: refuse(fields.cache, "the Compatibility API has no cache control"),
        cache_mode: Mapping::no_cache_mode(fields.cache_mode),
        service_tier: refuse(fields.service_tier, UNSUPPORTED),
        verbosity: refuse(fields.verbosity, UNSUPPORTED),
        parallel_tool_calls: refuse(fields.parallel_tool_calls, UNSUPPORTED),
        top_p: send_opt(fields.top_p, "top_p"),
        seed: send_opt(fields.seed, "seed"),
        stop: stop_opt(fields.stop, None),
        cache_key: Mapping::unrouted(fields.cache_key),
    }
}

fn perplexity(model: &str, fields: OptionFields<'_>) -> OptionMap {
    const UNSUPPORTED: &str = "Perplexity does not support it";
    let deep_research = model.starts_with("sonar-deep-research");
    OptionMap {
        reasoning: Mapping::of(fields.reasoning, |reasoning| match reasoning {
            Reasoning::Effort(effort @ (Effort::Low | Effort::Medium | Effort::High))
                if deep_research =>
            {
                reasoning_effort(effort)
            }
            Reasoning::Off | Reasoning::Effort(_) | Reasoning::Budget { .. } => {
                Mapping::unsupported(
                    "only `sonar-deep-research` takes a reasoning effort, `low` to `high`",
                )
            }
        }),
        cache: refuse(fields.cache, UNSUPPORTED),
        cache_mode: Mapping::no_cache_mode(fields.cache_mode),
        service_tier: refuse(fields.service_tier, UNSUPPORTED),
        verbosity: refuse(fields.verbosity, UNSUPPORTED),
        parallel_tool_calls: refuse(fields.parallel_tool_calls, UNSUPPORTED),
        top_p: send_opt(fields.top_p, "top_p"),
        seed: refuse(fields.seed, "unverified for perplexity"),
        stop: stop_opt(fields.stop, None),
        cache_key: Mapping::unrouted(fields.cache_key),
    }
}

fn minimax(model: &str, fields: OptionFields<'_>, endpoint: Endpoint) -> OptionMap {
    let unsupported = match endpoint {
        Endpoint::ChatCompletions => "MiniMax does not support it",
        Endpoint::Responses => "MiniMax's Responses API does not support it",
    };
    let family = minimax_family(model);
    OptionMap {
        reasoning: Mapping::of(fields.reasoning, |reasoning| match (reasoning, family) {
            (Reasoning::Off, MiniMaxFamily::M3) => match endpoint {
                Endpoint::ChatCompletions => send("thinking", json!({"type": "disabled"})),
                Endpoint::Responses => reasoning_object("none"),
            },
            (Reasoning::Off, MiniMaxFamily::M31Flash | MiniMaxFamily::Other) => {
                Mapping::unsupported("thinking cannot be disabled on this model")
            }
            (Reasoning::Effort(Effort::Minimal), _) => {
                Mapping::unsupported("MiniMax has no `minimal` effort level")
            }
            (Reasoning::Effort(effort), MiniMaxFamily::M31Flash) => match endpoint {
                Endpoint::ChatCompletions => Mapping::Send(json!({
                    "thinking": {"type": "adaptive"},
                    "reasoning_effort": effort.as_str(),
                })),
                Endpoint::Responses => reasoning_object(effort.as_str()),
            },
            (Reasoning::Effort(_), MiniMaxFamily::M3 | MiniMaxFamily::Other) => {
                Mapping::unsupported("this model takes no effort level")
            }
            (Reasoning::Budget { .. }, _) => Mapping::unsupported(unsupported),
        }),
        cache: Mapping::of(fields.cache, |cache| {
            passive_cache(
                cache,
                "MiniMax caches prompts passively",
                "MiniMax does not support it",
            )
        }),
        cache_mode: Mapping::no_cache_mode(fields.cache_mode),
        service_tier: match endpoint {
            Endpoint::ChatCompletions => refuse(fields.service_tier, unsupported),
            Endpoint::Responses => Mapping::of(fields.service_tier, |tier| match (tier, family) {
                (ServiceTier::Default, MiniMaxFamily::M31Flash) => {
                    Mapping::Omit("the standard tier is the only one")
                }
                (ServiceTier::Default, MiniMaxFamily::M3 | MiniMaxFamily::Other) => {
                    send("service_tier", "standard")
                }
                (ServiceTier::Priority, MiniMaxFamily::M3 | MiniMaxFamily::Other) => {
                    send("service_tier", "priority")
                }
                (ServiceTier::Priority, MiniMaxFamily::M31Flash)
                | (ServiceTier::Auto | ServiceTier::Flex, _) => {
                    Mapping::unsupported("MiniMax takes the standard and priority tiers only")
                }
            }),
        },
        verbosity: refuse(fields.verbosity, unsupported),
        parallel_tool_calls: refuse(
            fields.parallel_tool_calls,
            match endpoint {
                Endpoint::ChatCompletions => "unverified for minimax",
                Endpoint::Responses => "MiniMax ignores `parallel_tool_calls`",
            },
        ),
        top_p: match endpoint {
            Endpoint::ChatCompletions => send_opt(fields.top_p, "top_p"),
            Endpoint::Responses => refuse(fields.top_p, "MiniMax's Responses API ignores `top_p`"),
        },
        seed: endpoint.seed(fields.seed, |_| {
            Mapping::unsupported("unverified for minimax")
        }),
        stop: endpoint.stop(fields.stop, |stop| stop_list(stop, None)),
        cache_key: match endpoint {
            Endpoint::ChatCompletions => Mapping::unrouted(fields.cache_key),
            Endpoint::Responses => prompt_cache_key(fields.cache_key),
        },
    }
}

fn xiaomimimo(fields: OptionFields<'_>) -> OptionMap {
    const UNSUPPORTED: &str = "MiMo does not support it";
    let thinking_off = matches!(fields.reasoning, Some(Reasoning::Off));
    OptionMap {
        reasoning: Mapping::of(fields.reasoning, |reasoning| match reasoning {
            Reasoning::Off => send("thinking", json!({"type": "disabled"})),
            Reasoning::Effort(_) | Reasoning::Budget { .. } => {
                Mapping::unsupported("MiMo takes only thinking enabled or disabled")
            }
        }),
        cache: Mapping::of(fields.cache, |cache| {
            passive_cache(cache, "MiMo caches prompts implicitly", UNSUPPORTED)
        }),
        cache_mode: Mapping::no_cache_mode(fields.cache_mode),
        service_tier: refuse(fields.service_tier, UNSUPPORTED),
        verbosity: refuse(fields.verbosity, UNSUPPORTED),
        parallel_tool_calls: refuse(
            fields.parallel_tool_calls,
            "MiMo has no `parallel_tool_calls` parameter",
        ),
        top_p: Mapping::of(fields.top_p, |top_p| match thinking_off {
            true => send("top_p", top_p),
            false => Mapping::unsupported("MiMo fixes `top_p` at 0.95 while thinking"),
        }),
        seed: refuse(fields.seed, "MiMo has no `seed` parameter"),
        stop: stop_opt(fields.stop, Some(4)),
        cache_key: Mapping::unrouted(fields.cache_key),
    }
}

/// How the Responses wire answers `fields` for `request`, by dialect
/// (section 2.3 of `TYPED_OPTIONS.md`). Responses has no `seed` and no
/// `stop`.
pub(crate) fn responses_options(
    responses: &super::responses_api::wire::Responses,
    request: &CompletionRequest,
    fields: OptionFields<'_>,
) -> OptionMap {
    use super::responses_api::wire::ResponsesContract;
    use super::wire::{DOUBLEWORD, GROQ, MINIMAX, MOONSHOT, OPENAI, OPENROUTER};

    let model = effective_model(request, &responses.model);
    let facts = &responses.facts;
    let dialect = &responses.provider.dialect;
    let is = |other: &super::wire::Dialect| dialect.name == other.name;
    match dialect.quirks.responses.contract {
        ResponsesContract::Codex => codex(fields),
        ResponsesContract::Siwc => siwc(fields),
        ResponsesContract::Xai => xai(facts, model, fields, Endpoint::Responses),
        ResponsesContract::OpenAi if is(&OPENAI) => {
            openai(facts, model, fields, OpenAiRoute::Responses)
        }
        ResponsesContract::OpenAi if is(&OPENROUTER) => {
            openrouter(facts, model, fields, Endpoint::Responses)
        }
        ResponsesContract::OpenAi if is(&GROQ) => groq(facts, model, fields, Endpoint::Responses),
        ResponsesContract::OpenAi if is(&MINIMAX) => minimax(model, fields, Endpoint::Responses),
        ResponsesContract::OpenAi if is(&MOONSHOT) => moonshot(model, fields, Endpoint::Responses),
        ResponsesContract::OpenAi if is(&DOUBLEWORD) => doubleword_responses(facts, model, fields),
        ResponsesContract::OpenAi if is(&crate::providers::copilot::wire::DIALECT) => {
            copilot_responses(fields)
        }
        ResponsesContract::OpenAi => refuse_all(
            fields,
            "no Responses option mapping is known for this provider; send it through \
             `additional_params`",
        ),
    }
}

/// Doubleword's Responses route: the flex tier, which the call waits for
/// unless `additional_params` sets `background`, the realtime `priority`
/// tier, the effort levels the model's catalog row lists, and `top_p`. It
/// ignores the rest, and rejects `parallel_tool_calls: false`.
fn doubleword_responses(facts: &ModelFacts, model: &str, fields: OptionFields<'_>) -> OptionMap {
    const UNSUPPORTED: &str = "Doubleword's Responses route does not take it";
    OptionMap {
        reasoning: Mapping::of(fields.reasoning, |reasoning| {
            catalog_level(
                facts,
                super::wire::DOUBLEWORD.name,
                model,
                reasoning,
                "Doubleword takes an effort level, not a budget",
                Endpoint::Responses,
            )
        }),
        cache: refuse(fields.cache, UNSUPPORTED),
        cache_mode: Mapping::no_cache_mode(fields.cache_mode),
        service_tier: Mapping::of(fields.service_tier, |tier| match tier {
            ServiceTier::Flex => send("service_tier", "flex"),
            ServiceTier::Priority => send("service_tier", "priority"),
            ServiceTier::Auto | ServiceTier::Default => {
                Mapping::unsupported("Doubleword takes the flex and priority tiers only")
            }
        }),
        verbosity: refuse(fields.verbosity, UNSUPPORTED),
        parallel_tool_calls: refuse(fields.parallel_tool_calls, UNSUPPORTED),
        top_p: send_opt(fields.top_p, "top_p"),
        seed: refuse(fields.seed, UNSUPPORTED),
        stop: refuse_stop(fields.stop, UNSUPPORTED),
        cache_key: Mapping::unrouted(fields.cache_key),
    }
}

/// The ChatGPT (Codex) backend: no public reference; the cells follow the
/// Codex CLI's requests and the recorded echoes. An effort also asks for an
/// `auto` reasoning summary, since without one the backend streams no
/// reasoning text.
fn codex(fields: OptionFields<'_>) -> OptionMap {
    const UNSUPPORTED: &str = "the ChatGPT backend does not take it";
    OptionMap {
        reasoning: Mapping::of(fields.reasoning, |reasoning| match reasoning {
            Reasoning::Off => reasoning_object("none"),
            Reasoning::Effort(effort) => send(
                "reasoning",
                json!({"effort": effort.as_str(), "summary": "auto"}),
            ),
            Reasoning::Budget { .. } => {
                Mapping::unsupported("the ChatGPT backend takes an effort level, not a budget")
            }
        }),
        cache: Mapping::of(fields.cache, |cache| match cache {
            CacheRetention::Long => Mapping::Omit("the backend keeps prompts for 24 hours"),
            CacheRetention::None | CacheRetention::Short | CacheRetention::For(_) => {
                Mapping::unsupported("the ChatGPT backend keeps prompts for 24 hours")
            }
        }),
        cache_mode: Mapping::no_cache_mode(fields.cache_mode),
        service_tier: Mapping::of(fields.service_tier, |tier| match tier {
            ServiceTier::Flex => send("service_tier", "flex"),
            ServiceTier::Priority => send("service_tier", "priority"),
            ServiceTier::Auto | ServiceTier::Default => Mapping::unsupported(UNSUPPORTED),
        }),
        verbosity: Mapping::of(fields.verbosity, text_verbosity),
        parallel_tool_calls: Mapping::of(fields.parallel_tool_calls, send_parallel),
        top_p: refuse(fields.top_p, UNSUPPORTED),
        seed: refuse(fields.seed, UNSUPPORTED),
        stop: refuse_stop(fields.stop, UNSUPPORTED),
        cache_key: prompt_cache_key(fields.cache_key),
    }
}

fn siwc(fields: OptionFields<'_>) -> OptionMap {
    let mut options = refuse_all(fields, "not supported by the SIWC integration");
    options.reasoning = Mapping::of(fields.reasoning, |reasoning| match reasoning {
        Reasoning::Off => reasoning_object("none"),
        Reasoning::Effort(effort) => reasoning_object(effort.as_str()),
        Reasoning::Budget { .. } => {
            Mapping::unsupported("SIWC takes reasoning effort, not a budget")
        }
    });
    options.verbosity = Mapping::of(fields.verbosity, text_verbosity);
    options.parallel_tool_calls = Mapping::of(fields.parallel_tool_calls, send_parallel);
    options
}

/// Copilot's Responses route (`*codex*` models): no public reference; the
/// cells follow its recorded streams.
fn copilot_responses(fields: OptionFields<'_>) -> OptionMap {
    const UNVERIFIED: &str = "unverified for copilot";
    OptionMap {
        reasoning: Mapping::of(fields.reasoning, |reasoning| match reasoning {
            Reasoning::Effort(Effort::Minimal) => {
                Mapping::unsupported("Copilot's codex models have no `minimal` effort")
            }
            Reasoning::Effort(effort) => reasoning_object(effort.as_str()),
            Reasoning::Off => {
                Mapping::unsupported("Copilot's codex models cannot turn reasoning off")
            }
            Reasoning::Budget { .. } => {
                Mapping::unsupported("Copilot takes an effort level, not a budget")
            }
        }),
        cache: Mapping::of(fields.cache, |cache| match cache {
            CacheRetention::Long => Mapping::Omit("Copilot echoes a 24 hour retention"),
            CacheRetention::None | CacheRetention::Short | CacheRetention::For(_) => {
                Mapping::unsupported(UNVERIFIED)
            }
        }),
        cache_mode: Mapping::no_cache_mode(fields.cache_mode),
        service_tier: refuse(fields.service_tier, UNVERIFIED),
        verbosity: refuse(fields.verbosity, UNVERIFIED),
        parallel_tool_calls: Mapping::of(fields.parallel_tool_calls, send_parallel),
        top_p: send_opt(fields.top_p, "top_p"),
        seed: no_seed(fields.seed),
        stop: no_stop(fields.stop),
        cache_key: Mapping::unrouted(fields.cache_key),
    }
}

#[cfg(test)]
mod tests;
