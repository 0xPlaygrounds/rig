//! Portable generation options: provider-neutral knobs a request sets once
//! and every completion wire maps to its own JSON, or refuses. They hold only
//! what [`CompletionRequest`](super::CompletionRequest) has no field for, so
//! `temperature`, `max_tokens`, `tool_choice` and `output_schema` stay on the
//! request.
//!
//! ```
//! use rig_core::completion::{CacheRetention, CompletionRequest, Effort, GenerationOptions};
//!
//! let options = GenerationOptions::default()
//!     .reasoning(Effort::High)
//!     .cache(CacheRetention::Long);
//! let request = CompletionRequest::new("Plan the refactor.").options(options);
//! assert!(!request.options.is_default());
//! ```

use std::borrow::Cow;
use std::time::Duration;

use serde::{Deserialize, Serialize};

mod mapping;
mod merge;

pub(crate) use mapping::OptionName;
pub use mapping::{Mapping, OptionPolicy, SetOption};
pub use merge::{BaseInput, FinalBody, RawAt, Rewrite, check, param, request_params};
pub(crate) use merge::{CatalogRefusal, any_param, collect_refusals};

/// Declare the generation-option setters that `GenerationOptions`,
/// `CompletionRequest` and rig-agent's `AgentBuilder` share.
/// `__option_setters!(self => place)` writes each value to its field of the
/// `GenerationOptions` at `place`. The caller passes `self`, as a macro cannot
/// name its caller's. Not part of rig-core's stable public API.
#[doc(hidden)]
#[macro_export]
macro_rules! __option_setters {
    ($this:ident => $options:expr) => {
        /// Set the reasoning level or budget, keeping the other generation
        /// options.
        pub fn reasoning(
            mut $this,
            reasoning: impl Into<$crate::completion::Reasoning>,
        ) -> Self {
            $options.reasoning = Some(reasoning.into());
            $this
        }

        /// Set the cache retention, keeping the other generation options.
        pub fn cache(mut $this, cache: $crate::completion::CacheRetention) -> Self {
            $options.cache = Some(cache);
            $this
        }

        /// Set the service tier, keeping the other generation options.
        pub fn service_tier(mut $this, tier: $crate::completion::ServiceTier) -> Self {
            $options.service_tier = Some(tier);
            $this
        }

        /// Set the answer verbosity, keeping the other generation options.
        pub fn verbosity(mut $this, verbosity: $crate::completion::Verbosity) -> Self {
            $options.verbosity = Some(verbosity);
            $this
        }

        /// Set whether the model may call several tools in one turn, keeping
        /// the other generation options.
        pub fn parallel_tool_calls(mut $this, parallel: bool) -> Self {
            $options.parallel_tool_calls = Some(parallel);
            $this
        }

        /// Set the nucleus sampling probability mass, keeping the other
        /// generation options.
        pub fn top_p(mut $this, top_p: f64) -> Self {
            $options.top_p = Some(top_p);
            $this
        }

        /// Set the sampling seed, keeping the other generation options.
        pub fn seed(mut $this, seed: u64) -> Self {
            $options.seed = Some(seed);
            $this
        }

        /// Set what happens to an option the wire or model cannot honour,
        /// keeping the other generation options. Each model checks its calls at
        /// encode time, including after a route change. `Error` refuses the
        /// call before sending it. `Ignore` drops unsupported fields with a
        /// warning. Use `DynModel::check` to inspect all refusals before
        /// sending anything.
        pub fn on_unsupported(mut $this, policy: $crate::completion::OnUnsupported) -> Self {
            $options.on_unsupported = Some(policy);
            $this
        }
    };
}

/// Provider-neutral generation knobs for one request. An unset field leaves
/// the provider's default. A field the wire or model cannot honour is
/// reported through [`Self::unsupported_policy`], never silently dropped.
///
/// This is the reusable value: build it once and hand it to an agent
/// (`AgentBuilder::options`), overlay a run's on an agent's
/// ([`Self::overlay`]), or store it serialized with a request. For a single
/// request, `CompletionRequest`, `AgentBuilder` and `AgentBuilder<Running>` also have
/// a shortcut per field (`.seed(7)`) that writes that one field into their
/// options.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GenerationOptions {
    /// How much the model reasons before answering.
    pub reasoning: Option<Reasoning>,
    /// How long the provider keeps the prompt prefix cached.
    pub cache: Option<CacheRetention>,
    /// Whether the provider manages prompt cache breakpoints implicitly or
    /// only at explicit breakpoints.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_mode: Option<CacheMode>,
    /// The processing tier the request asks for.
    pub service_tier: Option<ServiceTier>,
    /// How long the answer should be.
    pub verbosity: Option<Verbosity>,
    /// Whether the model may call several tools in one turn.
    pub parallel_tool_calls: Option<bool>,
    /// Nucleus sampling probability mass.
    #[serde(deserialize_with = "crate::json_utils::floats")]
    pub top_p: Option<f64>,
    /// Sampling seed, for providers that offer best-effort determinism.
    pub seed: Option<u64>,
    /// Sequences that end generation. Empty means none.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub stop: Vec<String>,
    /// A key the provider routes prompt-cache lookups by, such as a
    /// conversation's id: requests with the same key reach the server that
    /// holds their prefix. A hint: providers that route without one send
    /// nothing for it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_key: Option<String>,
    /// What happens to an option the wire or model cannot honour. `None`
    /// leaves the policy unset, which acts as [`OnUnsupported::Error`]
    /// ([`Self::unsupported_policy`]); a set policy counts as setting an
    /// option.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub on_unsupported: Option<OnUnsupported>,
}

impl GenerationOptions {
    /// No option set and no policy set; the same as [`Self::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether every field holds its default: no option set, and no
    /// policy set. A request whose options are default is not checked
    /// against its model's catalog rules; setting any field, the policy
    /// included, turns the checks on.
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// The policy in effect: the one set, or [`OnUnsupported::Error`].
    pub fn unsupported_policy(&self) -> OnUnsupported {
        self.on_unsupported.unwrap_or_default()
    }

    crate::__option_setters!(self => self);

    /// Set the prompt-cache mode.
    pub fn cache_mode(mut self, mode: CacheMode) -> Self {
        self.cache_mode = Some(mode);
        self
    }

    /// Replace the stop sequences.
    pub fn stop<S: Into<String>>(mut self, stop: impl IntoIterator<Item = S>) -> Self {
        self.stop = stop.into_iter().map(Into::into).collect();
        self
    }

    /// Set the prompt-cache routing key.
    pub fn cache_key(mut self, key: impl Into<String>) -> Self {
        self.cache_key = Some(key.into());
        self
    }

    /// Each option set, in field order, without the policy. Destructures
    /// `self` with no `..`, so a new field fails to compile here first.
    pub(crate) fn iter(&self) -> impl DoubleEndedIterator<Item = SetOption<'_>> {
        let Self {
            reasoning,
            cache,
            cache_mode,
            service_tier,
            verbosity,
            parallel_tool_calls,
            top_p,
            seed,
            stop,
            cache_key,
            on_unsupported: _,
        } = self;
        [
            reasoning.as_ref().map(SetOption::Reasoning),
            cache.as_ref().map(SetOption::Cache),
            cache_mode.map(SetOption::CacheMode),
            service_tier.as_ref().map(SetOption::ServiceTier),
            verbosity.as_ref().map(SetOption::Verbosity),
            parallel_tool_calls.map(SetOption::ParallelToolCalls),
            top_p.map(SetOption::TopP),
            seed.map(SetOption::Seed),
            (!stop.is_empty()).then_some(SetOption::Stop(stop)),
            cache_key.as_deref().map(SetOption::CacheKey),
        ]
        .into_iter()
        .flatten()
    }

    /// `self` with every field `over` sets put on top: a `Some` option, a
    /// non-empty `stop` list, a set `on_unsupported` (so a run can restore
    /// `Error` over an agent's `Ignore`). Every other
    /// field keeps `self`'s value. An agent's options overlaid with a run's
    /// give the run's where it sets one.
    pub fn overlay(self, over: &GenerationOptions) -> GenerationOptions {
        GenerationOptions {
            reasoning: over.reasoning.or(self.reasoning),
            cache: over.cache.or(self.cache),
            cache_mode: over.cache_mode.or(self.cache_mode),
            service_tier: over.service_tier.or(self.service_tier),
            verbosity: over.verbosity.or(self.verbosity),
            parallel_tool_calls: over.parallel_tool_calls.or(self.parallel_tool_calls),
            top_p: over.top_p.or(self.top_p),
            seed: over.seed.or(self.seed),
            stop: if over.stop.is_empty() {
                self.stop
            } else {
                over.stop.clone()
            },
            cache_key: over.cache_key.clone().or(self.cache_key),
            on_unsupported: over.on_unsupported.or(self.on_unsupported),
        }
    }
}

/// How much the model reasons before answering.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Reasoning {
    /// No reasoning.
    Off,
    /// A portable effort level.
    Effort(Effort),
    /// An explicit reasoning-token budget.
    Budget {
        /// The most tokens the model may spend reasoning.
        tokens: u32,
    },
}

impl From<Effort> for Reasoning {
    fn from(effort: Effort) -> Self {
        Self::Effort(effort)
    }
}

/// A portable reasoning effort level, lowest first.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Effort {
    /// The least reasoning the model offers.
    Minimal,
    /// Low effort.
    Low,
    /// Medium effort.
    Medium,
    /// High effort.
    High,
    /// Extra-high effort.
    XHigh,
    /// The most reasoning the model offers.
    Max,
}

impl Effort {
    /// The level's lower-case wire word, as its serde name spells it:
    /// `"minimal"`, `"low"`, `"medium"`, `"high"`, `"xhigh"` or `"max"`.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
        }
    }

    /// The level `word` names by its serde name, the inverse of
    /// [`Self::as_str`].
    pub(crate) fn named(word: &str) -> Option<Self> {
        Self::deserialize(serde::de::value::StrDeserializer::<serde::de::value::Error>::new(word))
            .ok()
    }
}

/// How long the provider keeps the prompt prefix cached.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CacheRetention {
    /// Do not cache.
    None,
    /// The provider's short retention, typically minutes.
    Short,
    /// The provider's long retention, typically an hour or more.
    Long,
    /// Explicit retention duration (for providers that accept a custom TTL,
    /// such as OpenAI's `prompt_cache_options.ttl`).
    For(Duration),
}

impl CacheRetention {
    /// Maps an exact [`Self::For`] duration that equals a provider's `short` or
    /// `long` tier back to [`Self::Short`] or [`Self::Long`], leaving all other
    /// values unchanged.
    #[must_use]
    pub fn tiered(self, short: Option<Duration>, long: Duration) -> Self {
        match self {
            Self::For(d) if short == Some(d) => Self::Short,
            Self::For(d) if d == long => Self::Long,
            other => other,
        }
    }

    /// Formats a positive whole-second duration compactly (`"5m"`, `"1h"`, `"90s"`).
    pub(crate) fn format_ttl(duration: Duration) -> Result<String, &'static str> {
        if duration.is_zero() || duration.subsec_nanos() != 0 {
            return Err(
                "prompt cache retention duration must be a positive whole number of seconds",
            );
        }
        let secs = duration.as_secs();
        Ok(if secs.is_multiple_of(3600) {
            format!("{}h", secs / 3600)
        } else if secs.is_multiple_of(60) {
            format!("{}m", secs / 60)
        } else {
            format!("{secs}s")
        })
    }
}

/// Whether the provider manages prompt cache breakpoints automatically or
/// only at explicit breakpoints.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CacheMode {
    /// Automatic prefix caching (with optional TTL).
    Implicit,
    /// Cache only at explicit `prompt_cache_breakpoint` markers.
    Explicit,
}

impl CacheMode {
    /// Lower-case wire name for this cache mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Implicit => "implicit",
            Self::Explicit => "explicit",
        }
    }
}

/// The processing tier a request asks for.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ServiceTier {
    /// The provider chooses.
    Auto,
    /// The standard tier.
    Default,
    /// Cheaper, slower processing.
    Flex,
    /// Faster, dearer processing.
    Priority,
}

impl ServiceTier {
    /// Lower-case wire name for this service tier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Default => "default",
            Self::Flex => "flex",
            Self::Priority => "priority",
        }
    }
}

/// How long the answer should be.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Verbosity {
    /// Terse.
    Low,
    /// Balanced.
    Medium,
    /// Detailed.
    High,
}

impl Verbosity {
    /// The level's lower-case wire word: `"low"`, `"medium"` or `"high"`.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }
}

/// What happens to an option the wire or model cannot honour.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OnUnsupported {
    /// The request fails with [`UnsupportedOption`].
    #[default]
    Error,
    /// The option is skipped with a warning.
    Ignore,
}

/// An option the wire or model cannot honour. Carried by
/// [`ProviderError::UnsupportedOption`](crate::error::ProviderError::UnsupportedOption).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("`{option}` is not supported by {provider} model `{model}`: {reason}")]
pub struct UnsupportedOption {
    /// The [`GenerationOptions`] field name, such as `"reasoning"`, a
    /// provider option's `"<provider>.<section>.<field>"`, such as
    /// `"openrouter.*.provider"`, or the body key a model's catalog entry
    /// refuses, such as `"temperature"` or `"tools"`.
    pub option: Cow<'static, str>,
    /// The provider that refused it.
    pub provider: String,
    /// The model the request resolved to.
    pub model: String,
    /// Why it cannot be honoured.
    pub reason: String,
}

impl UnsupportedOption {
    /// The refusal of `option` by `provider` for `model`, because of `reason`.
    pub fn new(
        option: impl Into<Cow<'static, str>>,
        provider: impl Into<String>,
        model: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            option: option.into(),
            provider: provider.into(),
            model: model.into(),
            reason: reason.into(),
        }
    }
}

/// Why a dry run of a completion request failed: what
/// [`DynModel::check`](crate::DynModel::check) returns.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum CheckError {
    /// Every option the wire or model cannot honour, in the order the wire
    /// meets them. The request builds once they are removed.
    #[error("{}", unsupported_list(.0))]
    Unsupported(Vec<UnsupportedOption>),
    /// The request cannot be built for another reason, such as an empty
    /// history. Refusals met before it are not listed, since the build
    /// stopped there.
    #[error(transparent)]
    Invalid(crate::error::ProviderError),
}

/// The refusals, one per clause.
fn unsupported_list(refusals: &[UnsupportedOption]) -> String {
    refusals
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("; ")
}

#[cfg(test)]
mod tests;
