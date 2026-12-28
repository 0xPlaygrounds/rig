//! What a completion wire answers for each option a request sets: a
//! [`Mapping`] for a [`SetOption`]. Wires match the enum with no catch-all
//! arm, so a new option fails to compile in every wire until it answers.

use serde_json::Value;

use super::{CacheMode, CacheRetention, Effort, Reasoning, ServiceTier, Verbosity};
use crate::catalog::ModelSpec;
use crate::completion::{CompletionRequest, ReplayTarget};

/// One option a request sets, as a wire's
/// [`map_option`](crate::completion::ReplayTarget::map_option) reads it.
/// Not `#[non_exhaustive]`, so wires in companion crates match it whole.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SetOption<'a> {
    /// How much the model reasons.
    Reasoning(&'a Reasoning),
    /// How long the prompt prefix stays cached.
    Cache(&'a CacheRetention),
    /// Whether the provider caches prefixes implicitly or only at explicit
    /// breakpoints.
    CacheMode(CacheMode),
    /// The processing tier.
    ServiceTier(&'a ServiceTier),
    /// How long the answer should be.
    Verbosity(&'a Verbosity),
    /// Whether several tool calls may come in one turn.
    ParallelToolCalls(bool),
    /// Nucleus sampling probability mass.
    TopP(f64),
    /// Sampling seed.
    Seed(u64),
    /// Stop sequences, never empty.
    Stop(&'a [String]),
    /// The key the provider routes prompt-cache lookups by.
    CacheKey(&'a str),
}

impl SetOption<'_> {
    /// The option's name, without its value.
    pub(crate) fn name(self) -> OptionName {
        match self {
            Self::Reasoning(_) => OptionName::Reasoning,
            Self::Cache(_) => OptionName::Cache,
            Self::CacheMode(_) => OptionName::CacheMode,
            Self::ServiceTier(_) => OptionName::ServiceTier,
            Self::Verbosity(_) => OptionName::Verbosity,
            Self::ParallelToolCalls(_) => OptionName::ParallelToolCalls,
            Self::TopP(_) => OptionName::TopP,
            Self::Seed(_) => OptionName::Seed,
            Self::Stop(_) => OptionName::Stop,
            Self::CacheKey(_) => OptionName::CacheKey,
        }
    }
}

/// A generation option, or the request's `temperature`, which the catalog
/// also refuses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OptionName {
    Reasoning,
    Cache,
    CacheMode,
    ServiceTier,
    Verbosity,
    ParallelToolCalls,
    TopP,
    Seed,
    Stop,
    CacheKey,
    Temperature,
}

impl OptionName {
    /// The field name errors and logs give the option.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Reasoning => "reasoning",
            Self::Cache => "cache",
            Self::CacheMode => "cache_mode",
            Self::ServiceTier => "service_tier",
            Self::Verbosity => "verbosity",
            Self::ParallelToolCalls => "parallel_tool_calls",
            Self::TopP => "top_p",
            Self::Seed => "seed",
            Self::Stop => "stop",
            Self::CacheKey => "cache_key",
            Self::Temperature => "temperature",
        }
    }

    /// Unset the option on `request`.
    pub(crate) fn clear(self, request: &mut CompletionRequest) {
        let options = &mut request.options;
        match self {
            Self::Reasoning => options.reasoning = None,
            Self::Cache => options.cache = None,
            Self::CacheMode => options.cache_mode = None,
            Self::ServiceTier => options.service_tier = None,
            Self::Verbosity => options.verbosity = None,
            Self::ParallelToolCalls => options.parallel_tool_calls = None,
            Self::TopP => options.top_p = None,
            Self::Seed => options.seed = None,
            Self::Stop => options.stop.clear(),
            Self::CacheKey => options.cache_key = None,
            Self::Temperature => request.temperature = None,
        }
    }
}

/// What a wire does with one set option.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub enum Mapping {
    /// Deep-merge this JSON object into the body, above the wire's own
    /// encoding of the request and below `additional_params`.
    Send(Value),
    /// Honour the option by sending nothing: the provider default already
    /// does what was asked. Logged at `debug` with the reason.
    Omit(&'static str),
    /// Honour the option through markers the wire's base builder writes
    /// inside the body's arrays. Valid for `cache` only.
    Place,
    /// The wire or model cannot honour it: an error under
    /// [`OnUnsupported::Error`](super::OnUnsupported::Error), a warning
    /// under [`OnUnsupported::Ignore`](super::OnUnsupported::Ignore).
    Unsupported(String),
}

impl Mapping {
    /// The refusal for `reason`.
    pub fn unsupported(reason: impl Into<String>) -> Mapping {
        Mapping::Unsupported(reason.into())
    }

    /// The answer for [`cache_key`](super::GenerationOptions::cache_key) of
    /// a wire whose provider routes its prompt cache without a key: honoured
    /// by sending nothing, as the key is only a routing hint.
    pub fn unrouted() -> Mapping {
        Mapping::Omit("the provider routes its prompt cache without a key")
    }

    /// The answer for [`cache_mode`](super::GenerationOptions::cache_mode) of
    /// a wire whose provider has no explicit cache mode control.
    pub fn no_cache_mode() -> Mapping {
        Self::unsupported("this provider has no cache mode setting")
    }

    /// The answer for an effort on a model whose entry on `target`'s own
    /// provider lists levels: one it lists is spelled by `spell`, and any
    /// other is refused. `None` for any other option or model.
    pub(crate) fn listed_effort(
        target: &dyn ReplayTarget,
        option: SetOption<'_>,
        spell: impl FnOnce(&ModelSpec, Effort) -> Mapping,
    ) -> Option<Mapping> {
        let SetOption::Reasoning(reasoning @ Reasoning::Effort(effort)) = option else {
            return None;
        };
        let spec = (target.facts()?).for_model(target.provider(), target.model())?;
        matches!(spec.reasoning.levels(), Some([_, ..])).then(|| {
            (spec.reasoning.refusal(reasoning))
                .map_or_else(|| spell(spec, *effort), Mapping::unsupported)
        })
    }

    /// The answer for `reasoning` on a model that does not reason: `Off`
    /// is honoured by sending nothing, and anything else is refused.
    pub fn does_not_reason(reasoning: &Reasoning) -> Mapping {
        match reasoning {
            Reasoning::Off => Mapping::Omit("the model does not reason"),
            _ => Mapping::unsupported("the model does not reason"),
        }
    }
}

/// A dialect's [`map_option`](crate::completion::ReplayTarget::map_option)
/// on the wire `W`. Keep it in a `static`: two policies are equal only as
/// the same static, since a function's address does not identify it.
#[derive(Debug)]
pub struct OptionPolicy<W>(pub fn(&W, &CompletionRequest, SetOption<'_>) -> Mapping);

impl<W> PartialEq for OptionPolicy<W> {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

impl<W> Eq for OptionPolicy<W> {}
