//! What a completion wire answers for each option: [`OptionFields`] is the
//! request's options as a wire reads them, and [`OptionMap`] holds one
//! [`Mapping`] per option. Neither has `..` or a default, so a new option
//! fails to compile in every wire until it answers for it.

use serde_json::Value;

use super::{CacheMode, CacheRetention, Effort, Reasoning, ServiceTier, Verbosity};
use crate::catalog::ModelSpec;
use crate::completion::{CompletionRequest, ReplayTarget};

/// Every option but the policy, borrowed, as a wire's
/// [`map_options`](crate::completion::ReplayTarget::map_options) reads it.
/// Not `#[non_exhaustive]`, so wires in companion crates destructure it
/// whole, which `#[non_exhaustive]` forbids for
/// [`GenerationOptions`](super::GenerationOptions).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OptionFields<'a> {
    /// How much the model reasons.
    pub reasoning: Option<&'a Reasoning>,
    /// How long the prompt prefix stays cached.
    pub cache: Option<&'a CacheRetention>,
    /// Whether the provider caches prefixes implicitly or only at explicit
    /// breakpoints.
    pub cache_mode: Option<CacheMode>,
    /// The processing tier.
    pub service_tier: Option<&'a ServiceTier>,
    /// How long the answer should be.
    pub verbosity: Option<&'a Verbosity>,
    /// Whether several tool calls may come in one turn.
    pub parallel_tool_calls: Option<bool>,
    /// Nucleus sampling probability mass.
    pub top_p: Option<f64>,
    /// Sampling seed.
    pub seed: Option<u64>,
    /// Stop sequences; empty means unset.
    pub stop: &'a [String],
    /// The key the provider routes prompt-cache lookups by.
    pub cache_key: Option<&'a str>,
}

impl OptionFields<'_> {
    /// Whether `option` is set. The request's `temperature` is not one of
    /// these fields, so it reads as unset.
    pub(crate) fn is_set(&self, option: OptionName) -> bool {
        match option {
            OptionName::Reasoning => self.reasoning.is_some(),
            OptionName::Cache => self.cache.is_some(),
            OptionName::CacheMode => self.cache_mode.is_some(),
            OptionName::ServiceTier => self.service_tier.is_some(),
            OptionName::Verbosity => self.verbosity.is_some(),
            OptionName::ParallelToolCalls => self.parallel_tool_calls.is_some(),
            OptionName::TopP => self.top_p.is_some(),
            OptionName::Seed => self.seed.is_some(),
            OptionName::Stop => !self.stop.is_empty(),
            OptionName::CacheKey => self.cache_key.is_some(),
            OptionName::Temperature => false,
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

/// What a wire does with one option.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub enum Mapping {
    /// The option is unset. For a set option this is an encode error.
    Nothing,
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
    /// `Nothing` for an unset option, otherwise what `map` answers for it.
    pub fn of<T>(value: Option<T>, map: impl FnOnce(T) -> Mapping) -> Mapping {
        value.map_or(Mapping::Nothing, map)
    }

    /// `Nothing` for an empty stop list, otherwise what `map` answers.
    pub fn of_stop(stop: &[String], map: impl FnOnce(&[String]) -> Mapping) -> Mapping {
        if stop.is_empty() {
            Mapping::Nothing
        } else {
            map(stop)
        }
    }

    /// Refuse a set option, or return [`Mapping::Nothing`] when unset.
    pub(crate) fn refuse<T>(value: Option<T>, reason: &str) -> Mapping {
        Self::of(value, |_| Self::unsupported(reason))
    }

    /// The refusal for `reason`. Answer it only for a set option, through
    /// [`Mapping::of`] or [`Mapping::of_stop`]: an unset option answers
    /// [`Mapping::Nothing`].
    pub fn unsupported(reason: impl Into<String>) -> Mapping {
        Mapping::Unsupported(reason.into())
    }

    /// The answer for [`cache_key`](super::GenerationOptions::cache_key) of
    /// a wire whose provider routes its prompt cache without a key:
    /// `Nothing` when unset, else honoured by sending nothing, as the key
    /// is only a routing hint.
    pub fn unrouted(cache_key: Option<&str>) -> Mapping {
        Mapping::of(cache_key, |_| {
            Mapping::Omit("the provider routes its prompt cache without a key")
        })
    }

    /// The answer for [`cache_mode`](super::GenerationOptions::cache_mode) of
    /// a wire whose provider has no explicit cache mode control.
    pub fn no_cache_mode(cache_mode: Option<CacheMode>) -> Mapping {
        Self::refuse(cache_mode, "this provider has no cache mode setting")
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

/// A dialect's [`map_options`](crate::completion::ReplayTarget::map_options)
/// on the wire `W`. Keep it in a `static`: two policies are equal only as
/// the same static, since a function's address does not identify it.
#[derive(Debug)]
pub struct OptionPolicy<W>(pub fn(&W, &CompletionRequest, OptionFields<'_>) -> OptionMap);

impl<W> PartialEq for OptionPolicy<W> {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

impl<W> Eq for OptionPolicy<W> {}

/// One [`Mapping`] per option, by field name. Not `#[non_exhaustive]` and no
/// `Default`, so a wire writes every field.
#[derive(Clone, Debug, PartialEq)]
pub struct OptionMap {
    /// [`GenerationOptions::reasoning`](super::GenerationOptions::reasoning).
    pub reasoning: Mapping,
    /// [`GenerationOptions::cache`](super::GenerationOptions::cache).
    pub cache: Mapping,
    /// [`GenerationOptions::cache_mode`](super::GenerationOptions::cache_mode).
    pub cache_mode: Mapping,
    /// [`GenerationOptions::service_tier`](super::GenerationOptions::service_tier).
    pub service_tier: Mapping,
    /// [`GenerationOptions::verbosity`](super::GenerationOptions::verbosity).
    pub verbosity: Mapping,
    /// [`GenerationOptions::parallel_tool_calls`](super::GenerationOptions::parallel_tool_calls).
    pub parallel_tool_calls: Mapping,
    /// [`GenerationOptions::top_p`](super::GenerationOptions::top_p).
    pub top_p: Mapping,
    /// [`GenerationOptions::seed`](super::GenerationOptions::seed).
    pub seed: Mapping,
    /// [`GenerationOptions::stop`](super::GenerationOptions::stop).
    pub stop: Mapping,
    /// [`GenerationOptions::cache_key`](super::GenerationOptions::cache_key).
    pub cache_key: Mapping,
}

impl OptionMap {
    /// This map, answering an effort as the model's entry on the target's
    /// own provider says: a level it lists is spelled by `spell`, and any
    /// other is refused. An entry that lists no levels changes nothing.
    pub(crate) fn with_listed_effort(
        mut self,
        target: &dyn ReplayTarget,
        fields: OptionFields<'_>,
        spell: impl FnOnce(&ModelSpec, Effort) -> Mapping,
    ) -> Self {
        let facts = target.facts();
        let spec = facts.and_then(|facts| facts.for_model(target.provider(), target.model()));
        if let Some(spec) = spec
            && let Some(reasoning @ Reasoning::Effort(effort)) = fields.reasoning
            && matches!(spec.reasoning.levels(), Some([_, ..]))
        {
            self.reasoning = (spec.reasoning.refusal(reasoning))
                .map_or_else(|| spell(spec, *effort), Mapping::unsupported);
        }
        self
    }

    /// Every option's name and answer, in field order.
    pub(super) fn into_slots(self) -> [(OptionName, Mapping); 10] {
        let OptionMap {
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
        } = self;
        [
            (OptionName::Reasoning, reasoning),
            (OptionName::Cache, cache),
            (OptionName::CacheMode, cache_mode),
            (OptionName::ServiceTier, service_tier),
            (OptionName::Verbosity, verbosity),
            (OptionName::ParallelToolCalls, parallel_tool_calls),
            (OptionName::TopP, top_p),
            (OptionName::Seed, seed),
            (OptionName::Stop, stop),
            (OptionName::CacheKey, cache_key),
        ]
    }
}
