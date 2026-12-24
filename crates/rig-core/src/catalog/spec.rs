//! What the catalog knows about one model, and the checks it makes against
//! [`GenerationOptions`].

use std::ops::RangeInclusive;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::completion::options::{CatalogRefusal, OptionName};
use crate::completion::{
    CacheRetention, CompletionRequest, Cost, Effort, GenerationOptions, Reasoning,
    UnsupportedOption, Usage,
};
use crate::providers::registry::{Format, ProviderId};

use super::details::{ModelDetails, Rates};

/// One model's facts: limits, input modalities, the reasoning and caching it
/// takes, and its prices. [`Catalog`](super::Catalog) builds one per row of
/// its data; [`ModelSpec::new`] and the `with_*` setters build one in code,
/// for a model the catalog does not list, and
/// [`Catalog::insert`](super::Catalog::insert) adds it.
///
/// It serializes field by field and reads back the same. For the override
/// file's row shape, use [`Self::to_row_json`].
///
/// ```
/// use rig_core::catalog::{Catalog, ModelSpec, Pricing};
/// use rig_core::providers::registry::ProviderId;
///
/// let ollama = ProviderId::catalog("ollama").ok_or("a known vendor")?;
/// let mut catalog = Catalog::builtin().clone();
/// catalog.insert(
///     ModelSpec::new(ollama, "qwen3:4b")
///         .with_context_window(32_768)
///         .with_tools(true)
///         .with_pricing(Pricing::new(0.0, 0.0)),
/// );
/// let qwen = catalog.get(ollama, "qwen3:4b").ok_or("inserted")?.spec;
/// assert_eq!(qwen.context_window, Some(32_768));
/// # Ok::<(), &str>(())
/// ```
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelSpec {
    /// The provider's own model id.
    pub id: String,
    /// The provider serving the model under [`Self::id`], in the protocol
    /// family the model is reached by: its vendor's own
    /// ([`ProviderId::catalog`]) unless the catalog row names another
    /// under `rig.format`. [`Self::format`] reads it.
    pub provider: ProviderId,
    /// A human-readable name.
    pub display_name: String,
    /// The most tokens the model reads and writes in one request, if known.
    pub context_window: Option<u32>,
    /// The most tokens the model reads in one request, when the provider
    /// caps input below [`Self::context_window`]. [`Self::input_limit`]
    /// reads both.
    #[serde(default)]
    pub max_input_tokens: Option<u32>,
    /// The most tokens the model writes in one reply, if known.
    pub max_output_tokens: Option<u32>,
    /// What the model reads.
    pub input: Modalities,
    /// The reasoning the model takes.
    pub reasoning: ReasoningSupport,
    /// The cache retentions the model honours.
    pub caching: CacheSupport,
    /// Whether the model calls tools.
    pub tools: bool,
    /// Whether the model constrains its output to a JSON schema.
    pub structured_output: bool,
    /// Prices in USD per million tokens, if known.
    pub pricing: Option<Pricing>,
    /// Whether the provider has deprecated the model.
    pub deprecated: bool,
    /// When the model takes sampling parameters (`temperature`, `top_p`,
    /// `top_logprobs`, `logprobs`), or `None` when unknown.
    pub sampling: Option<Sampling>,
    /// Wire facts the encoders read that no portable field holds.
    pub compat: Compat,
    /// What the catalog records about the model that rig does not act on.
    #[serde(default)]
    pub details: ModelDetails,
}

/// What a model reads.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Modalities {
    /// Text.
    pub text: bool,
    /// Images.
    pub image: bool,
    /// Audio.
    pub audio: bool,
    /// Video.
    pub video: bool,
    /// PDF documents.
    pub pdf: bool,
}

/// The reasoning a model takes, in one of three states: it does not reason,
/// it reasons but the catalog does not say which controls it takes, or it
/// reasons and takes exactly the listed controls.
///
/// A catalog row that marks a model as reasoning but lists no reasoning
/// options (most of them gateway rows on HuggingFace, OpenRouter, Venice and
/// Bedrock) is [`Self::Unknown`], which refuses nothing, as an empty
/// [`CacheSupport`] does. Only a row whose hand-reviewed `rig` facts say
/// `"reasoning_control": "none"` (a model whose API rejects every reasoning
/// control) is [`Self::Listed`] with nothing listed.
///
/// ```
/// use rig_core::catalog::ReasoningSupport;
/// use rig_core::completion::{Effort, Reasoning};
///
/// let unknown = ReasoningSupport::Unknown { default: None };
/// assert!(unknown.supported() && unknown.levels().is_none());
/// assert_eq!(unknown.refusal(&Reasoning::Effort(Effort::High)), None);
///
/// let listed = ReasoningSupport::Listed {
///     levels: vec![Effort::Low, Effort::High],
///     budget: None,
///     can_disable: false,
///     default: Some(Effort::High),
/// };
/// assert!(listed.refusal(&Reasoning::Off).is_some());
/// assert_eq!(listed.refusal(&Reasoning::Effort(Effort::Low)), None);
/// ```
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningSupport {
    /// The model does not reason.
    #[default]
    None,
    /// The model reasons; the catalog does not say which controls it takes.
    /// Nothing is refused.
    Unknown {
        /// The effort it uses when a request names none, if documented.
        default: Option<Effort>,
    },
    /// The model reasons and takes exactly these controls.
    Listed {
        /// The effort levels it takes, empty when it takes none.
        levels: Vec<Effort>,
        /// The reasoning-token budgets it takes, if it takes one.
        budget: Option<RangeInclusive<u32>>,
        /// Whether a request can turn its reasoning off.
        can_disable: bool,
        /// The effort it uses when a request names none, if documented.
        default: Option<Effort>,
    },
}

/// The cache retentions a model honours.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheSupport {
    /// The [`CacheRetention`] values the model honours. Empty when the
    /// catalog does not know, in which case nothing is refused.
    pub retention: Vec<CacheRetention>,
}

/// Audio token prices in USD per million tokens.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AudioPricing {
    /// Uncached audio input tokens.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input: Option<f64>,
    /// Cached audio input tokens.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_read: Option<f64>,
    /// Audio output tokens.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<f64>,
}

impl AudioPricing {
    /// Empty audio prices (every component unknown).
    pub fn new() -> Self {
        Self::default()
    }

    /// These audio prices with `price` for uncached audio input tokens.
    pub fn with_input(mut self, price: f64) -> Self {
        self.input = Some(price);
        self
    }

    /// These audio prices with `price` for cached audio input tokens.
    pub fn with_cache_read(mut self, price: f64) -> Self {
        self.cache_read = Some(price);
        self
    }

    /// These audio prices with `price` for audio output tokens.
    pub fn with_output(mut self, price: f64) -> Self {
        self.output = Some(price);
        self
    }

    /// Whether none of the audio token prices are listed.
    pub fn is_empty(&self) -> bool {
        self.input.is_none() && self.cache_read.is_none() && self.output.is_none()
    }

    fn from_rates(rates: Rates) -> Self {
        Self {
            input: rates.input_audio,
            cache_read: rates.cache_read_audio,
            output: rates.output_audio,
        }
    }
}

/// Audio token counts priced by [`Pricing::audio_cost`].
///
/// Providers that bundle audio tokens inside `Usage::input_tokens` (such as
/// OpenAI Realtime) must exclude those audio tokens from the text [`Usage`]
/// passed to [`Pricing::cost`] before adding [`Pricing::audio_cost`] to avoid
/// double-counting.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AudioUsage {
    /// Uncached audio input tokens.
    pub input_tokens: u64,
    /// Cached audio input tokens.
    pub cached_input_tokens: u64,
    /// Audio output tokens.
    pub output_tokens: u64,
}

impl AudioUsage {
    /// Zero audio tokens.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set uncached audio input tokens.
    pub fn input_tokens(mut self, tokens: u64) -> Self {
        self.input_tokens = tokens;
        self
    }

    /// Set cached audio input tokens.
    pub fn cached_input_tokens(mut self, tokens: u64) -> Self {
        self.cached_input_tokens = tokens;
        self
    }

    /// Set audio output tokens.
    pub fn output_tokens(mut self, tokens: u64) -> Self {
        self.output_tokens = tokens;
        self
    }
}

/// One additional long-context threshold bracket in [`LongContext`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContextBracket {
    /// Input token count strictly above which [`Self::rates`] apply.
    pub threshold: u64,
    /// Per-million-token replacement rates above [`Self::threshold`].
    pub rates: Rates,
}

/// Long-context prices that apply once a request's input tokens exceed
/// [`Self::threshold`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LongContext {
    /// Input token count strictly above which [`Self::rates`] apply.
    pub threshold: u64,
    /// Per-million-token replacement rates above [`Self::threshold`].
    pub rates: Rates,
    /// Higher context brackets, when a model defines more than one threshold.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub additional: Vec<ContextBracket>,
}

impl LongContext {
    /// A single-threshold long-context schedule (`input_tokens > threshold`).
    pub fn new(threshold: u64, rates: Rates) -> Self {
        Self {
            threshold,
            rates,
            additional: Vec::new(),
        }
    }

    /// Add another threshold bracket to this schedule.
    pub fn with_bracket(mut self, threshold: u64, rates: Rates) -> Self {
        self.additional.push(ContextBracket { threshold, rates });
        self
    }

    /// The replacement rates that apply to a request of `input_tokens`, or
    /// `None` when `input_tokens` stays at or below every threshold.
    pub fn rates_for(&self, input_tokens: u64) -> Option<Rates> {
        self.brackets()
            .filter(|bracket| input_tokens > bracket.threshold)
            .max_by_key(|bracket| bracket.threshold)
            .map(|bracket| bracket.rates)
    }

    pub(super) fn brackets(&self) -> impl Iterator<Item = ContextBracket> {
        std::iter::once(ContextBracket {
            threshold: self.threshold,
            rates: self.rates,
        })
        .chain(self.additional.iter().copied())
    }
}

/// How a [`TierPricing`] entry prices a provider service tier.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TierRate {
    /// Multiply every applicable token rate by this finite non-negative factor
    /// (`0.0` is valid and yields a zero charge).
    Factor(f64),
    /// Replace token rates with explicit per-million-token prices.
    Rates(Rates),
}

/// Pricing for one provider service tier (such as `"priority"` or `"flex"`).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TierPricing {
    /// The provider's served tier name (such as `"priority"`, `"flex"`, or `"fast"`).
    pub tier: String,
    /// How this tier adjusts the base rates.
    pub rate: TierRate,
    /// Optional long-context schedule specific to this tier when [`Self::rate`]
    /// is [`TierRate::Rates`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub long_context: Option<LongContext>,
}

impl TierPricing {
    /// A tier whose token rates are `factor` times the base (or long-context) rates.
    pub fn factor(tier: impl Into<String>, factor: f64) -> Self {
        Self {
            tier: tier.into(),
            rate: TierRate::Factor(factor),
            long_context: None,
        }
    }

    /// A tier with explicit per-million-token replacement rates.
    pub fn rates(tier: impl Into<String>, rates: Rates) -> Self {
        Self {
            tier: tier.into(),
            rate: TierRate::Rates(rates),
            long_context: None,
        }
    }

    /// Attach a tier-specific long-context schedule.
    pub fn with_long_context(mut self, long_context: LongContext) -> Self {
        self.long_context = Some(long_context);
        self
    }

    fn rate_for(&self, input: u64, long_base: bool) -> TierRate {
        let TierRate::Rates(rates) = self.rate else {
            return self.rate;
        };
        TierRate::Rates(match &self.long_context {
            Some(schedule) => schedule.rates_for(input).unwrap_or(rates),
            // An unpriced tier still shadows standard fallback and later duplicates.
            None if long_base => Rates::default(),
            None => rates,
        })
    }
}

/// Which operation's billing rules apply when pricing token usage.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BilledOperation {
    /// Standard completion: bills input, cache, and output (when
    /// [`Pricing::bills_output`] is `true`).
    #[default]
    Completion,
    /// Decisions (`POST .../decisions`): bills input and cache tokens only;
    /// output tokens are never billed even when reported in [`Usage`].
    Decisions,
}

fn default_true() -> bool {
    true
}

fn is_true(value: &bool) -> bool {
    *value
}

fn valid_rate(rate: f64) -> bool {
    rate.is_finite() && rate >= 0.0
}

fn is_standard_tier(tier: &str) -> bool {
    tier.eq_ignore_ascii_case("default")
        || tier.eq_ignore_ascii_case("standard")
        || tier.eq_ignore_ascii_case("auto")
}

fn price_tokens_usd(tokens: u64, per_million: f64) -> Option<f64> {
    if !valid_rate(per_million) {
        return None;
    }
    if tokens == 0 {
        return Some(0.0);
    }
    // Multiply before dividing so normal token counts stay bit-identical to
    // the recorded effect corpus, falling back to divide-first only if the
    // intermediate product would overflow f64.
    let product = tokens as f64 * per_million;
    let usd = if product.is_finite() {
        product / 1_000_000.0
    } else {
        (tokens as f64 / 1_000_000.0) * per_million
    };
    valid_rate(usd).then_some(usd)
}

/// Prices in USD per million tokens, plus optional audio token prices,
/// service-tier schedules, long-context brackets, and per-minute session
/// pricing.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pricing {
    /// Uncached input, in USD per million tokens. Only valid when
    /// [`Self::has_token_rates`] is `true`.
    pub input: f64,
    /// Output, reasoning included, in USD per million tokens. Only valid when
    /// [`Self::has_token_rates`] is `true`.
    pub output: f64,
    /// Input read from the cache, or `None` when unknown.
    pub cache_read: Option<f64>,
    /// Input written to the cache, or `None` when unknown.
    pub cache_write: Option<f64>,
    /// Audio token prices, when the model bills audio separately.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<AudioPricing>,
    /// Per-service-tier price schedules (such as `"priority"` or `"flex"`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tiers: Vec<TierPricing>,
    /// Long-context prices that apply once a request's input exceeds a
    /// token threshold.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub long_context: Option<LongContext>,
    /// Active session price in USD per minute, for live voice models billed
    /// by active duration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_per_minute: Option<f64>,
    /// Whether output tokens are billed (`true` by default; `false` for
    /// Decisions-only pricing).
    #[serde(default = "default_true")]
    pub bills_output: bool,
    /// Whether [`Self::input`] holds a listed text input token rate (`false`
    /// for duration-only, audio-only, or mode-only pricing entries).
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    token_rates_listed: bool,
    /// Whether [`Self::output`] holds a listed text output token rate.
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    output_rate_listed: bool,
}

impl Pricing {
    /// Prices for uncached input and for output, with no cache prices.
    pub fn new(input: f64, output: f64) -> Self {
        Self {
            input,
            output,
            cache_read: None,
            cache_write: None,
            audio: None,
            tiers: Vec::new(),
            long_context: None,
            session_per_minute: None,
            bills_output: true,
            token_rates_listed: true,
            output_rate_listed: true,
        }
    }

    /// Pricing for a live voice model billed only by active session minutes
    /// (with no listed text token rates, so [`Self::cost`] returns `None`).
    pub fn session(per_minute: f64) -> Self {
        Self {
            session_per_minute: Some(per_minute),
            ..Self::without_token_rates()
        }
    }

    /// Pricing for a model with listed audio token rates and no text token
    /// rates (so [`Self::cost`] returns `None`).
    pub fn audio_only(audio: AudioPricing) -> Self {
        Self {
            audio: (!audio.is_empty()).then_some(audio),
            ..Self::without_token_rates()
        }
    }

    /// Pricing with no text token rates listed, for audio-only, mode-only, or
    /// duration-only catalog rows.
    pub(super) fn without_token_rates() -> Self {
        Self {
            token_rates_listed: false,
            output_rate_listed: false,
            ..Self::new(0.0, 0.0)
        }
    }

    /// Whether [`Self::input`] and [`Self::output`] hold listed text token
    /// rates. `false` for session-only, audio-only, or sparse-bracket entries.
    pub fn has_token_rates(&self) -> bool {
        self.token_rates_listed && self.output_rate_listed
    }

    /// These prices with `price` for input read from the cache.
    pub fn with_cache_read(mut self, price: f64) -> Self {
        self.cache_read = Some(price);
        self
    }

    /// These prices with `price` for input written to the cache.
    pub fn with_cache_write(mut self, price: f64) -> Self {
        self.cache_write = Some(price);
        self
    }

    /// These prices with separate audio token prices.
    pub fn with_audio(mut self, audio: AudioPricing) -> Self {
        self.audio = (!audio.is_empty()).then_some(audio);
        self
    }

    /// These prices with an additional service-tier schedule.
    pub fn with_tier(mut self, tier: TierPricing) -> Self {
        self.tiers.push(tier);
        self
    }

    /// These prices with `tiers` as its service-tier schedules.
    pub fn with_tiers(mut self, tiers: impl IntoIterator<Item = TierPricing>) -> Self {
        self.tiers = tiers.into_iter().collect();
        self
    }

    /// These prices with a long-context schedule.
    pub fn with_long_context(mut self, long_context: LongContext) -> Self {
        self.long_context = Some(long_context);
        self
    }

    /// These prices with a per-active-minute session rate in USD.
    pub fn with_session_per_minute(mut self, per_minute: f64) -> Self {
        self.session_per_minute = Some(per_minute);
        self
    }

    /// Set whether output tokens are billed (default `true`).
    pub fn with_bills_output(mut self, bills_output: bool) -> Self {
        self.bills_output = bills_output;
        self
    }

    /// Apply replacement `rates` on top of these prices and clear
    /// [`Self::long_context`] so the result is flat for that bracket.
    ///
    /// Missing fields in `rates` are never inherited from the base rates: if
    /// `rates.input` or `rates.output` is absent, that component is marked
    /// unlisted so [`Self::cost`] and [`Self::cost_for`] stay consistent with
    /// direct bracket evaluation.
    pub fn at(&self, rates: Rates) -> Self {
        let mut next = self.clone();
        next.input = rates.input.unwrap_or(0.0);
        next.output = rates.output.unwrap_or(0.0);
        next.token_rates_listed = rates.input.is_some();
        next.output_rate_listed = rates.output.is_some();
        next.cache_read = rates.cache_read;
        next.cache_write = rates.cache_write;
        let audio = AudioPricing::from_rates(rates);
        next.audio = (!audio.is_empty()).then_some(audio);
        next.long_context = None;
        next
    }

    /// The flat prices that apply to a request of `input_tokens`, applying
    /// [`Self::long_context`] and each [`TierPricing::long_context`] so that
    /// [`Self::cost_for`] on the returned value agrees with calling
    /// [`Self::cost_for`] directly on `self`.
    pub fn for_input_tokens(&self, input_tokens: u64) -> Self {
        let bracket = self.bracket(input_tokens);
        let mut flat = bracket.map_or_else(|| self.clone(), |rates| self.at(rates));
        flat.long_context = None;
        for entry in &mut flat.tiers {
            entry.rate = entry.rate_for(input_tokens, bracket.is_some());
            entry.long_context = None;
        }
        flat
    }

    /// What `usage` costs at these prices for a standard-tier completion
    /// (applying [`Self::long_context`] when `usage.input_tokens` exceeds its
    /// threshold), or `None` when token rates are unlisted, cache counters
    /// exceed `usage.input_tokens`, or required token counts are absent.
    ///
    /// Uncached input is `input_tokens - cached_input_tokens - cache_creation_input_tokens`.
    /// A cache part with tokens but no listed price is `None`, and the cost is
    /// then not [complete](Cost::is_complete): its `total` leaves that part
    /// out. Every cache write here is charged at one price; a decoder whose
    /// provider splits writes by lifetime prices them itself. These are API
    /// list-price estimates, not subscription charges or verified invoices,
    /// including for custom endpoints.
    pub fn cost(&self, usage: &Usage) -> Option<Cost> {
        self.cost_for(usage, BilledOperation::Completion, None)
    }

    /// What `usage` costs for `operation` at `served_tier`, applying
    /// [`Self::long_context`] and [`Self::tiers`].
    ///
    /// - [`BilledOperation::Decisions`] (or [`Self::bills_output`] == `false`)
    ///   bills input and cache tokens only; output tokens cost `0.0` and
    ///   `usage.output_tokens` is not required.
    /// - `served_tier` should carry the wire tier returned by the provider
    ///   (for example OpenAI's `service_tier` such as `"priority"` or `"flex"`,
    ///   or Anthropic's `speed` such as `"fast"`). `None` or `"default"` /
    ///   `"standard"` / `"auto"` uses the base (or long-context) schedule
    ///   unless a matching tier entry is explicitly listed. Any other tier
    ///   name not listed in [`Self::tiers`] returns `None`.
    /// - When a request exceeds [`Self::long_context`] and `served_tier`
    ///   matches an explicit [`TierRate::Rates`] entry without its own
    ///   [`TierPricing::long_context`], returns `None` rather than guessing
    ///   the unlisted combined tier + long-context rate.
    /// - Returns `None` when required token rates are not listed (for example
    ///   on a session-only live model) or when cache counters exceed
    ///   `usage.input_tokens`.
    pub fn cost_for(
        &self,
        usage: &Usage,
        operation: BilledOperation,
        served_tier: Option<&str>,
    ) -> Option<Cost> {
        let bills_output = self.bills_output && matches!(operation, BilledOperation::Completion);
        self.price_tokens(usage, served_tier, bills_output, |_, rate| {
            component(usage.cache_creation_input_tokens.unwrap_or(0), rate)
        })
    }

    /// What audio token `usage` costs at standard-tier audio rates (applying
    /// [`Self::long_context`] when audio input exceeds its threshold), or
    /// `None` when audio prices are unlisted or any non-zero audio token
    /// component has no listed rate.
    ///
    /// For mixed text-and-audio requests whose total prompt token count
    /// crosses [`Self::long_context`], flatten first with
    /// [`Self::for_input_tokens`] using the combined prompt input count and
    /// exclude audio tokens from the text [`Usage`] passed to [`Self::cost`].
    pub fn audio_cost(&self, usage: &AudioUsage) -> Option<Cost> {
        self.audio_cost_for(usage, None)
    }

    /// What audio token `usage` costs at `served_tier`, applying
    /// [`Self::long_context`] and [`Self::tiers`], or `None` when audio prices
    /// are unlisted, the tier is unknown, or any non-zero audio token
    /// component has no listed rate.
    ///
    /// Uses the audio input tokens in `usage` to select a long-context bracket;
    /// for mixed text-and-audio prompts, flatten first with
    /// [`Self::for_input_tokens`] using the request's total input tokens.
    pub fn audio_cost_for(&self, usage: &AudioUsage, served_tier: Option<&str>) -> Option<Cost> {
        let total_input = usage.input_tokens.saturating_add(usage.cached_input_tokens);
        let (rates, factor) = self.resolve_rates(total_input, served_tier)?;
        let audio = AudioPricing::from_rates(rates);
        if audio.is_empty() {
            return None;
        }
        let part = |tokens, rate| component(tokens, scaled(rate, factor));
        let input_usd = part(usage.input_tokens, audio.input)?;
        let cache_read_usd = part(usage.cached_input_tokens, audio.cache_read)?;
        let output_usd = part(usage.output_tokens, audio.output)?;
        let cost = Cost::from_parts(input_usd, output_usd, cache_read_usd, 0.0);
        valid_rate(cost.total).then_some(cost)
    }

    /// What `active` session duration costs at [`Self::session_per_minute`],
    /// billed linearly per second, or `None` when no session price is listed
    /// or the computed charge overflows.
    pub fn session_cost(&self, active: std::time::Duration) -> Option<f64> {
        let per_minute = self.session_per_minute.filter(|rate| valid_rate(*rate))?;
        let total = (active.as_secs_f64() / 60.0) * per_minute;
        valid_rate(total).then_some(total)
    }

    /// Price the counters with a separately calculated cache-write cost in
    /// USD. `None` (or a negative / non-finite write cost) leaves the write
    /// part unknown and the total incomplete.
    #[cfg(test)]
    pub(crate) fn cost_with_cache_write(
        &self,
        usage: &Usage,
        write_cost: Option<f64>,
    ) -> Option<Cost> {
        self.cost_with_resolved_write(usage, |_, _| write_cost)
    }

    /// Resolve standard-tier (or long-context) token rates once, compute a
    /// provider-specific cache-write cost from those exact resolved rates, and
    /// price the usage through the same path as [`Self::cost`].
    pub(crate) fn cost_with_resolved_write(
        &self,
        usage: &Usage,
        compute_write: impl FnOnce(f64, Option<f64>) -> Option<f64>,
    ) -> Option<Cost> {
        self.price_tokens(usage, None, self.bills_output, compute_write)
    }

    fn bracket(&self, input: u64) -> Option<Rates> {
        self.long_context.as_ref()?.rates_for(input)
    }

    fn base_rates(&self) -> Rates {
        let audio = self.audio.unwrap_or_default();
        Rates {
            input: self.token_rates_listed.then_some(self.input),
            output: self.output_rate_listed.then_some(self.output),
            cache_read: self.cache_read,
            cache_write: self.cache_write,
            input_audio: audio.input,
            cache_read_audio: audio.cache_read,
            output_audio: audio.output,
            reasoning: None,
        }
    }

    /// The applicable schedule and its multiplier, before selecting the billed components.
    fn resolve_rates(&self, input: u64, served_tier: Option<&str>) -> Option<(Rates, f64)> {
        let bracket = self.bracket(input);
        let base = || bracket.unwrap_or_else(|| self.base_rates());
        let Some(name) = served_tier else {
            return Some((base(), 1.0));
        };
        let Some(tier) = self
            .tiers
            .iter()
            .find(|tier| tier.tier.eq_ignore_ascii_case(name))
        else {
            return is_standard_tier(name).then(|| (base(), 1.0));
        };
        match tier.rate_for(input, bracket.is_some()) {
            TierRate::Rates(rates) => Some((rates, 1.0)),
            TierRate::Factor(factor) => valid_rate(factor).then(|| (base(), factor)),
        }
    }

    fn price_tokens(
        &self,
        usage: &Usage,
        served_tier: Option<&str>,
        bills_output: bool,
        compute_write: impl FnOnce(f64, Option<f64>) -> Option<f64>,
    ) -> Option<Cost> {
        let input = usage.input_tokens?;
        let output = if bills_output {
            usage.output_tokens?
        } else {
            0
        };
        let (rates, factor) = self.resolve_rates(input, served_tier)?;
        let required = |rate| scaled(rate, factor).filter(|rate| valid_rate(*rate));
        let input_rate = required(rates.input)?;
        let output_rate = if bills_output {
            required(rates.output)?
        } else {
            0.0
        };
        let write_cost = compute_write(input_rate, scaled(rates.cache_write, factor))
            .filter(|cost| valid_rate(*cost));
        let read = usage.cached_input_tokens.unwrap_or(0);
        let written = usage.cache_creation_input_tokens.unwrap_or(0);
        let uncached = input.checked_sub(read)?.checked_sub(written)?;
        let input_usd = price_tokens_usd(uncached, input_rate)?;
        let output_usd = price_tokens_usd(output, output_rate)?;
        let cache_read_usd = component(read, scaled(rates.cache_read, factor));
        let cost = Cost::priced(input_usd, output_usd, cache_read_usd, write_cost);
        valid_rate(cost.total).then_some(cost)
    }
}

fn scaled(rate: Option<f64>, factor: f64) -> Option<f64> {
    // A provider-specific cache-write calculation receives the original listed rate.
    if factor == 1.0 {
        return rate;
    }
    rate.filter(|rate| valid_rate(*rate))
        .map(|rate| rate * factor)
}

/// No tokens cost nothing, whether or not the rate is listed.
fn component(tokens: u64, rate: Option<f64>) -> Option<f64> {
    match tokens {
        0 => Some(0.0),
        _ => price_tokens_usd(tokens, rate?),
    }
}

/// When a model takes sampling parameters.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Sampling {
    /// Always.
    Any,
    /// Only while its reasoning is off.
    ReasoningOff,
    /// Never.
    Never,
}

/// When OpenAI Chat Completions takes a model's tools.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatTools {
    /// Always.
    Any,
    /// Only while its reasoning is off.
    ReasoningOff,
    /// Never: tool calls need the Responses API.
    Never,
}

/// Wire facts the encoders read that no portable field holds. Each defaults
/// to `false` or `None`, which is what a model the field does not concern
/// has. An override file sets each one by its field name under a row's
/// `rig` object, and a spec built in code sets it with the `with_*` setter
/// of the same name.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Compat {
    /// The field an OpenAI Chat Completions assistant message must carry
    /// its reasoning under, such as `reasoning_content`.
    pub reasoning_field: Option<String>,
    /// Anthropic: an effort level goes with `thinking: {"type": "adaptive"}`.
    pub adaptive_thinking: bool,
    /// Anthropic: the `thinking.type` that turns reasoning off, where it is
    /// not `disabled`.
    pub thinking_off: Option<String>,
    /// Anthropic: the model takes `role: "system"` inside `messages`.
    pub mid_conversation_system: bool,
    /// Anthropic: the model answers a forced `tool_choice` with an error.
    pub rejects_forced_tool_choice: bool,
    /// Anthropic: the model binds its thinking to the request's tools and
    /// system prompt.
    pub binds_context: bool,
    /// OpenAI: the prompt cache takes `prompt_cache_options`, not
    /// `prompt_cache_retention`.
    pub prompt_cache_options: bool,
    /// OpenAI: when Chat Completions takes the model's tools. `None` is
    /// [`ChatTools::Any`].
    pub chat_tools: Option<ChatTools>,
    /// The model continues a request that ends in an assistant message (a
    /// prefill) from where that message stops, instead of refusing it, as
    /// Anthropic's models before Claude 4.6 do while their reasoning is
    /// off. Unknown is `false`.
    pub prefill: bool,
}

impl Compat {
    /// These facts with `field` as the Chat Completions assistant message's
    /// reasoning field.
    pub fn with_reasoning_field(mut self, field: impl Into<String>) -> Self {
        self.reasoning_field = Some(field.into());
        self
    }

    /// These facts with prefill continuation set to `on`.
    pub fn with_prefill(mut self, on: bool) -> Self {
        self.prefill = on;
        self
    }
}

impl CacheSupport {
    /// Support for exactly the retentions in `retention`. An empty list means
    /// the catalog does not know, and refuses nothing.
    pub fn new(retention: impl IntoIterator<Item = CacheRetention>) -> Self {
        Self {
            retention: retention.into_iter().collect(),
        }
    }
}

impl ModelSpec {
    /// A spec for `provider`'s model `id` with nothing else known: its id as
    /// its name, no limits, text input only, no reasoning, unknown caching,
    /// no tools or structured output, no prices (`None`, never zero), not
    /// deprecated, unknown sampling, default [`Compat`] and no
    /// [`ModelDetails`].
    pub fn new(provider: ProviderId, id: impl Into<String>) -> Self {
        let id = id.into();
        Self {
            display_name: id.clone(),
            id,
            provider,
            context_window: None,
            max_input_tokens: None,
            max_output_tokens: None,
            input: Modalities {
                text: true,
                ..Modalities::default()
            },
            reasoning: ReasoningSupport::default(),
            caching: CacheSupport::default(),
            tools: false,
            structured_output: false,
            pricing: None,
            deprecated: false,
            sampling: None,
            compat: Compat::default(),
            details: ModelDetails::default(),
        }
    }

    /// The protocol family a connection to this model speaks unless told
    /// otherwise, or `None` for a provider the registry cannot configure.
    /// To reach the model in another family its vendor is registered for,
    /// build the spec with that [`ProviderId`] or pass the family to
    /// [`ConnectOptions::format`](crate::providers::registry::ConnectOptions::format).
    pub fn format(&self) -> Option<Format> {
        self.provider.format()
    }

    /// The `vendor/model` reference [`Catalog::resolve`](super::Catalog::resolve)
    /// reads back to this model.
    pub fn reference(&self) -> String {
        format!("{}/{}", self.provider.vendor(), self.id)
    }

    /// The options of a request to this model with `reasoning` (`None`
    /// for the provider's default): that reasoning, and the short prompt
    /// cache when [`Self::caching`] lists it. A model whose caching the
    /// catalog does not know gets no cache option, which it could refuse.
    pub fn default_options(&self, reasoning: Option<Reasoning>) -> GenerationOptions {
        let short = CacheRetention::Short;
        GenerationOptions {
            reasoning,
            cache: self.caching.retention.contains(&short).then_some(short),
            ..GenerationOptions::default()
        }
    }

    /// The human-readable prompt-cache lifetime for `retention` on this model,
    /// such as `"5m"`, `"30m"`, `"1h"`, `"12h"` or `"24h"`, when known.
    pub fn cache_ttl_label(&self, retention: CacheRetention) -> Option<&'static str> {
        let vendor = self.provider.vendor();
        if self.compat.prompt_cache_options {
            return match (vendor, retention) {
                ("chatgpt", CacheRetention::Long) => Some("24h"),
                ("chatgpt", _) => None,
                (_, CacheRetention::Short) => Some("30m"),
                (_, CacheRetention::Long) => Some("12h"),
                _ => None,
            };
        }
        match (vendor, retention) {
            (
                "anthropic" | "aws_bedrock" | "vertexai" | "opencode" | "opencode-go"
                | "openrouter" | "moonshot",
                CacheRetention::Short,
            ) => Some("5m"),
            (
                "anthropic" | "aws_bedrock" | "vertexai" | "opencode" | "opencode-go"
                | "openrouter" | "moonshot",
                CacheRetention::Long,
            ) => Some("1h"),
            ("openai" | "azure.openai", CacheRetention::Short) => Some("in_memory"),
            ("openai" | "venice" | "chatgpt" | "copilot", CacheRetention::Long) => Some("24h"),
            ("minimax", CacheRetention::Short) => Some("5m"),
            _ => None,
        }
    }

    /// The prompt-cache retention a coding agent picks by default for this
    /// model: `Short` when the short tier already lasts 30 minutes or more
    /// (GPT-5.6 and later), else `Long` when supported (1 hour on Anthropic,
    /// Bedrock, Vertex, OpenRouter and Moonshot; 24 hours on pre-5.6 OpenAI,
    /// Venice and ChatGPT), else `Short`, else `None`.
    pub fn agent_default_cache(&self) -> Option<CacheRetention> {
        if self.caching.retention.is_empty() {
            return None;
        }
        if self.compat.prompt_cache_options
            && self.provider.vendor() != "chatgpt"
            && self.caching.retention.contains(&CacheRetention::Short)
        {
            return Some(CacheRetention::Short);
        }
        if self.caching.retention.contains(&CacheRetention::Long) {
            return Some(CacheRetention::Long);
        }
        if self.caching.retention.contains(&CacheRetention::Short) {
            return Some(CacheRetention::Short);
        }
        None
    }

    /// The prompt-cache retention a short-lived subagent picks by default for
    /// this model: `Short` when supported, else `Long` when that is the only
    /// supported tier, else `None`.
    pub fn subagent_default_cache(&self) -> Option<CacheRetention> {
        if self.caching.retention.contains(&CacheRetention::Short) {
            Some(CacheRetention::Short)
        } else if self.caching.retention.contains(&CacheRetention::Long) {
            Some(CacheRetention::Long)
        } else {
            None
        }
    }

    /// The prompt-cache settings this model takes, for a picker: `default`
    /// first (showing the resolved default lifetime when known), then each
    /// supported retention in `off`, `short`, `long` order.
    pub fn cache_choices(&self) -> Vec<CacheChoice> {
        let default_detail = self
            .agent_default_cache()
            .and_then(|retention| self.cache_ttl_label(retention));
        let mut choices = vec![CacheChoice {
            name: "default",
            detail: default_detail,
            cache: None,
        }];
        let mut push = |name: &'static str, retention: CacheRetention| {
            if self.caching.retention.contains(&retention) {
                choices.push(CacheChoice {
                    name,
                    detail: self.cache_ttl_label(retention),
                    cache: Some(retention),
                });
            }
        };
        push("off", CacheRetention::None);
        push("short", CacheRetention::Short);
        push("long", CacheRetention::Long);
        choices
    }

    /// The prompt-cache setting `text` names for this model (`None` for the
    /// agent default): `default`/`auto`, `off`/`none`, `short`, `long`, or a
    /// duration such as `5m`, `30m`, `1h`, `12h` or `24h`. A duration matching
    /// this model's `short` or `long` tier resolves to that tier.
    ///
    /// # Errors
    ///
    /// [`UnknownCache`] with the settings this model takes when `text` is not
    /// one of them.
    pub fn parse_cache(&self, text: &str) -> Result<Option<CacheRetention>, UnknownCache> {
        let word = text.trim().to_ascii_lowercase();
        let choices = self.cache_choices();
        let custom_ttl = self.compat.prompt_cache_options && self.provider.vendor() != "chatgpt";
        let unknown = || UnknownCache {
            name: text.trim().to_owned(),
            choices: choices.iter().map(CacheChoice::label).collect(),
            custom_duration: custom_ttl,
        };
        match word.as_str() {
            "default" | "auto" => Ok(None),
            "off" | "none" => {
                if self.caching.refusal(&CacheRetention::None).is_none() {
                    Ok(Some(CacheRetention::None))
                } else {
                    Err(unknown())
                }
            }
            "short" => {
                if self.caching.refusal(&CacheRetention::Short).is_none() {
                    Ok(Some(CacheRetention::Short))
                } else {
                    Err(unknown())
                }
            }
            "long" => {
                if self.caching.refusal(&CacheRetention::Long).is_none() {
                    Ok(Some(CacheRetention::Long))
                } else {
                    Err(unknown())
                }
            }
            _ => {
                let Some(duration) = parse_cache_duration(&word) else {
                    return Err(unknown());
                };
                let formatted = format_cache_duration(duration);
                for tier in [CacheRetention::Short, CacheRetention::Long] {
                    if self.cache_ttl_label(tier) == Some(formatted.as_str())
                        && self.caching.refusal(&tier).is_none()
                    {
                        return Ok(Some(tier));
                    }
                }
                if custom_ttl
                    && self
                        .caching
                        .refusal(&CacheRetention::For(duration))
                        .is_none()
                {
                    return Ok(Some(CacheRetention::For(duration)));
                }
                Err(unknown())
            }
        }
    }

    /// The text [`Self::parse_cache`] reads back for `setting` on this model.
    pub fn cache_name_of(&self, setting: Option<CacheRetention>) -> String {
        match setting {
            None => "default".to_owned(),
            Some(CacheRetention::None) => "off".to_owned(),
            Some(CacheRetention::Short) => "short".to_owned(),
            Some(CacheRetention::Long) => "long".to_owned(),
            Some(CacheRetention::For(duration)) => format_cache_duration(duration),
        }
    }

    /// Human-readable display label for `setting` on this model, including the
    /// resolved lifetime when known (such as `"default (1h)"` or `"long (1h)"`).
    pub fn cache_label_of(&self, setting: Option<CacheRetention>) -> String {
        let name = self.cache_name_of(setting);
        let detail = match setting {
            None => self
                .agent_default_cache()
                .and_then(|retention| self.cache_ttl_label(retention)),
            Some(retention) => self.cache_ttl_label(retention),
        };
        match detail {
            Some(ttl) => format!("{name} ({ttl})"),
            None => name,
        }
    }

    /// This spec addressing model `id`. When `display_name` still equals the
    /// previous id, it updates to `id` as well.
    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        let id = id.into();
        if self.display_name == self.id {
            self.display_name = id.clone();
        }
        self.id = id;
        self
    }

    /// This spec named `name`.
    pub fn with_display_name(mut self, name: impl Into<String>) -> Self {
        self.display_name = name.into();
        self
    }

    /// This spec with a context window of `tokens`.
    pub fn with_context_window(mut self, tokens: u32) -> Self {
        self.context_window = Some(tokens);
        self
    }

    /// This spec reading at most `tokens` in one request.
    pub fn with_max_input_tokens(mut self, tokens: u32) -> Self {
        self.max_input_tokens = Some(tokens);
        self
    }

    /// The most tokens a request to this model may send: its input limit
    /// when that is below its window, else its window; `None` when neither
    /// is known.
    pub fn input_limit(&self) -> Option<u32> {
        match (self.max_input_tokens, self.context_window) {
            (Some(input), Some(window)) => Some(input.min(window)),
            (input, window) => input.or(window),
        }
    }

    /// The most tokens a reply from this model may write: its output limit
    /// held to its window, as a reply never outgrows the window; `None` when
    /// the output limit is not known.
    pub fn output_limit(&self) -> Option<u32> {
        let window = self.context_window.unwrap_or(u32::MAX);
        self.max_output_tokens.map(|output| output.min(window))
    }

    /// This spec writing at most `tokens` in one reply.
    pub fn with_max_output_tokens(mut self, tokens: u32) -> Self {
        self.max_output_tokens = Some(tokens);
        self
    }

    /// This spec taking `reasoning`.
    pub fn with_reasoning(mut self, reasoning: ReasoningSupport) -> Self {
        self.reasoning = reasoning;
        self
    }

    /// This spec honouring `caching`.
    pub fn with_caching(mut self, caching: CacheSupport) -> Self {
        self.caching = caching;
        self
    }

    /// This spec with tool calling set to `tools`.
    pub fn with_tools(mut self, tools: bool) -> Self {
        self.tools = tools;
        self
    }

    /// This spec priced at `pricing`.
    pub fn with_pricing(mut self, pricing: Pricing) -> Self {
        self.pricing = Some(pricing);
        self
    }

    /// This spec taking sampling parameters as `sampling` says.
    pub fn with_sampling(mut self, sampling: Sampling) -> Self {
        self.sampling = Some(sampling);
        self
    }

    /// This spec with the wire facts `compat`.
    pub fn with_compat(mut self, compat: Compat) -> Self {
        self.compat = compat;
        self
    }

    /// This spec with the catalog's other records `details`.
    pub fn with_details(mut self, details: ModelDetails) -> Self {
        self.details = details;
        self
    }

    /// This spec as one models.dev-shaped row of an override file, with
    /// rig's facts under `rig`. Read back under its vendor key, the row
    /// builds this spec again. A fact the spec does not know (a `None`
    /// limit, price, sampling rule or reasoning default, or empty caching)
    /// is left out, so laid over another row it keeps that row's value.
    pub fn to_row_json(&self) -> serde_json::Value {
        // Rows contain only string-keyed maps and JSON-compatible fields.
        serde_json::to_value(super::row::Row::from_spec(self)).unwrap_or_default()
    }

    /// Checks `options` against the rules [`Self::refusals`] applies,
    /// and returns the first refusal. It checks only what `options` holds,
    /// so it never refuses `temperature`, which a request carries outside
    /// its options; [`Self::refusals`] checks the whole request.
    ///
    /// # Errors
    ///
    /// The first option the model cannot take. The error names the option,
    /// the provider's vendor and this model.
    pub fn validate(&self, options: &GenerationOptions) -> Result<(), UnsupportedOption> {
        match self.rules(options, None).next() {
            Some(refusal) => Err(self.unsupported(refusal)),
            None => Ok(()),
        }
    }

    /// Every option of `request` the model cannot take, by the rules every
    /// completion wire also applies before it encodes, so a request this
    /// refuses is refused by the model's wire too:
    ///
    /// - `reasoning` against [`Self::reasoning`] ([`ReasoningSupport::refusal`]);
    /// - `cache` against [`Self::caching`] ([`CacheSupport::refusal`]);
    /// - `top_p` and `temperature` against [`Self::sampling`]:
    ///   [`Sampling::Never`] refuses both, and [`Sampling::ReasoningOff`]
    ///   refuses both while the model reasons. A model that cannot turn
    ///   reasoning off always reasons; one that can reasons unless
    ///   `reasoning` is `Off`, and with no `reasoning` set, when it names a
    ///   default effort.
    ///
    /// A request whose [`GenerationOptions`] are default is not checked, as
    /// [`GenerationOptions::is_default`] says, so this is empty for it. A
    /// wire refuses more than this: what its route or API cannot carry
    /// (`DynModel::check` reports both).
    pub fn refusals(&self, request: &CompletionRequest) -> Vec<UnsupportedOption> {
        self.request_rules(request)
            .map(|refusal| self.unsupported(refusal))
            .collect()
    }

    /// Fits `request` to this model: takes out each option it would refuse
    /// ([`Self::refusals`]) and leaves everything else as it is, so a request
    /// built or edited for another model keeps what this one takes. A refused
    /// reasoning setting becomes the provider default (`None`) first, since
    /// whether the model reasons decides whether it takes `temperature` and
    /// `top_p`. Returns what was taken out, in that order; afterwards
    /// [`Self::refusals`] of the request is empty.
    ///
    /// ```
    /// use rig_core::catalog::{ModelSpec, ReasoningSupport};
    /// use rig_core::completion::{CompletionRequest, Effort, GenerationOptions, Reasoning};
    /// use rig_core::providers::registry::ProviderId;
    ///
    /// let vendor = ProviderId::catalog("ollama").ok_or("a known vendor")?;
    /// let plain = ModelSpec::new(vendor, "plain").with_reasoning(ReasoningSupport::None);
    /// let options = GenerationOptions::default().reasoning(Reasoning::Effort(Effort::High));
    /// let mut request = CompletionRequest::new("hi").options(options.seed(7));
    /// let dropped = plain.fit(&mut request);
    /// assert_eq!(dropped.len(), 1);
    /// assert_eq!((request.options.reasoning, request.options.seed), (None, Some(7)));
    /// # Ok::<(), &str>(())
    /// ```
    pub fn fit(&self, request: &mut CompletionRequest) -> Vec<UnsupportedOption> {
        let mut dropped = Vec::new();
        // Only a set option is refused, and each pass unsets one, so this ends.
        while let Some(refusal) = self.request_rules(request).next() {
            refusal.option.clear(request);
            dropped.push(self.unsupported(refusal));
        }
        dropped
    }

    /// [`Self::refusals`] as the options and reasons the wires report under
    /// their own provider name.
    pub(crate) fn request_rules(
        &self,
        request: &CompletionRequest,
    ) -> impl Iterator<Item = CatalogRefusal> + use<> {
        (!request.options.is_default())
            .then(|| self.rules(&request.options, request.temperature))
            .into_iter()
            .flatten()
    }

    // Compute the refusals before a wire starts clearing options from the request.
    fn rules(
        &self,
        options: &GenerationOptions,
        temperature: Option<f64>,
    ) -> impl Iterator<Item = CatalogRefusal> + use<> {
        use OptionName::{Cache, Reasoning, Temperature, TopP};
        let reasoning = options.reasoning.as_ref();
        let reasons = self.reasons_with(reasoning);
        let refusal = |option, reason| CatalogRefusal { option, reason };
        let sampling = |option: OptionName| {
            self.sampling_refusal(option.as_str(), reasons)
                .map(|why| refusal(option, why))
        };
        let reasoned = reasoning.and_then(|it| self.reasoning.refusal(it));
        let cached = options.cache.and_then(|it| self.caching.refusal(&it));
        [
            reasoned.map(|why| refusal(Reasoning, why)),
            cached.map(|why| refusal(Cache, why)),
            temperature.and_then(|_| sampling(Temperature)),
            options.top_p.and_then(|_| sampling(TopP)),
        ]
        .into_iter()
        .flatten()
    }

    /// Why the model takes no `field`, a sampling parameter, when it reasons
    /// as `reasons` says, by [`Self::sampling`].
    pub(crate) fn sampling_refusal(&self, field: &str, reasons: bool) -> Option<String> {
        match self.sampling? {
            Sampling::Never => Some(format!("the model takes no `{field}`")),
            Sampling::ReasoningOff if reasons => {
                Some(match self.reasoning.can_disable() == Some(true) {
                    true => format!(
                        "the model rejects `{field}` while it reasons; remove `{field}` or set \
                         `reasoning` to `Off`"
                    ),
                    false => format!("the model rejects `{field}` while it reasons"),
                })
            }
            Sampling::ReasoningOff | Sampling::Any => None,
        }
    }

    /// Whether the model reasons when a request asks for `reasoning`: at
    /// `Off`, only when it cannot turn reasoning off; with nothing asked, as
    /// [`Self::reasons_by_default`] says.
    pub(crate) fn reasons_with(&self, reasoning: Option<&Reasoning>) -> bool {
        match reasoning {
            Some(Reasoning::Off) => {
                self.reasoning.supported() && self.reasoning.can_disable() == Some(false)
            }
            Some(_) => self.reasoning.supported(),
            None => self.reasons_by_default(),
        }
    }

    /// Whether the model reasons when a request asks for nothing: when it
    /// names a default effort or cannot turn reasoning off.
    pub(crate) fn reasons_by_default(&self) -> bool {
        self.reasoning.supported()
            && (self.reasoning.default_effort().is_some()
                || self.reasoning.can_disable() == Some(false))
    }

    /// `refusal` named for this model.
    fn unsupported(&self, refusal: CatalogRefusal) -> UnsupportedOption {
        UnsupportedOption::new(
            refusal.option.as_str(),
            self.provider.vendor(),
            &self.id,
            refusal.reason,
        )
    }
}

/// A reasoning setting a model takes, by the name a picker shows: the
/// provider default (`default`, no setting), `off`, an effort level, or a
/// named budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReasoningChoice {
    /// `default`, `off`, the level's word, or the budget's name.
    pub name: &'static str,
    /// The setting a request carries; `None` for the provider default.
    pub reasoning: Option<Reasoning>,
}

impl ReasoningChoice {
    /// The name, with a budget's tokens.
    pub fn label(&self) -> String {
        match self.reasoning {
            Some(Reasoning::Budget { tokens }) => format!("{} ({tokens} tokens)", self.name),
            _ => self.name.to_owned(),
        }
    }
}

/// A reasoning setting a model does not take, and the ones it does.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("the reasoning settings are {}{}, not `{name}`", choices.join(", "), tokens(budget))]
pub struct UnknownReasoning {
    /// The text asked for.
    pub name: String,
    /// The names of the model's [`ReasoningSupport::choices`].
    pub choices: Vec<&'static str>,
    /// The reasoning-token budgets the model takes, if it takes one.
    pub budget: Option<RangeInclusive<u32>>,
}

/// `budget` as the last of the settings an [`UnknownReasoning`] lists.
fn tokens(budget: &Option<RangeInclusive<u32>>) -> String {
    budget.as_ref().map_or_else(String::new, |range| {
        format!(", or {} to {} tokens", range.start(), range.end())
    })
}

/// Token budgets for the named levels on a model that takes a budget
/// instead of levels, clamped into its range.
const NAMED_BUDGETS: [(Effort, u32); 3] = [
    (Effort::Low, 2048),
    (Effort::Medium, 8192),
    (Effort::High, 16384),
];

impl ReasoningSupport {
    /// The reasoning settings the model takes: the provider default first,
    /// then `off` when reasoning can be turned off, then each effort level,
    /// or `low`, `medium` and `high` budgets on a model that takes a budget
    /// and no levels. A model whose controls the catalog does not list
    /// offers only the default.
    pub fn choices(&self) -> Vec<ReasoningChoice> {
        let choice = |name, reasoning| ReasoningChoice { name, reasoning };
        let mut choices = vec![choice("default", None)];
        if self.can_disable() == Some(true) {
            choices.push(choice("off", Some(Reasoning::Off)));
        }
        let levels = self.levels().unwrap_or_default();
        if levels.is_empty()
            && let Some(range) = self.budget()
        {
            choices.extend(NAMED_BUDGETS.map(|(effort, tokens)| {
                // Not `clamp`, which panics on an inverted range.
                let tokens = tokens.max(*range.start()).min(*range.end());
                choice(effort.as_str(), Some(Reasoning::Budget { tokens }))
            }));
        } else {
            choices.extend(
                levels
                    .iter()
                    .map(|&level| choice(level.as_str(), Some(Reasoning::Effort(level)))),
            );
        }
        choices
    }

    /// The choice of [`Self::choices`] named `name`.
    ///
    /// # Errors
    ///
    /// [`UnknownReasoning`] with the names there are, when none is `name`.
    pub fn named(&self, name: &str) -> Result<ReasoningChoice, UnknownReasoning> {
        let choices = self.choices();
        choices
            .iter()
            .find(|choice| choice.name == name)
            .copied()
            .ok_or_else(|| self.unknown(name, &choices))
    }

    /// The setting `text` names for this model, `None` for the provider
    /// default: a name of [`Self::choices`], so `high` is a budget on a model
    /// that takes a budget and no levels; or else `off`, a level's word or
    /// `<n> tokens` that the model takes ([`Self::refusal`]). Surrounding
    /// spaces are ignored. [`Self::name_of`] prints what this reads back.
    ///
    /// # Errors
    ///
    /// [`UnknownReasoning`] with the settings there are, when the model
    /// takes no setting named `text`.
    pub fn parse(&self, text: &str) -> Result<Option<Reasoning>, UnknownReasoning> {
        let text = text.trim();
        let choices = self.choices();
        if let Some(choice) = choices.iter().find(|choice| choice.name == text) {
            return Ok(choice.reasoning);
        }
        match read(text) {
            Some(Some(reasoning)) if self.refusal(&reasoning).is_none() => Ok(Some(reasoning)),
            _ => Err(self.unknown(text, &choices)),
        }
    }

    /// The text [`Self::parse`] reads back as `setting` on this model: the
    /// name of the first of [`Self::choices`] that is `setting`, or else
    /// `off`, the level's word or `<n> tokens`.
    pub fn name_of(&self, setting: Option<Reasoning>) -> String {
        match setting {
            None => "default".to_owned(),
            Some(Reasoning::Off) => "off".to_owned(),
            Some(Reasoning::Effort(level)) => level.as_str().to_owned(),
            Some(Reasoning::Budget { tokens }) => {
                let named = self.choices().into_iter().find(|c| c.reasoning == setting);
                named.map_or_else(|| format!("{tokens} tokens"), |c| c.name.to_owned())
            }
        }
    }

    /// Whether `text` could name a setting on some model: `default`, `off`,
    /// a level's word or `<n> tokens`. For checking a setting written before
    /// its model is known; [`Self::parse`] reads it once it is.
    pub fn reads(text: &str) -> bool {
        read(text.trim()).is_some()
    }

    /// `text` refused, with the settings there are.
    fn unknown(&self, text: &str, choices: &[ReasoningChoice]) -> UnknownReasoning {
        UnknownReasoning {
            name: text.to_owned(),
            choices: choices.iter().map(|choice| choice.name).collect(),
            budget: self.budget().cloned(),
        }
    }

    /// Whether the model reasons at all.
    pub fn supported(&self) -> bool {
        !matches!(self, Self::None)
    }

    /// The effort levels the model takes: empty when it takes none (or does
    /// not reason), `None` when the catalog does not know, in which case a
    /// picker shows every level.
    pub fn levels(&self) -> Option<&[Effort]> {
        match self {
            Self::None => Some(&[]),
            Self::Unknown { .. } => None,
            Self::Listed { levels, .. } => Some(levels),
        }
    }

    /// The reasoning-token budgets the model takes, if the catalog lists
    /// one. `None` both when it takes no budget and when the catalog does
    /// not know; [`Self::levels`] tells the two apart.
    pub fn budget(&self) -> Option<&RangeInclusive<u32>> {
        match self {
            Self::Listed { budget, .. } => budget.as_ref(),
            _ => None,
        }
    }

    /// Whether a request can turn the model's reasoning off: `Some(false)`
    /// for a model that does not reason, `None` when the catalog does not
    /// know.
    pub fn can_disable(&self) -> Option<bool> {
        match self {
            Self::None => Some(false),
            Self::Unknown { .. } => None,
            Self::Listed { can_disable, .. } => Some(*can_disable),
        }
    }

    /// The effort the model uses when a request names none, if documented.
    pub fn default_effort(&self) -> Option<Effort> {
        match self {
            Self::None => None,
            Self::Unknown { default } | Self::Listed { default, .. } => *default,
        }
    }

    /// Why the model cannot take `reasoning`, or `None` when it can or the
    /// catalog does not know ([`Self::Unknown`]).
    pub fn refusal(&self, reasoning: &Reasoning) -> Option<String> {
        let (levels, budget, can_disable) = match self {
            Self::None => {
                return (!matches!(reasoning, Reasoning::Off))
                    .then(|| "the model does not reason".to_owned());
            }
            Self::Unknown { .. } => return None,
            Self::Listed {
                levels,
                budget,
                can_disable,
                ..
            } => (levels, budget, *can_disable),
        };
        match reasoning {
            Reasoning::Off if can_disable => None,
            Reasoning::Off => Some("reasoning cannot be turned off on this model".to_owned()),
            Reasoning::Effort(effort) if levels.contains(effort) => None,
            Reasoning::Effort(_) if levels.is_empty() && budget.is_some() => {
                Some("the model takes a reasoning budget, not an effort level".to_owned())
            }
            Reasoning::Effort(_) if levels.is_empty() => {
                Some("the model takes no effort level".to_owned())
            }
            Reasoning::Effort(effort) => Some(format!(
                "the model has no `{}` effort level",
                effort.as_str()
            )),
            Reasoning::Budget { tokens } => match budget {
                Some(range) if range.contains(tokens) => None,
                Some(range) => Some(format!(
                    "the model takes a reasoning budget from {} to {} tokens",
                    range.start(),
                    range.end()
                )),
                None if levels.is_empty() => Some("the model takes no reasoning budget".to_owned()),
                None => Some("the model takes an effort level, not a reasoning budget".to_owned()),
            },
        }
    }
}

/// The setting `text` spells whatever the model: `Some(None)` for
/// `default`, else `off`, a level's word or `<n> tokens`.
fn read(text: &str) -> Option<Option<Reasoning>> {
    let reasoning = match text {
        "default" => return Some(None),
        "off" => Reasoning::Off,
        _ => match text.strip_suffix(" tokens") {
            Some(tokens) => Reasoning::Budget {
                tokens: tokens.trim().parse().ok()?,
            },
            None => Reasoning::Effort(Effort::named(text)?),
        },
    };
    Some(Some(reasoning))
}

/// A prompt-cache setting a model takes, by the name a picker shows:
/// `default` (the agent's default policy), `off`, `short`, or `long`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheChoice {
    /// `default`, `off`, `short`, or `long`.
    pub name: &'static str,
    /// Human-readable lifetime hint, such as `"5m"`, `"30m"`, `"1h"`, `"12h"` or `"24h"`.
    pub detail: Option<&'static str>,
    /// The setting a request carries; `None` for the agent default.
    pub cache: Option<CacheRetention>,
}

impl CacheChoice {
    /// The name, with its lifetime hint when known.
    pub fn label(&self) -> String {
        match self.detail {
            Some(detail) => format!("{} ({detail})", self.name),
            None => self.name.to_owned(),
        }
    }
}

/// A prompt-cache setting a model does not take, and the ones it does.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error(
    "the cache settings are {}{}, not `{name}`",
    choices.join(", "),
    custom_duration_hint(*custom_duration)
)]
pub struct UnknownCache {
    /// The text asked for.
    pub name: String,
    /// The labels of the model's [`ModelSpec::cache_choices`].
    pub choices: Vec<String>,
    /// Whether the model also takes arbitrary duration strings.
    pub custom_duration: bool,
}

fn custom_duration_hint(custom_duration: bool) -> &'static str {
    if custom_duration {
        ", or a duration such as `1h`"
    } else {
        ""
    }
}

/// Parses a positive duration string (`"90s"`, `"5m"`, `"1h"`, `"1d"`).
pub(crate) fn parse_cache_duration(text: &str) -> Option<Duration> {
    let text = text.trim();
    let (digits, unit) = text
        .strip_suffix('s')
        .map(|digits| (digits, 1u64))
        .or_else(|| text.strip_suffix('m').map(|digits| (digits, 60u64)))
        .or_else(|| text.strip_suffix('h').map(|digits| (digits, 3600u64)))
        .or_else(|| text.strip_suffix('d').map(|digits| (digits, 86_400u64)))?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let count: u64 = digits.parse().ok()?;
    let secs = count.checked_mul(unit)?;
    (secs > 0).then(|| Duration::from_secs(secs))
}

/// Formats a positive whole-second duration compactly (`"5m"`, `"1h"`, `"90s"`).
pub(crate) fn format_cache_duration(duration: Duration) -> String {
    let secs = duration.as_secs();
    if secs > 0 && secs.is_multiple_of(3600) {
        format!("{}h", secs / 3600)
    } else if secs > 0 && secs.is_multiple_of(60) {
        format!("{}m", secs / 60)
    } else {
        format!("{secs}s")
    }
}

impl CacheSupport {
    /// Whether `text` could name a cache setting on some model: `default`,
    /// `auto`, `off`, `none`, `short`, `long`, or a positive duration such as
    /// `5m` or `1h`.
    pub fn reads(text: &str) -> bool {
        let word = text.trim().to_ascii_lowercase();
        matches!(
            word.as_str(),
            "default" | "auto" | "off" | "none" | "short" | "long"
        ) || parse_cache_duration(&word).is_some()
    }

    /// Why the model cannot honour `cache`, or `None` when it can or the
    /// catalog does not know.
    pub fn refusal(&self, cache: &CacheRetention) -> Option<String> {
        let supported = match cache {
            CacheRetention::For(_) => {
                self.retention.contains(&CacheRetention::Long)
                    || self.retention.contains(&CacheRetention::Short)
            }
            _ => self.retention.contains(cache),
        };
        (!self.retention.is_empty() && !supported).then(|| {
            format!(
                "the model does not honour `{}` cache retention",
                retention_word(cache)
            )
        })
    }
}

/// The lower-case word `cache` serializes as.
pub(super) fn retention_word(cache: &CacheRetention) -> &'static str {
    match cache {
        CacheRetention::None => "none",
        CacheRetention::Short => "short",
        CacheRetention::Long => "long",
        CacheRetention::For(_) => "for",
    }
}
