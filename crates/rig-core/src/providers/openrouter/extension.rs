//! OpenRouter's typed request options and reply keys. Every option is
//! in the shared section, so one entry serves the Chat and the Responses
//! route alike; the reply keys are in [`reply`].
//!
//! ```
//! use rig_core::completion::CompletionRequest;
//! use rig_core::providers::openrouter::extension::{
//!     self as openrouter, ModelFallbacks, ProviderPreferences,
//! };
//!
//! # fn run() -> Result<(), Box<dyn std::error::Error>> {
//! let request = CompletionRequest::new("hi")
//!     .opt(
//!         openrouter::PROVIDER,
//!         ProviderPreferences::new().only(["anthropic"]).zdr(true),
//!     )
//!     .opt(openrouter::MODELS, ModelFallbacks::new(["openai/gpt-4o-mini"])?);
//! # let _ = request;
//! # Ok(())
//! # }
//! ```

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::completion::{
    MapOptionKey, OptionKey, OptionSchema, ProviderExtension, SHARED, Schema, Supports,
};

/// OpenRouter's extension marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OpenRouterExt;

impl ProviderExtension for OpenRouterExt {
    const PROVIDER: &'static str = super::PROVIDER_NAME;
}

/// The keys OpenRouter takes, on every route.
#[derive(Clone, Copy, Debug)]
pub struct OpenRouterShared(());

impl Supports<OpenRouterShared> for OpenRouterExt {
    const SECTION: &'static str = SHARED;
}

impl OptionSchema for OpenRouterShared {
    type Provider = OpenRouterExt;
}

/// `provider`: which upstream providers may serve the request, and in what
/// order.
pub const PROVIDER: OptionKey<Schema<OpenRouterShared>, ProviderPreferences> =
    OptionKey::new(OpenRouterShared(()), &["provider"]);
/// `models`: the models tried after the request's own, in order.
pub const MODELS: OptionKey<Schema<OpenRouterShared>, ModelFallbacks> =
    OptionKey::new(OpenRouterShared(()), &["models"]);
/// `plugins`: plugins such as `{"id": "web"}`.
pub const PLUGINS: OptionKey<Schema<OpenRouterShared>, Vec<Value>> =
    OptionKey::new(OpenRouterShared(()), &["plugins"]);
/// `session_id`: groups requests into one session in OpenRouter's logs.
pub const SESSION_ID: OptionKey<Schema<OpenRouterShared>, String> =
    OptionKey::new(OpenRouterShared(()), &["session_id"]);
/// `metadata`: string pairs attached to the request.
pub const METADATA: MapOptionKey<Schema<OpenRouterShared>, String, String> =
    MapOptionKey::new(OpenRouterShared(()), &["metadata"]);
/// `reasoning.exclude`: reason, but leave the reasoning out of the reply.
/// Sent beside the effort or budget the generation options map.
pub const REASONING_EXCLUDE: OptionKey<Schema<OpenRouterShared>, bool> =
    OptionKey::new(OpenRouterShared(()), &["reasoning", "exclude"]);
/// `reasoning.summary`: how much of the reasoning the reply summarizes.
pub const REASONING_SUMMARY: OptionKey<Schema<OpenRouterShared>, ReasoningSummary> =
    OptionKey::new(OpenRouterShared(()), &["reasoning", "summary"]);
/// `top_k`: sample from the `k` most likely tokens.
pub const TOP_K: OptionKey<Schema<OpenRouterShared>, u32> =
    OptionKey::new(OpenRouterShared(()), &["top_k"]);
/// `min_p`: the minimum probability of a token, relative to the most likely
/// one.
pub const MIN_P: OptionKey<Schema<OpenRouterShared>, f64> =
    OptionKey::new(OpenRouterShared(()), &["min_p"]);
/// `top_a`: top-a sampling.
pub const TOP_A: OptionKey<Schema<OpenRouterShared>, f64> =
    OptionKey::new(OpenRouterShared(()), &["top_a"]);
/// `repetition_penalty`: penalizes tokens already in the prompt and the
/// output.
pub const REPETITION_PENALTY: OptionKey<Schema<OpenRouterShared>, f64> =
    OptionKey::new(OpenRouterShared(()), &["repetition_penalty"]);
/// `user`: a stable id of the end user.
pub const USER: OptionKey<Schema<OpenRouterShared>, String> =
    OptionKey::new(OpenRouterShared(()), &["user"]);

/// How much of the reasoning a reply summarizes.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningSummary {
    /// The provider decides.
    Auto,
    /// A short summary.
    Concise,
    /// A detailed summary.
    Detailed,
}

/// A non-empty list of fallback models.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct ModelFallbacks(Vec<String>);

/// A fallback list with no model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("model fallbacks need at least one model")]
pub struct EmptyFallbacks;

impl ModelFallbacks {
    /// The models tried, in order, after the request's own.
    ///
    /// # Errors
    ///
    /// When `models` is empty.
    pub fn new(
        models: impl IntoIterator<Item = impl Into<String>>,
    ) -> Result<Self, EmptyFallbacks> {
        let models: Vec<String> = models.into_iter().map(Into::into).collect();
        if models.is_empty() {
            return Err(EmptyFallbacks);
        }
        Ok(Self(models))
    }

    /// The fallback models, in order.
    pub fn models(&self) -> &[String] {
        &self.0
    }
}

/// Whether providers that may store request data are eligible.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DataCollection {
    /// Any provider.
    Allow,
    /// Only providers that store no request data beyond the request.
    Deny,
}

/// A quantization an upstream provider serves a model at.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Quantization {
    /// 4-bit integers.
    Int4,
    /// 8-bit integers.
    Int8,
    /// 16-bit floats.
    Fp16,
    /// Brain floats.
    Bf16,
    /// 32-bit floats.
    Fp32,
    /// 8-bit floats.
    Fp8,
    /// Not stated by the provider.
    Unknown,
}

/// What providers are ordered by.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProviderSortStrategy {
    /// Cheapest first.
    Price,
    /// Highest throughput first.
    Throughput,
    /// Lowest latency first.
    Latency,
}

/// How a request with fallback models sorts its providers.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SortPartition {
    /// Within each model.
    Model,
    /// Across every model.
    None,
}

/// A sort with a partition.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProviderSortConfig {
    /// What providers are ordered by.
    pub by: ProviderSortStrategy,
    /// How fallback models are grouped.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub partition: Option<SortPartition>,
}

impl ProviderSortConfig {
    /// Sort by `by`.
    pub fn new(by: ProviderSortStrategy) -> Self {
        Self {
            by,
            partition: None,
        }
    }

    /// Group fallback models by `partition`.
    pub fn partition(mut self, partition: SortPartition) -> Self {
        self.partition = Some(partition);
        self
    }
}

/// A provider sort: a strategy, or a strategy with a partition.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ProviderSort {
    /// A strategy alone.
    Simple(ProviderSortStrategy),
    /// A strategy and a partition.
    Complex(ProviderSortConfig),
}

impl From<ProviderSortStrategy> for ProviderSort {
    fn from(strategy: ProviderSortStrategy) -> Self {
        Self::Simple(strategy)
    }
}

impl From<ProviderSortConfig> for ProviderSort {
    fn from(config: ProviderSortConfig) -> Self {
        Self::Complex(config)
    }
}

/// A throughput floor in tokens per second, alone or per percentile.
/// Providers below it are tried later, not excluded.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ThroughputThreshold {
    /// One floor.
    Simple(#[serde(deserialize_with = "crate::json_utils::floats")] f64),
    /// A floor per percentile.
    Percentile(PercentileThresholds),
}

/// A latency ceiling in seconds, alone or per percentile. Providers above
/// it are tried later, not excluded.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum LatencyThreshold {
    /// One ceiling.
    Simple(#[serde(deserialize_with = "crate::json_utils::floats")] f64),
    /// A ceiling per percentile.
    Percentile(PercentileThresholds),
}

/// A threshold per percentile.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(from = "PercentilesRead")]
pub struct PercentileThresholds {
    /// The median.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub p50: Option<f64>,
    /// The 75th percentile.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub p75: Option<f64>,
    /// The 90th percentile.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub p90: Option<f64>,
    /// The 99th percentile.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub p99: Option<f64>,
}

/// [`PercentileThresholds`] as read: each percentile goes through `floats`
/// in a plain `Option`, so it reads in the thresholds' untagged buffer and
/// keeps serde's rules for an absent, repeated or unknown key.
#[derive(Deserialize)]
struct PercentilesRead {
    p50: Option<Percentile>,
    p75: Option<Percentile>,
    p90: Option<Percentile>,
    p99: Option<Percentile>,
}

/// One percentile's threshold.
#[derive(Deserialize)]
struct Percentile(#[serde(deserialize_with = "crate::json_utils::floats")] f64);

impl From<PercentilesRead> for PercentileThresholds {
    fn from(read: PercentilesRead) -> Self {
        let value = |percentile: Option<Percentile>| percentile.map(|Percentile(value)| value);
        Self {
            p50: value(read.p50),
            p75: value(read.p75),
            p90: value(read.p90),
            p99: value(read.p99),
        }
    }
}

impl PercentileThresholds {
    /// No threshold.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the median threshold.
    pub fn p50(mut self, value: f64) -> Self {
        self.p50 = Some(value);
        self
    }

    /// Set the 75th-percentile threshold.
    pub fn p75(mut self, value: f64) -> Self {
        self.p75 = Some(value);
        self
    }

    /// Set the 90th-percentile threshold.
    pub fn p90(mut self, value: f64) -> Self {
        self.p90 = Some(value);
        self
    }

    /// Set the 99th-percentile threshold.
    pub fn p99(mut self, value: f64) -> Self {
        self.p99 = Some(value);
        self
    }
}

/// Price ceilings, in USD per million tokens or per item. A request no
/// eligible provider can serve under them fails.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaxPrice {
    /// Per million prompt tokens.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt: Option<f64>,
    /// Per million completion tokens.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion: Option<f64>,
    /// Per request.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request: Option<f64>,
    /// Per image.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image: Option<f64>,
}

impl MaxPrice {
    /// No ceiling.
    pub fn new() -> Self {
        Self::default()
    }

    /// Cap the prompt price.
    pub fn prompt(mut self, price: f64) -> Self {
        self.prompt = Some(price);
        self
    }

    /// Cap the completion price.
    pub fn completion(mut self, price: f64) -> Self {
        self.completion = Some(price);
        self
    }

    /// Cap the price per request.
    pub fn request(mut self, price: f64) -> Self {
        self.request = Some(price);
        self
    }

    /// Cap the price per image.
    pub fn image(mut self, price: f64) -> Self {
        self.image = Some(price);
        self
    }
}

/// Which upstream providers may serve a request and in what order
/// (<https://openrouter.ai/docs/guides/routing/provider-selection>). Unset
/// fields keep OpenRouter's defaults. Slugs and limits are sent as given.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderPreferences {
    /// Provider slugs tried first, in order.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub order: Option<Vec<String>>,
    /// The only eligible provider slugs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub only: Option<Vec<String>>,
    /// Provider slugs never used.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ignore: Option<Vec<String>>,
    /// Whether providers outside `order` may serve the request.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allow_fallbacks: Option<bool>,
    /// Whether only providers taking every request parameter are eligible.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub require_parameters: Option<bool>,
    /// Whether providers that store request data are eligible.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data_collection: Option<DataCollection>,
    /// Whether only zero-data-retention endpoints are eligible.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub zdr: Option<bool>,
    /// The order providers are tried in, in place of load balancing.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sort: Option<ProviderSort>,
    /// The throughput below which a provider is tried later.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preferred_min_throughput: Option<ThroughputThreshold>,
    /// The latency above which a provider is tried later.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preferred_max_latency: Option<LatencyThreshold>,
    /// The price ceilings.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_price: Option<MaxPrice>,
    /// The quantizations a provider may serve the model at.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quantizations: Option<Vec<Quantization>>,
}

fn strings(items: impl IntoIterator<Item = impl Into<String>>) -> Option<Vec<String>> {
    Some(items.into_iter().map(Into::into).collect())
}

impl ProviderPreferences {
    /// No preference.
    pub fn new() -> Self {
        Self::default()
    }

    /// Try `providers` first, in order.
    pub fn order(mut self, providers: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.order = strings(providers);
        self
    }

    /// Make only `providers` eligible.
    pub fn only(mut self, providers: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.only = strings(providers);
        self
    }

    /// Never use `providers`.
    pub fn ignore(mut self, providers: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.ignore = strings(providers);
        self
    }

    /// Whether providers outside `order` may serve the request.
    pub fn allow_fallbacks(mut self, allow: bool) -> Self {
        self.allow_fallbacks = Some(allow);
        self
    }

    /// Whether only providers taking every request parameter are eligible.
    pub fn require_parameters(mut self, require: bool) -> Self {
        self.require_parameters = Some(require);
        self
    }

    /// Set the data collection policy.
    pub fn data_collection(mut self, policy: DataCollection) -> Self {
        self.data_collection = Some(policy);
        self
    }

    /// Whether only zero-data-retention endpoints are eligible.
    pub fn zdr(mut self, enable: bool) -> Self {
        self.zdr = Some(enable);
        self
    }

    /// Try providers in the order `sort` gives.
    pub fn sort(mut self, sort: impl Into<ProviderSort>) -> Self {
        self.sort = Some(sort.into());
        self
    }

    /// Try providers below `threshold` later.
    pub fn preferred_min_throughput(mut self, threshold: ThroughputThreshold) -> Self {
        self.preferred_min_throughput = Some(threshold);
        self
    }

    /// Try providers above `threshold` later.
    pub fn preferred_max_latency(mut self, threshold: LatencyThreshold) -> Self {
        self.preferred_max_latency = Some(threshold);
        self
    }

    /// Fail the request when no provider is under `price`.
    pub fn max_price(mut self, price: MaxPrice) -> Self {
        self.max_price = Some(price);
        self
    }

    /// Make only providers serving one of `quantizations` eligible.
    pub fn quantizations(mut self, quantizations: impl IntoIterator<Item = Quantization>) -> Self {
        self.quantizations = Some(quantizations.into_iter().collect());
        self
    }

    /// Try the cheapest provider first.
    pub fn cheapest(self) -> Self {
        self.sort(ProviderSortStrategy::Price)
    }
}

/// The reply keys OpenRouter returns on Chat Completions only.
#[derive(Clone, Copy, Debug)]
pub struct OpenRouterChat(());

impl Supports<OpenRouterChat> for OpenRouterExt {
    const SECTION: &'static str = crate::providers::openai::extension::CHAT_API;
}

impl OptionSchema for OpenRouterChat {
    type Provider = OpenRouterExt;
}

/// The reply keys OpenRouter returns on Responses only.
#[derive(Clone, Copy, Debug)]
pub struct OpenRouterResponses(());

impl Supports<OpenRouterResponses> for OpenRouterExt {
    const SECTION: &'static str = crate::providers::openai::extension::RESPONSES_API;
}

impl OptionSchema for OpenRouterResponses {
    type Provider = OpenRouterExt;
}

/// OpenRouter's reply keys. Each reads `None` when the reply lacks its
/// field, and on a route other than the one its doc names.
pub mod reply {
    use serde_json::{Map, Value};

    use super::{OpenRouterChat, OpenRouterResponses, OpenRouterShared};
    use crate::completion::{ExtraKey, Schema};

    /// `provider`: the upstream provider that served the request.
    pub const PROVIDER: ExtraKey<Schema<OpenRouterShared>, String> =
        ExtraKey::new(OpenRouterShared(()), &["provider"]);
    /// The first choice's `native_finish_reason` on Chat: the upstream
    /// provider's own finish reason.
    pub const NATIVE_FINISH_REASON: ExtraKey<Schema<OpenRouterChat>, String> = ExtraKey::new(
        OpenRouterChat(()),
        &["choices", "0", "native_finish_reason"],
    );
    /// `service_tier`: the service tier that served the request.
    pub const SERVICE_TIER: ExtraKey<Schema<OpenRouterShared>, String> =
        ExtraKey::new(OpenRouterShared(()), &["service_tier"]);
    /// `system_fingerprint` on Chat: the upstream backend's fingerprint.
    pub const SYSTEM_FINGERPRINT: ExtraKey<Schema<OpenRouterChat>, String> =
        ExtraKey::new(OpenRouterChat(()), &["system_fingerprint"]);
    /// `usage.cost`: the request's cost in credits.
    pub const COST: ExtraKey<Schema<OpenRouterShared>, f64> =
        ExtraKey::new(OpenRouterShared(()), &["usage", "cost"]);
    /// `usage.cost_details`: the cost broken down by upstream charge, keyed
    /// as each route spells them.
    pub const COST_DETAILS: ExtraKey<Schema<OpenRouterShared>, Map<String, Value>> =
        ExtraKey::new(OpenRouterShared(()), &["usage", "cost_details"]);
    /// `usage.is_byok`: whether the request ran on the caller's own
    /// provider key.
    pub const IS_BYOK: ExtraKey<Schema<OpenRouterShared>, bool> =
        ExtraKey::new(OpenRouterShared(()), &["usage", "is_byok"]);
    /// `usage.prompt_tokens_details` on Chat.
    pub const PROMPT_TOKENS_DETAILS: ExtraKey<Schema<OpenRouterChat>, Value> =
        ExtraKey::new(OpenRouterChat(()), &["usage", "prompt_tokens_details"]);
    /// `usage.input_tokens_details` on Responses.
    pub const INPUT_TOKENS_DETAILS: ExtraKey<Schema<OpenRouterResponses>, Value> =
        ExtraKey::new(OpenRouterResponses(()), &["usage", "input_tokens_details"]);
    /// `usage.server_tool_use_details` on Chat: server tool usage, such as
    /// web searches.
    pub const SERVER_TOOL_USE_DETAILS: ExtraKey<Schema<OpenRouterChat>, Value> =
        ExtraKey::new(OpenRouterChat(()), &["usage", "server_tool_use_details"]);
    /// `openrouter_metadata` on Chat: OpenRouter's routing metadata.
    pub const OPENROUTER_METADATA: ExtraKey<Schema<OpenRouterChat>, Value> =
        ExtraKey::new(OpenRouterChat(()), &["openrouter_metadata"]);
    /// The first choice's `message.annotations` on Chat, such as URL
    /// citations.
    pub const ANNOTATIONS: ExtraKey<Schema<OpenRouterChat>, Vec<Value>> = ExtraKey::new(
        OpenRouterChat(()),
        &["choices", "0", "message", "annotations"],
    );
}

#[cfg(test)]
mod tests;
