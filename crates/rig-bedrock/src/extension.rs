//! Bedrock Converse's typed request options and reply keys: the Converse
//! body fields with no portable [`GenerationOptions`] form, and the reply
//! fields Rig does not normalize. Every route of Bedrock is Converse, so
//! each key is sent on unary and streamed Converse calls alike.
//!
//! [`GenerationOptions`]: rig_core::completion::GenerationOptions
//!
//! ```
//! use rig_bedrock::extension::{self as bedrock, Guardrail, GuardrailTrace};
//! use rig_core::completion::CompletionRequest;
//!
//! let request = CompletionRequest::new("hi").opt(
//!     bedrock::GUARDRAIL,
//!     Guardrail::new("gr-1", "DRAFT").trace(GuardrailTrace::Enabled),
//! );
//! # let _ = request;
//! ```

use rig_core::completion::{
    MapOptionKey, OptionKey, OptionSchema, ProviderExtension, SHARED, Schema, Supports,
};
use serde::{Deserialize, Serialize};

/// The `aws_bedrock` provider: its key, which its options and [`reply`]
/// keys name.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BedrockExt;

impl ProviderExtension for BedrockExt {
    const PROVIDER: &'static str = crate::completion::PROVIDER_NAME;
}

/// The Converse body keys every Bedrock call takes.
#[derive(Clone, Copy, Debug)]
pub struct BedrockShared(());

impl Supports<BedrockShared> for BedrockExt {
    const SECTION: &'static str = SHARED;
}

impl OptionSchema for BedrockShared {
    type Provider = BedrockExt;
}

/// `guardrailConfig`: the guardrail applied to the request.
pub const GUARDRAIL: OptionKey<Schema<BedrockShared>, Guardrail> =
    OptionKey::new(BedrockShared(()), &["guardrailConfig"]);
/// `performanceConfig.latency`: the latency profile asked for.
pub const PERFORMANCE_LATENCY: OptionKey<Schema<BedrockShared>, PerformanceLatency> =
    OptionKey::new(BedrockShared(()), &["performanceConfig", "latency"]);
/// `requestMetadata`: tags for invocation logs and cost allocation, at
/// most 16 pairs.
pub const REQUEST_METADATA: MapOptionKey<Schema<BedrockShared>, String, String> =
    MapOptionKey::new(BedrockShared(()), &["requestMetadata"]);
/// `additionalModelResponseFieldPaths`: the JSON Pointers of the model's
/// own reply fields to return, at most 10.
pub const ADDITIONAL_RESPONSE_FIELD_PATHS: OptionKey<Schema<BedrockShared>, Vec<String>> =
    OptionKey::new(BedrockShared(()), &["additionalModelResponseFieldPaths"]);
/// `additionalModelRequestFields.anthropic_beta`: the Anthropic betas
/// enabled for a Claude model.
pub const ANTHROPIC_BETA: OptionKey<Schema<BedrockShared>, Vec<String>> = OptionKey::new(
    BedrockShared(()),
    &["additionalModelRequestFields", "anthropic_beta"],
);
/// `additionalModelRequestFields.top_k`: sample from the `top_k` most
/// likely tokens, the spelling Claude models read. Other model families
/// reject it.
pub const TOP_K: OptionKey<Schema<BedrockShared>, u32> = OptionKey::new(
    BedrockShared(()),
    &["additionalModelRequestFields", "top_k"],
);

/// A [Bedrock guardrail](https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails.html)
/// to apply. An intervention ends the reply with
/// [`FinishReason::ContentFilter`](rig_core::completion::FinishReason::ContentFilter),
/// and [`reply::TRACE`] reads the guardrail's trace when one was
/// asked for.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Guardrail {
    /// The guardrail's id or ARN.
    #[serde(rename = "guardrailIdentifier")]
    pub identifier: String,
    /// Its version, or `DRAFT`.
    #[serde(rename = "guardrailVersion")]
    pub version: String,
    /// Whether the reply carries the guardrail's trace.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trace: Option<GuardrailTrace>,
}

impl Guardrail {
    /// The guardrail `identifier` (an id or ARN) at `version` (a version or
    /// `DRAFT`), with no trace asked for.
    pub fn new(identifier: impl Into<String>, version: impl Into<String>) -> Self {
        Self {
            identifier: identifier.into(),
            version: version.into(),
            trace: None,
        }
    }

    /// Ask for the guardrail's trace.
    pub fn trace(mut self, trace: GuardrailTrace) -> Self {
        self.trace = Some(trace);
        self
    }
}

/// Whether a reply carries its guardrail's trace.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GuardrailTrace {
    /// `enabled`.
    Enabled,
    /// `disabled`.
    Disabled,
    /// `enabled_full`: the trace of every policy, not only the ones that
    /// intervened.
    EnabledFull,
}

/// A Converse latency profile.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PerformanceLatency {
    /// `standard`.
    Standard,
    /// `optimized`, on the models and regions that offer it.
    Optimized,
}

/// The fields of a Converse reply Rig does not normalize.
pub mod reply {
    use rig_core::completion::{ExtraKey, Schema};
    use serde_json::Value;

    use super::{BedrockShared, CacheDetail};

    /// `stopReason`, as Bedrock spells it (`guardrail_intervened`, ...).
    pub const STOP_REASON: ExtraKey<Schema<BedrockShared>, String> =
        ExtraKey::new(BedrockShared(()), &["stopReason"]);
    /// `metrics.latencyMs`.
    pub const LATENCY_MS: ExtraKey<Schema<BedrockShared>, u64> =
        ExtraKey::new(BedrockShared(()), &["metrics", "latencyMs"]);
    /// `usage.cacheDetails`: the cache writes by TTL.
    pub const CACHE_DETAILS: ExtraKey<Schema<BedrockShared>, Vec<CacheDetail>> =
        ExtraKey::new(BedrockShared(()), &["usage", "cacheDetails"]);
    /// `serviceTier.type`, the tier that served the request.
    pub const SERVICE_TIER: ExtraKey<Schema<BedrockShared>, String> =
        ExtraKey::new(BedrockShared(()), &["serviceTier", "type"]);
    /// `performanceConfig.latency`, the latency profile that served it.
    pub const PERFORMANCE_LATENCY: ExtraKey<Schema<BedrockShared>, String> =
        ExtraKey::new(BedrockShared(()), &["performanceConfig", "latency"]);
    /// `trace`: the guardrail and prompt-router traces, as Bedrock sent them.
    pub const TRACE: ExtraKey<Schema<BedrockShared>, Value> =
        ExtraKey::new(BedrockShared(()), &["trace"]);
    /// `trace.promptRouter.invokedModelId`: the model a prompt router chose.
    pub const INVOKED_MODEL_ID: ExtraKey<Schema<BedrockShared>, String> = ExtraKey::new(
        BedrockShared(()),
        &["trace", "promptRouter", "invokedModelId"],
    );
    /// `additionalModelResponseFields`: the fields
    /// [`ADDITIONAL_RESPONSE_FIELD_PATHS`](super::ADDITIONAL_RESPONSE_FIELD_PATHS)
    /// asked for.
    pub const ADDITIONAL_MODEL_RESPONSE_FIELDS: ExtraKey<Schema<BedrockShared>, Value> =
        ExtraKey::new(BedrockShared(()), &["additionalModelResponseFields"]);
}

/// One cache write of a reply.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct CacheDetail {
    /// `inputTokens` written.
    pub input_tokens: Option<u64>,
    /// `ttl` of the write (`5m`, `1h`).
    pub ttl: Option<String>,
}

#[cfg(test)]
mod tests;
