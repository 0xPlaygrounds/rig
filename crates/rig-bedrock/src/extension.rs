//! Bedrock Converse's typed request options and reply extras: the Converse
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
    MapOpt, Opt, OptionSchema, ProviderExtension, ReplyExtras, SHARED, Supports,
};
use rig_core::message::Api;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// The `aws_bedrock` provider: its key and [`BedrockExtras`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BedrockExt;

impl ProviderExtension for BedrockExt {
    const PROVIDER: &'static str = crate::completion::PROVIDER_NAME;
    type Extras = BedrockExtras;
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
pub const GUARDRAIL: Opt<BedrockShared, Guardrail> =
    Opt::new(BedrockShared(()), &["guardrailConfig"]);
/// `performanceConfig.latency`: the latency profile asked for.
pub const PERFORMANCE_LATENCY: Opt<BedrockShared, PerformanceLatency> =
    Opt::new(BedrockShared(()), &["performanceConfig", "latency"]);
/// `requestMetadata`: tags for invocation logs and cost allocation, at
/// most 16 pairs.
pub const REQUEST_METADATA: MapOpt<BedrockShared, String, String> =
    MapOpt::new(BedrockShared(()), &["requestMetadata"]);
/// `additionalModelResponseFieldPaths`: the JSON Pointers of the model's
/// own reply fields to return, at most 10.
pub const ADDITIONAL_RESPONSE_FIELD_PATHS: Opt<BedrockShared, Vec<String>> =
    Opt::new(BedrockShared(()), &["additionalModelResponseFieldPaths"]);
/// `additionalModelRequestFields.anthropic_beta`: the Anthropic betas
/// enabled for a Claude model.
pub const ANTHROPIC_BETA: Opt<BedrockShared, Vec<String>> = Opt::new(
    BedrockShared(()),
    &["additionalModelRequestFields", "anthropic_beta"],
);
/// `additionalModelRequestFields.top_k`: sample from the `top_k` most
/// likely tokens, the spelling Claude models read. Other model families
/// reject it.
pub const TOP_K: Opt<BedrockShared, u32> = Opt::new(
    BedrockShared(()),
    &["additionalModelRequestFields", "top_k"],
);

/// A [Bedrock guardrail](https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails.html)
/// to apply. An intervention ends the reply with
/// [`FinishReason::ContentFilter`](rig_core::completion::FinishReason::ContentFilter),
/// and [`BedrockExtras::trace`] holds the guardrail's trace when one was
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

/// The fields of a unary Converse reply Rig does not normalize. A field
/// the reply does not carry is `None`.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BedrockExtras {
    /// `stopReason`, as Bedrock spells it (`guardrail_intervened`, ...).
    pub stop_reason: Option<String>,
    /// `metrics.latencyMs`.
    pub latency_ms: Option<u64>,
    /// `usage.cacheDetails`: the cache writes by TTL.
    pub cache_details: Option<Vec<CacheDetail>>,
    /// `serviceTier.type`, the tier that served the request.
    pub service_tier: Option<String>,
    /// `performanceConfig.latency`, the latency profile that served it.
    pub performance_latency: Option<String>,
    /// `trace`: the guardrail and prompt-router traces, as Bedrock sent them.
    pub trace: Option<Value>,
    /// `trace.promptRouter.invokedModelId`: the model a prompt router chose.
    pub invoked_model_id: Option<String>,
    /// `additionalModelResponseFields`: the fields
    /// [`ADDITIONAL_RESPONSE_FIELD_PATHS`] asked for.
    pub additional_model_response_fields: Option<Value>,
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

/// The value at `pointer` in `raw`, or `None` when it is absent or `null`.
fn at<T: DeserializeOwned>(raw: &Value, pointer: &str) -> Result<Option<T>, serde_json::Error> {
    match raw.pointer(pointer) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => rig_core::json_utils::from_value(value).map(Some),
    }
}

impl ReplyExtras for BedrockExtras {
    fn from_reply(_api: &Api, raw: &Value) -> Result<Self, serde_json::Error> {
        Ok(Self {
            stop_reason: at(raw, "/stopReason")?,
            latency_ms: at(raw, "/metrics/latencyMs")?,
            cache_details: at(raw, "/usage/cacheDetails")?,
            service_tier: at(raw, "/serviceTier/type")?,
            performance_latency: at(raw, "/performanceConfig/latency")?,
            trace: at(raw, "/trace")?,
            invoked_model_id: at(raw, "/trace/promptRouter/invokedModelId")?,
            additional_model_response_fields: at(raw, "/additionalModelResponseFields")?,
        })
    }
}

#[cfg(test)]
mod tests;
