//! Local inference errors, finish reasons, and response metadata.
//!
//! ```
//! use rig_candle::FinishReason;
//!
//! assert_eq!(serde_json::to_string(&FinishReason::Eos)?, "\"eos\"");
//! # Ok::<(), serde_json::Error>(())
//! ```

use std::borrow::Cow;
use std::error::Error;
use std::sync::Arc;

use rig_core::completion::Usage;
use rig_core::error::ProviderError;
use serde::{Deserialize, Serialize};

use crate::profile::ConversationProtocol;
use crate::runtime::MAX_CONCURRENT_REQUESTS;

/// What failed in a [`CandleError::Failed`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, thiserror::Error, PartialEq, Eq, Hash)]
pub enum CandleFault {
    /// The model configuration cannot be parsed.
    #[error("invalid model configuration")]
    Configuration,
    /// The tokenizer cannot be loaded, or lacks a token its prompt format needs.
    #[error("invalid tokenizer")]
    InvalidTokenizer,
    /// The artifacts belong to no supported model family.
    #[error("unsupported model family")]
    UnsupportedModelFamily,
    /// The safetensors checkpoint is malformed or does not fit the configuration.
    #[error("invalid or incompatible safetensors checkpoint")]
    InvalidCheckpoint,
    /// The GGUF checkpoint is malformed or does not fit the configuration.
    #[error("invalid or incompatible GGUF checkpoint")]
    InvalidQuantizedCheckpoint,
    /// The GGUF checkpoint uses a quantization outside the supported mix.
    #[error("unsupported GGUF quantization")]
    UnsupportedQuantization,
    /// Candle could not load the model tensors.
    #[error("Candle model loading failed")]
    ModelLoading,
    /// The tokenizer could not encode the rendered prompt.
    #[error("tokenizer encoding failed")]
    TokenizerEncoding,
    /// The tokenizer could not decode the generated tokens.
    #[error("tokenizer decoding failed")]
    TokenizerDecoding,
    /// Candle inference failed.
    #[error("Candle inference failed")]
    Inference,
    /// A native blocking task panicked or was aborted.
    #[error("Candle blocking task failed")]
    BlockingTask,
    /// A generation setting is out of range or unknown.
    #[error("invalid generation setting")]
    InvalidGeneration,
    /// A pose frame's size or pixel buffer is invalid, or a request has no
    /// frames.
    #[error("invalid image")]
    InvalidImage,
    /// A pose model setting is out of range.
    #[error("invalid pose setting")]
    InvalidPoseSetting,
    /// A message holds content the text-only prompt renderer cannot represent.
    #[error("unsupported prompt content")]
    UnsupportedPromptContent,
    /// The request uses a feature outside the selected local-model protocol.
    #[error("unsupported Candle request feature")]
    UnsupportedFeature,
    /// A generated tool call is malformed, or a call and its result in the
    /// history do not match.
    #[error("malformed Qwen3 tool call")]
    MalformedToolCall,
    /// The tool choice cannot be met, or the generated reply does not meet it.
    #[error("Qwen3 tool-choice violation")]
    ToolChoiceViolation,
}

impl CandleFault {
    /// The failure, described by `detail`.
    pub(crate) fn because(self, detail: impl Into<Cow<'static, str>>) -> CandleError {
        CandleError::Failed {
            fault: self,
            detail: detail.into(),
            cause: None,
        }
    }

    /// The failure `cause` made, described by it.
    pub(crate) fn caused_by(self, cause: impl Into<Box<dyn Error + Send + Sync>>) -> CandleError {
        let cause = cause.into();
        CandleError::Failed {
            fault: self,
            detail: cause.to_string().into(),
            cause: Some(Arc::new(cause)),
        }
    }
}

/// Why a local Candle completion or pose estimation failed.
#[derive(Debug, thiserror::Error, Clone)]
pub enum CandleError {
    /// A step failed in a way only `fault` tells apart.
    #[error("{fault}: {detail}")]
    Failed {
        /// What failed.
        fault: CandleFault,
        /// The same for a person, with the text of the cause.
        detail: Cow<'static, str>,
        /// The error of the library that found it.
        #[source]
        cause: Option<Arc<Box<dyn Error + Send + Sync>>>,
    },
    /// A required artifact buffer was empty.
    #[error("the {artifact} buffer is empty")]
    EmptyBuffer { artifact: &'static str },
    /// A parsed configuration field is incompatible with Candle's Llama implementation.
    #[error("invalid model configuration field `{field}`: {reason}")]
    InvalidConfigurationValue {
        /// Configuration field name.
        field: &'static str,
        /// Explanation of the invalid value or relationship.
        reason: String,
    },
    /// An explicitly selected model family disagrees with validated artifacts.
    #[error("selected model family {selected:?} does not match detected family {detected:?}")]
    ModelFamilyMismatch {
        /// Family requested by the caller.
        selected: ConversationProtocol,
        /// Family detected from the tokenizer.
        detected: ConversationProtocol,
    },
    /// Independently supplied model artifacts disagree with one another.
    #[error("{artifact} does not match the selected model artifacts: {reason}")]
    ArtifactMismatch {
        /// Artifact or metadata field that disagreed.
        artifact: &'static str,
        /// Human-readable mismatch details.
        reason: String,
    },
    /// Caller-controlled content contains a delimiter reserved by the selected chat template.
    #[error("{field} contains reserved protocol marker `{marker}`")]
    ReservedProtocolMarker {
        /// Kind of prompt content containing the marker.
        field: &'static str,
        /// Structural delimiter that was rejected.
        marker: &'static str,
    },
    /// The prompt fills or exceeds the context window, leaving no capacity for
    /// generation.
    #[error(
        "prompt length {prompt_tokens} leaves no generation capacity in context limit {context_limit}"
    )]
    PromptTooLong {
        /// Number of prompt tokens.
        prompt_tokens: usize,
        /// Configured model context limit.
        context_limit: usize,
    },
    /// The inference concurrency limit is zero or above the runtime maximum.
    #[error("max_concurrent_requests must be between 1 and {MAX_CONCURRENT_REQUESTS} inclusive")]
    InvalidConcurrencyLimit,
    /// The native inference admission controller was closed unexpectedly.
    #[error("Candle inference concurrency controller is closed")]
    ConcurrencyControllerClosed,
    /// Local inference was cooperatively cancelled, or its stream dropped.
    #[error("Candle inference was cancelled")]
    Cancelled,
    /// A tool definition cannot be represented safely by the selected protocol.
    #[error("invalid tool definition `{tool}`: {reason}")]
    InvalidToolDefinition {
        /// Tool name, or a placeholder when the name itself is invalid.
        tool: String,
        /// Validation failure.
        reason: String,
    },
}

impl CandleError {
    /// What failed, for a [`Self::Failed`].
    pub fn fault(&self) -> Option<CandleFault> {
        match self {
            Self::Failed { fault, .. } => Some(*fault),
            _ => None,
        }
    }
}

impl From<CandleError> for ProviderError {
    fn from(error: CandleError) -> Self {
        ProviderError::provider(error)
    }
}

/// The reason local generation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    /// A configured EOS or family-specific end-of-turn token was sampled.
    Eos,
    /// The configured maximum output length was reached.
    MaxTokens,
}

/// Serializable details returned alongside a Rig completion response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandleCompletionResponse {
    /// Decoded generated text, excluding the prompt and stop token.
    pub text: String,
    /// Number of encoded prompt tokens.
    pub prompt_tokens: u64,
    /// Number of sampled output tokens, including an EOS token when sampled.
    pub generated_tokens: u64,
    /// Maximum output tokens selected by request/default precedence before context clamping.
    pub requested_max_tokens: u64,
    /// Maximum output tokens available after applying the model context limit.
    pub effective_max_tokens: u64,
    /// Why generation ended.
    pub finish_reason: FinishReason,
    /// Time spent preparing the prompt tensor and running its initial forward pass.
    pub prefill_duration_ms: u64,
    /// Time from generation start until the first sampled token, in milliseconds.
    pub time_to_first_token_ms: Option<u64>,
    /// Total time spent in prefill and token generation, in milliseconds.
    pub generation_duration_ms: u64,
    /// Generated tokens per second when the measured duration is nonzero.
    pub tokens_per_second: Option<f64>,
}

/// Stable descriptor name reported on normalized responses from this crate.
pub const PROVIDER_NAME: &str = "candle";

impl From<&CandleCompletionResponse> for Usage {
    fn from(response: &CandleCompletionResponse) -> Self {
        Usage::new()
            .input_tokens(response.prompt_tokens)
            .output_tokens(response.generated_tokens)
            .total_tokens(
                response
                    .prompt_tokens
                    .saturating_add(response.generated_tokens),
            )
    }
}

impl From<FinishReason> for rig_core::completion::FinishReason {
    fn from(reason: FinishReason) -> Self {
        match reason {
            // A sampled EOS token is the local equivalent of a natural stop;
            // `reconcile_with_output` promotes it to `ToolCalls` when the
            // protocol parsed tool calls out of the generated text.
            FinishReason::Eos => rig_core::completion::FinishReason::Stop,
            FinishReason::MaxTokens => rig_core::completion::FinishReason::Length,
        }
    }
}
