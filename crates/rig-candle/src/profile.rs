//! Model architectures, conversation protocols, and checkpoint validation profiles.
//!
//! ```
//! use rig_candle::ConversationProtocol;
//!
//! let protocol = ConversationProtocol::Qwen3;
//! ```

use std::collections::HashSet;

use candle_core::quantized::GgmlDType;
use serde::{Deserialize, Serialize};

use crate::{CandleError, CandleFault};

pub(crate) const BEGIN_OF_TEXT: &str = "<|begin_of_text|>";
pub(crate) const START_HEADER: &str = "<|start_header_id|>";
pub(crate) const END_HEADER: &str = "<|end_header_id|>";
pub(crate) const END_OF_TURN: &str = "<|eot_id|>";
pub(crate) const IM_START: &str = "<|im_start|>";
pub(crate) const IM_END: &str = "<|im_end|>";
pub(crate) const END_OF_TEXT: &str = "<|endoftext|>";
pub(crate) const SMOLLM2_DEFAULT_SYSTEM_PROMPT: &str =
    "You are a helpful AI assistant named SmolLM, trained by Hugging Face";

/// Explicit conversation and generated-output protocol selected from validated artifacts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConversationProtocol {
    /// Meta Llama 3 instruct control-token format.
    Llama3,
    /// Hugging Face SmolLM2 instruct (ChatML-style) format.
    SmolLm2,
    /// Qwen3 ChatML/Hermes tool-calling format.
    Qwen3,
}

/// Transformer architecture used to execute a loaded checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelArchitecture {
    /// Candle's Llama implementation, including compatible SmolLM2 checkpoints.
    Llama,
    /// Candle's Qwen3 implementation with per-head query/key normalization.
    Qwen3,
}

/// Quantized tensor encoding detected in a GGUF checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Quantization {
    /// Mixed GGUF tensors whose primary matrix encoding is Q4_K.
    Q4K,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ArtifactFormat {
    Safetensors,
    Gguf,
}

#[derive(Debug)]
pub(crate) struct ConfigIdentity {
    pub(crate) model_type: &'static str,
    pub(crate) architecture: &'static str,
    pub(crate) required: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TokenizerVocabulary {
    ModelCapacity,
    Exact(usize),
}

#[derive(Debug)]
pub(crate) struct GgufRequirements {
    pub(crate) rms_norm_eps: f64,
    pub(crate) rope_theta: f64,
    pub(crate) special_ids: Option<(u32, u32)>,
    pub(crate) file_type: u32,
    pub(crate) quantization_version: usize,
    pub(crate) metadata_strings: &'static [(&'static str, &'static str)],
    pub(crate) chat_template_markers: &'static [&'static str],
    pub(crate) allowed_tensor_dtypes: &'static [GgmlDType],
}

#[derive(Debug)]
pub(crate) struct ProfileDefinition {
    pub(crate) name: &'static str,
    pub(crate) architecture: ModelArchitecture,
    pub(crate) protocol: ConversationProtocol,
    pub(crate) artifact_format: ArtifactFormat,
    pub(crate) quantization: Option<Quantization>,
    pub(crate) config_identity: ConfigIdentity,
    pub(crate) tokenizer_tokens: &'static [&'static str],
    pub(crate) tokenizer_vocabulary: TokenizerVocabulary,
    pub(crate) start_token: &'static str,
    pub(crate) end_token: &'static str,
    pub(crate) context_limit_cap: Option<usize>,
    pub(crate) gguf: Option<GgufRequirements>,
}

const LLAMA3_PROFILE: ProfileDefinition = ProfileDefinition {
    name: "Llama 3 safetensors",
    architecture: ModelArchitecture::Llama,
    protocol: ConversationProtocol::Llama3,
    artifact_format: ArtifactFormat::Safetensors,
    quantization: None,
    config_identity: ConfigIdentity {
        model_type: "llama",
        architecture: "LlamaForCausalLM",
        required: false,
    },
    tokenizer_tokens: &[BEGIN_OF_TEXT, START_HEADER, END_HEADER, END_OF_TURN],
    tokenizer_vocabulary: TokenizerVocabulary::ModelCapacity,
    start_token: BEGIN_OF_TEXT,
    end_token: END_OF_TURN,
    context_limit_cap: None,
    gguf: None,
};

const SMOLLM2_PROFILE: ProfileDefinition = ProfileDefinition {
    name: "SmolLM2-360M-Instruct Q4_K_M GGUF",
    architecture: ModelArchitecture::Llama,
    protocol: ConversationProtocol::SmolLm2,
    artifact_format: ArtifactFormat::Gguf,
    quantization: Some(Quantization::Q4K),
    config_identity: ConfigIdentity {
        model_type: "llama",
        architecture: "LlamaForCausalLM",
        required: true,
    },
    tokenizer_tokens: &[IM_START, IM_END],
    tokenizer_vocabulary: TokenizerVocabulary::ModelCapacity,
    start_token: IM_START,
    end_token: IM_END,
    context_limit_cap: Some(4096),
    gguf: Some(GgufRequirements {
        rms_norm_eps: 1e-5,
        rope_theta: 100_000.0,
        special_ids: None,
        file_type: 15,
        quantization_version: 2,
        metadata_strings: &[
            ("general.basename", "smollm2"),
            ("tokenizer.ggml.model", "gpt2"),
            ("tokenizer.ggml.pre", "smollm"),
        ],
        chat_template_markers: &[],
        allowed_tensor_dtypes: &[
            GgmlDType::F32,
            GgmlDType::Q4K,
            GgmlDType::Q5_0,
            GgmlDType::Q6K,
            GgmlDType::Q8_0,
        ],
    }),
};

const QWEN3_PROFILE: ProfileDefinition = ProfileDefinition {
    name: "Qwen3-4B Q4_K_M GGUF",
    architecture: ModelArchitecture::Qwen3,
    protocol: ConversationProtocol::Qwen3,
    artifact_format: ArtifactFormat::Gguf,
    quantization: Some(Quantization::Q4K),
    config_identity: ConfigIdentity {
        model_type: "qwen3",
        architecture: "Qwen3ForCausalLM",
        required: true,
    },
    tokenizer_tokens: &[END_OF_TEXT, IM_START, IM_END],
    tokenizer_vocabulary: TokenizerVocabulary::Exact(151_669),
    start_token: END_OF_TEXT,
    end_token: IM_END,
    context_limit_cap: Some(4096),
    gguf: Some(GgufRequirements {
        rms_norm_eps: 1e-6,
        rope_theta: 1_000_000.0,
        special_ids: Some((151_643, 151_645)),
        file_type: 15,
        quantization_version: 2,
        metadata_strings: &[
            ("general.basename", "qwen3"),
            ("general.size_label", "4b"),
            ("general.finetune", "instruct-awq"),
            ("tokenizer.ggml.model", "gpt2"),
            ("tokenizer.ggml.pre", "qwen2"),
        ],
        chat_template_markers: &[
            "# Tools",
            "<tools></tools>",
            "<tool_call>",
            "<tool_response>",
            "enable_thinking",
        ],
        allowed_tensor_dtypes: &[GgmlDType::F32, GgmlDType::Q4K, GgmlDType::Q6K],
    }),
};

#[derive(Debug, Clone)]
pub(crate) struct ValidatedProfile {
    pub(crate) definition: &'static ProfileDefinition,
    pub(crate) vocab_size: usize,
    pub(crate) context_limit: usize,
    pub(crate) stop_tokens: HashSet<u32>,
}

impl ValidatedProfile {
    pub(crate) fn new(
        definition: &'static ProfileDefinition,
        vocab_size: usize,
        configured_context_limit: usize,
        stop_tokens: HashSet<u32>,
    ) -> Result<Self, CandleError> {
        if stop_tokens.is_empty() {
            return Err(CandleFault::InvalidTokenizer
                .because("unable to determine a valid EOS or model end-of-turn token"));
        }
        let context_limit = definition
            .context_limit_cap
            .map_or(configured_context_limit, |cap| {
                configured_context_limit.min(cap)
            });
        Ok(Self {
            definition,
            vocab_size,
            context_limit,
            stop_tokens,
        })
    }
}

impl ConversationProtocol {
    pub(crate) fn definition(self) -> &'static ProfileDefinition {
        match self {
            Self::Llama3 => &LLAMA3_PROFILE,
            Self::SmolLm2 => &SMOLLM2_PROFILE,
            Self::Qwen3 => &QWEN3_PROFILE,
        }
    }

    pub(crate) fn accepts_tools(self) -> bool {
        match self {
            Self::Llama3 | Self::SmolLm2 => false,
            Self::Qwen3 => true,
        }
    }
}

pub(crate) fn definition_for(
    protocol: ConversationProtocol,
    artifact_format: ArtifactFormat,
) -> Result<&'static ProfileDefinition, CandleError> {
    let definition = protocol.definition();
    if definition.artifact_format != artifact_format {
        return Err(CandleFault::UnsupportedModelFamily.because(format!(
            "{} requires {:?} artifacts",
            definition.name, definition.artifact_format
        )));
    }
    Ok(definition)
}

pub(crate) fn missing_special_token(token: &str) -> CandleError {
    CandleFault::InvalidTokenizer.because(format!(
        "missing required prompt-format special token `{token}`"
    ))
}

pub(crate) fn validate_token_id(
    token: &'static str,
    id: u32,
    vocab_size: usize,
) -> Result<(), CandleError> {
    if (id as usize) >= vocab_size {
        return Err(CandleError::ArtifactMismatch {
            artifact: token,
            reason: format!("token ID {id} is outside vocabulary size {vocab_size}"),
        });
    }
    Ok(())
}

pub(crate) fn validate_tokenizer_requirements(
    definition: &'static ProfileDefinition,
    tokenizer: &tokenizers::Tokenizer,
    vocab_size: usize,
    configured_context_limit: usize,
    configured_bos: Option<u32>,
    configured_eos: &[u32],
) -> Result<ValidatedProfile, CandleError> {
    let actual_vocabulary = tokenizer.get_vocab_size(true);
    match definition.tokenizer_vocabulary {
        TokenizerVocabulary::Exact(expected) if actual_vocabulary != expected => {
            return Err(CandleError::ArtifactMismatch {
                artifact: "tokenizer.json",
                reason: format!(
                    "{} requires {expected} defined tokenizer IDs within model capacity {vocab_size}, found {actual_vocabulary}",
                    definition.name
                ),
            });
        }
        TokenizerVocabulary::Exact(_) if actual_vocabulary <= vocab_size => {}
        TokenizerVocabulary::ModelCapacity if actual_vocabulary == vocab_size => {}
        _ => {
            return Err(CandleError::ArtifactMismatch {
                artifact: "tokenizer.json",
                reason: format!(
                    "vocabulary size {actual_vocabulary} does not match config.vocab_size {vocab_size}"
                ),
            });
        }
    }
    let token_id = |token: &'static str| {
        tokenizer
            .token_to_id(token)
            .ok_or_else(|| missing_special_token(token))
    };
    for &token in definition.tokenizer_tokens {
        validate_token_id(token, token_id(token)?, vocab_size)?;
        if !tokenizer.get_added_vocabulary().is_special_token(token) {
            return Err(CandleFault::InvalidTokenizer.because(format!(
                "token `{token}` must be registered as a special token"
            )));
        }
    }
    let start_id = token_id(definition.start_token)?;
    if configured_bos.is_some_and(|configured| configured != start_id) {
        return Err(CandleError::ArtifactMismatch {
            artifact: "bos_token_id",
            reason: format!(
                "configured BOS ID does not match '{}' ID {start_id}",
                definition.start_token
            ),
        });
    }
    let end_id = token_id(definition.end_token)?;
    if !configured_eos.is_empty() && !configured_eos.contains(&end_id) {
        return Err(CandleError::ArtifactMismatch {
            artifact: "eos_token_id",
            reason: format!(
                "configured EOS IDs do not contain '{}' ID {end_id}",
                definition.end_token
            ),
        });
    }
    let mut stops: HashSet<_> = configured_eos.iter().copied().collect();
    stops.insert(end_id);
    ValidatedProfile::new(definition, vocab_size, configured_context_limit, stops)
}

#[cfg(test)]
#[allow(clippy::panic_in_result_fn)]
mod tests;
