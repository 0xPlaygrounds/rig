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

use crate::CandleError;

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

#[derive(Debug)]
pub(crate) struct ConfigRequirements {
    pub(crate) hidden_act: Option<&'static str>,
    pub(crate) attention_bias: Option<bool>,
    pub(crate) mlp_bias: Option<bool>,
    pub(crate) rope_interleaved: Option<bool>,
    pub(crate) tie_word_embeddings: Option<bool>,
    pub(crate) rms_norm_eps: Option<f64>,
    pub(crate) rope_theta: Option<f64>,
    pub(crate) bos_token_id: Option<u32>,
    pub(crate) eos_token_id: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TokenizerVocabulary {
    ModelCapacity,
    Exact(usize),
}

#[derive(Debug)]
pub(crate) struct GgufRequirements {
    pub(crate) file_type: u32,
    pub(crate) quantization_version: usize,
    pub(crate) metadata_strings: &'static [(&'static str, &'static str)],
    pub(crate) chat_template_markers: &'static [&'static str],
    pub(crate) allowed_tensor_dtypes: &'static [GgmlDType],
    pub(crate) token_embedding_dtypes: &'static [GgmlDType],
    pub(crate) norm_dtypes: &'static [GgmlDType],
    pub(crate) matrix_dtypes: &'static [GgmlDType],
    pub(crate) mixed_matrix_dtypes: &'static [GgmlDType],
    pub(crate) tensors_per_layer: Option<usize>,
}

#[derive(Debug)]
pub(crate) struct ProfileDefinition {
    pub(crate) name: &'static str,
    pub(crate) architecture: ModelArchitecture,
    pub(crate) protocol: ConversationProtocol,
    pub(crate) artifact_format: ArtifactFormat,
    pub(crate) quantization: Option<Quantization>,
    pub(crate) config_identity: ConfigIdentity,
    pub(crate) config_dimensions: &'static [(&'static str, usize)],
    pub(crate) config_requirements: ConfigRequirements,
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
    config_dimensions: &[],
    config_requirements: ConfigRequirements {
        hidden_act: None,
        attention_bias: None,
        mlp_bias: None,
        rope_interleaved: None,
        tie_word_embeddings: None,
        rms_norm_eps: None,
        rope_theta: None,
        bos_token_id: None,
        eos_token_id: None,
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
    config_dimensions: &[
        ("hidden_size", 960),
        ("intermediate_size", 2560),
        ("vocab_size", 49_152),
        ("num_hidden_layers", 32),
        ("num_attention_heads", 15),
        ("num_key_value_heads", 5),
        ("max_position_embeddings", 8192),
    ],
    config_requirements: ConfigRequirements {
        hidden_act: Some("silu"),
        attention_bias: Some(false),
        mlp_bias: Some(false),
        rope_interleaved: Some(false),
        tie_word_embeddings: Some(true),
        rms_norm_eps: Some(1e-5),
        rope_theta: Some(100_000.0),
        bos_token_id: None,
        eos_token_id: None,
    },
    tokenizer_tokens: &[IM_START, IM_END],
    tokenizer_vocabulary: TokenizerVocabulary::ModelCapacity,
    start_token: IM_START,
    end_token: IM_END,
    context_limit_cap: Some(4096),
    gguf: Some(GgufRequirements {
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
        token_embedding_dtypes: &[],
        norm_dtypes: &[],
        matrix_dtypes: &[],
        mixed_matrix_dtypes: &[],
        tensors_per_layer: None,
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
    config_dimensions: &[
        ("hidden_size", 2560),
        ("intermediate_size", 9728),
        ("num_hidden_layers", 36),
        ("num_attention_heads", 32),
        ("num_key_value_heads", 8),
        ("head_dim", 128),
        ("max_position_embeddings", 40_960),
        ("vocab_size", 151_936),
    ],
    config_requirements: ConfigRequirements {
        hidden_act: Some("silu"),
        attention_bias: Some(false),
        mlp_bias: None,
        rope_interleaved: None,
        tie_word_embeddings: Some(true),
        rms_norm_eps: Some(1e-6),
        rope_theta: Some(1_000_000.0),
        bos_token_id: Some(151_643),
        eos_token_id: Some(151_645),
    },
    tokenizer_tokens: &[END_OF_TEXT, IM_START, IM_END],
    tokenizer_vocabulary: TokenizerVocabulary::Exact(151_669),
    start_token: END_OF_TEXT,
    end_token: IM_END,
    context_limit_cap: Some(4096),
    gguf: Some(GgufRequirements {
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
        token_embedding_dtypes: &[GgmlDType::Q6K],
        norm_dtypes: &[GgmlDType::F32],
        matrix_dtypes: &[GgmlDType::Q4K],
        mixed_matrix_dtypes: &[GgmlDType::Q4K, GgmlDType::Q6K],
        tensors_per_layer: Some(11),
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
            return Err(CandleError::MissingStopToken);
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
        return Err(CandleError::UnsupportedModelFamily(format!(
            "{} requires {:?} artifacts",
            definition.name, definition.artifact_format
        )));
    }
    Ok(definition)
}

pub(crate) fn validate_identity(
    definition: &ProfileDefinition,
    model_type: Option<&str>,
    architectures: &[String],
) -> Result<(), CandleError> {
    let expected = &definition.config_identity;
    let model_type_mismatch = model_type
        .is_some_and(|model_type| model_type != expected.model_type)
        || (expected.required && model_type.is_none());
    let architecture_mismatch = (!architectures.is_empty()
        && !architectures
            .iter()
            .any(|architecture| architecture == expected.architecture))
        || (expected.required && architectures.is_empty());
    if model_type_mismatch || architecture_mismatch {
        return Err(CandleError::UnsupportedModelFamily(format!(
            "{} requires model_type `{}` and architecture `{}`",
            definition.name, expected.model_type, expected.architecture
        )));
    }
    Ok(())
}

pub(crate) fn validate_dimensions(
    definition: &ProfileDefinition,
    actual: &[(&'static str, usize)],
) -> Result<(), CandleError> {
    for &(field, expected) in definition.config_dimensions {
        let (_, value) = actual
            .iter()
            .find(|(name, _)| *name == field)
            .ok_or_else(|| {
                CandleError::Configuration(format!("internal profile validation omitted `{field}`"))
            })?;
        if *value != expected {
            return Err(CandleError::ArtifactMismatch {
                artifact: "config.json",
                reason: format!(
                    "{} requires {field}={expected}, found {value}",
                    definition.name
                ),
            });
        }
    }
    Ok(())
}

pub(crate) struct ConfigValues<'a> {
    pub(crate) hidden_act: Option<&'a str>,
    pub(crate) attention_bias: Option<bool>,
    pub(crate) mlp_bias: Option<bool>,
    pub(crate) rope_interleaved: Option<bool>,
    pub(crate) tie_word_embeddings: bool,
    pub(crate) rms_norm_eps: f64,
    pub(crate) rope_theta: f64,
    pub(crate) bos_token_id: Option<u32>,
    pub(crate) eos_token_id: Option<u32>,
}

pub(crate) fn validate_config_requirements(
    definition: &ProfileDefinition,
    actual: &ConfigValues<'_>,
) -> Result<(), CandleError> {
    fn mismatch<T: PartialEq>(required: Option<T>, actual: Option<T>) -> bool {
        required.is_some() && required != actual
    }
    let expected = &definition.config_requirements;
    if mismatch(expected.hidden_act, actual.hidden_act)
        || mismatch(expected.attention_bias, actual.attention_bias)
        || mismatch(expected.mlp_bias, actual.mlp_bias)
        || mismatch(expected.rope_interleaved, actual.rope_interleaved)
        || mismatch(
            expected.tie_word_embeddings,
            Some(actual.tie_word_embeddings),
        )
        || expected
            .rms_norm_eps
            .is_some_and(|value| (actual.rms_norm_eps - value).abs() > f64::EPSILON)
        || expected
            .rope_theta
            .is_some_and(|value| (actual.rope_theta - value).abs() > f64::EPSILON)
        || mismatch(expected.bos_token_id, actual.bos_token_id)
        || mismatch(expected.eos_token_id, actual.eos_token_id)
    {
        return Err(CandleError::ArtifactMismatch {
            artifact: "config.json",
            reason: format!(
                "{} configuration invariants do not match its validated profile",
                definition.name
            ),
        });
    }
    Ok(())
}

pub(crate) fn validate_token_id(
    token: &str,
    id: u32,
    vocab_size: usize,
) -> Result<(), CandleError> {
    if (id as usize) >= vocab_size {
        return Err(CandleError::TokenIdOutOfRange {
            token: token.to_string(),
            id,
            vocab_size,
        });
    }
    Ok(())
}

pub(crate) fn validate_tokenizer_requirements(
    definition: &ProfileDefinition,
    tokenizer: &tokenizers::Tokenizer,
    vocab_size: usize,
    configured_bos: Option<u32>,
    configured_eos: &[u32],
) -> Result<HashSet<u32>, CandleError> {
    let actual_vocabulary = tokenizer.get_vocab_size(true);
    match definition.tokenizer_vocabulary {
        TokenizerVocabulary::ModelCapacity if actual_vocabulary != vocab_size => {
            return Err(CandleError::TokenizerVocabularyMismatch {
                expected: vocab_size,
                actual: actual_vocabulary,
            });
        }
        TokenizerVocabulary::Exact(expected) if actual_vocabulary != expected => {
            return Err(CandleError::ArtifactMismatch {
                artifact: "tokenizer.json",
                reason: format!(
                    "{} requires {expected} defined tokenizer IDs within model capacity {vocab_size}, found {actual_vocabulary}",
                    definition.name
                ),
            });
        }
        _ if actual_vocabulary > vocab_size => {
            return Err(CandleError::TokenizerVocabularyMismatch {
                expected: vocab_size,
                actual: actual_vocabulary,
            });
        }
        _ => {}
    }
    let token_id = |token: &'static str| {
        tokenizer
            .token_to_id(token)
            .ok_or(CandleError::MissingSpecialToken { token })
    };
    for &token in definition.tokenizer_tokens {
        validate_token_id(token, token_id(token)?, vocab_size)?;
        if !tokenizer.get_added_vocabulary().is_special_token(token) {
            return Err(CandleError::SpecialTokenNotMarked { token });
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
    Ok(stops)
}

#[cfg(test)]
#[allow(clippy::panic_in_result_fn)]
mod tests;
