//! Artifact parsing and Candle weight loading.

use std::io::Cursor;
#[cfg(all(test, not(target_family = "wasm")))]
use std::sync::Arc;
use std::sync::Mutex;

use candle_core::quantized::gguf_file;
use candle_nn::VarBuilder;
use candle_transformers::models::llama::{Cache, Llama, LlamaConfig};
use candle_transformers::models::quantized_llama::ModelWeights as QuantizedLlama;
use candle_transformers::models::quantized_qwen3::ModelWeights as QuantizedQwen3;
use tokenizers::Tokenizer;

use crate::CandleError;
#[cfg(test)]
use crate::artifacts::ModelData;
use crate::artifacts::{GgufModelData, ModelArtifacts, require_nonempty};
use crate::generation::GenerationConfig;
use crate::profile::{
    ArtifactFormat, ConversationProtocol, ProfileDefinition, ValidatedProfile, definition_for,
    validate_identity, validate_tokenizer_requirements,
};
#[cfg(all(test, not(target_family = "wasm")))]
use crate::runtime::TestControl;
use crate::runtime::{ConcurrencyGate, RuntimeDevice};
use crate::validation::{
    ModelIdentity, Qwen3Config, detect_model_family, gguf_requirements, metadata_usize,
    validate_checkpoint, validate_family_config, validate_gguf_metadata, validate_gguf_tensors,
    validate_model_config, validate_qwen3_config, validate_qwen3_gguf_metadata,
    validate_qwen3_gguf_tensors, validate_tokenizer,
};

pub(crate) struct LoadedModel {
    /// The id replay names this checkpoint by ([`model_id`]).
    pub(crate) model_id: String,
    pub(crate) model: LoadedWeights,
    pub(crate) runtime: RuntimeDevice,
    pub(crate) tokenizer: Tokenizer,
    pub(crate) profile: ValidatedProfile,
    pub(crate) generation: GenerationConfig,
    pub(crate) concurrency: ConcurrencyGate,
    #[cfg(all(test, not(target_family = "wasm")))]
    pub(crate) test_control: Option<Arc<TestControl>>,
}

pub(crate) enum LoadedWeights {
    Safetensors {
        model: Llama,
        /// Precomputed empty KV cache carrying RoPE tables; cloned per request
        /// so trigonometry is computed once at load time.
        base_cache: Cache,
    },
    QuantizedLlama {
        template: QuantizedLlama,
        pool: Mutex<Vec<QuantizedLlama>>,
    },
    QuantizedQwen3 {
        template: QuantizedQwen3,
        pool: Mutex<Vec<QuantizedQwen3>>,
    },
}

pub(crate) enum ModelSource<'a> {
    Owned(ModelArtifacts),
    BorrowedGguf(GgufModelData<'a>),
}

impl From<ModelArtifacts> for ModelSource<'_> {
    fn from(artifacts: ModelArtifacts) -> Self {
        Self::Owned(artifacts)
    }
}

pub(crate) fn load_model_with_family<'a>(
    source: impl Into<ModelSource<'a>>,
    selected_family: Option<ConversationProtocol>,
    generation: GenerationConfig,
    concurrency: ConcurrencyGate,
) -> Result<LoadedModel, CandleError> {
    // Candle consumes the safetensors buffer, but reads GGUF in place.
    enum Weights<'a> {
        Safetensors(Vec<u8>),
        Gguf(&'a [u8]),
    }
    let source = source.into();
    let (config_bytes, tokenizer_bytes, weights) = match source {
        ModelSource::Owned(ModelArtifacts::Safetensors(crate::ModelData {
            ref config,
            ref tokenizer,
            weights,
        })) => (
            config.as_slice(),
            tokenizer.as_slice(),
            Weights::Safetensors(weights),
        ),
        ModelSource::Owned(ModelArtifacts::Gguf(ref data)) => (
            data.config.as_slice(),
            data.tokenizer.as_slice(),
            Weights::Gguf(&data.weights),
        ),
        ModelSource::BorrowedGguf(data) => {
            (data.config, data.tokenizer, Weights::Gguf(data.weights))
        }
    };
    require_nonempty(config_bytes, "config")?;
    require_nonempty(tokenizer_bytes, "tokenizer")?;
    let (bytes, artifact_format) = match &weights {
        Weights::Safetensors(bytes) => (bytes.as_slice(), ArtifactFormat::Safetensors),
        Weights::Gguf(bytes) => (*bytes, ArtifactFormat::Gguf),
    };
    require_nonempty(bytes, "weights")?;
    let runtime = RuntimeDevice::cpu();
    let identity: ModelIdentity = serde_json::from_slice(config_bytes)
        .map_err(|error| CandleError::Configuration(error.to_string()))?;
    let tokenizer = Tokenizer::from_bytes(tokenizer_bytes)
        .map_err(|error| CandleError::TokenizerLoading(error.to_string()))?;
    let qwen = &ConversationProtocol::Qwen3.definition().config_identity;
    let is_qwen3 = identity.model_type.as_deref() == Some(qwen.model_type)
        || identity
            .architectures
            .iter()
            .any(|architecture| architecture == qwen.architecture);
    let select = |detected| {
        if let Some(selected) = selected_family
            && selected != detected
        {
            return Err(CandleError::ModelFamilyMismatch { selected, detected });
        }
        definition_for(detected, artifact_format)
    };
    let (profile, model) = if is_qwen3 {
        let config: Qwen3Config = serde_json::from_slice(config_bytes)
            .map_err(|error| CandleError::Configuration(error.to_string()))?;
        let definition = select(ConversationProtocol::Qwen3)?;
        validate_qwen3_config(&config, definition)?;
        let stops = validate_tokenizer_requirements(
            definition,
            &tokenizer,
            config.vocab_size,
            Some(config.bos_token_id),
            &[config.eos_token_id],
        )?;
        let profile = ValidatedProfile::new(
            definition,
            config.vocab_size,
            config.max_position_embeddings,
            stops,
        )?;
        if cfg!(target_family = "wasm") {
            return Err(CandleError::UnsupportedModelFamily(
                "the validated Qwen3-4B profile is native-only because its runtime memory exceeds wasm32 linear-memory capacity; use SmolLM2 for WASM"
                    .to_string(),
            ));
        }
        let device = runtime.device();
        let load = || {
            let mut reader = Cursor::new(bytes);
            let content = read_gguf(&mut reader, definition)?;
            validate_qwen3_gguf_metadata(&content, &config, &tokenizer, definition)?;
            validate_qwen3_gguf_tensors(&content, &config, definition)?;
            QuantizedQwen3::from_gguf(content, &mut reader, device)
                .map_err(|error| CandleError::ModelLoading(error.to_string()))
        };
        #[cfg(not(target_family = "wasm"))]
        let model = device.with_context(load)?;
        #[cfg(target_family = "wasm")]
        let model = load()?;
        (
            profile,
            LoadedWeights::QuantizedQwen3 {
                template: model,
                pool: Mutex::default(),
            },
        )
    } else {
        let llama_config: LlamaConfig = serde_json::from_slice(config_bytes)
            .map_err(|error| CandleError::Configuration(error.to_string()))?;
        let config = llama_config.into_config(false);
        validate_model_config(&config)?;
        let definition = select(detect_model_family(&tokenizer)?)?;
        validate_identity(
            definition,
            identity.model_type.as_deref(),
            &identity.architectures,
        )?;
        validate_family_config(&identity, &config, definition)?;
        let stops = validate_tokenizer(&config, &tokenizer, definition)?;
        let profile = ValidatedProfile::new(
            definition,
            config.vocab_size,
            config.max_position_embeddings,
            stops,
        )?;
        let load = || -> Result<LoadedWeights, CandleError> {
            match weights {
                Weights::Safetensors(weights) => {
                    validate_checkpoint(&weights, &config)?;
                    let builder = VarBuilder::from_buffered_safetensors(
                        weights,
                        runtime.cache_dtype(),
                        runtime.device(),
                    )
                    .map_err(|error| CandleError::InvalidCheckpoint(error.to_string()))?;
                    let model = Llama::load(builder, &config)
                        .map_err(|error| CandleError::ModelLoading(error.to_string()))?;
                    let base_cache =
                        Cache::new(true, runtime.cache_dtype(), &config, runtime.device())
                            .map_err(|error| CandleError::ModelLoading(error.to_string()))?;
                    Ok(LoadedWeights::Safetensors { model, base_cache })
                }
                Weights::Gguf(bytes) => {
                    let mut reader = Cursor::new(bytes);
                    let content = read_gguf(&mut reader, definition)?;
                    validate_gguf_metadata(&content, &config, &tokenizer, definition)?;
                    validate_gguf_tensors(&content, &config, definition)?;
                    let template =
                        QuantizedLlama::from_gguf(content, &mut reader, runtime.device())
                            .map_err(|error| CandleError::ModelLoading(error.to_string()))?;
                    Ok(LoadedWeights::QuantizedLlama {
                        template,
                        pool: Mutex::default(),
                    })
                }
            }
        };
        #[cfg(not(target_family = "wasm"))]
        let model = runtime.device().with_context(load)?;
        #[cfg(target_family = "wasm")]
        let model = load()?;
        (profile, model)
    };
    Ok(LoadedModel {
        model_id: model_id(profile.definition.protocol, config_bytes, tokenizer_bytes),
        model,
        runtime,
        tokenizer,
        profile,
        generation,
        concurrency,
        #[cfg(all(test, not(target_family = "wasm")))]
        test_control: None,
    })
}

/// The id a loaded checkpoint goes by: its protocol and a 64-bit FNV-1a
/// digest of its config and tokenizer. It is stored in every turn's origin,
/// so it must not change across builds; the weights are not hashed, so
/// checkpoints that share both files are one model to replay.
pub(crate) fn model_id(protocol: ConversationProtocol, config: &[u8], tokenizer: &[u8]) -> String {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let digest = config
        .iter()
        .chain(&[0])
        .chain(tokenizer)
        .fold(OFFSET, |hash, byte| {
            (hash ^ u64::from(*byte)).wrapping_mul(PRIME)
        });
    let protocol = match protocol {
        ConversationProtocol::Llama3 => "llama3",
        ConversationProtocol::SmolLm2 => "smollm2",
        ConversationProtocol::Qwen3 => "qwen3",
    };
    format!("{protocol}-{digest:016x}")
}

#[cfg(test)]
pub(crate) fn load_model(
    data: ModelData,
    generation: GenerationConfig,
    max_concurrent_requests: usize,
) -> Result<LoadedModel, CandleError> {
    let concurrency = ConcurrencyGate::new(max_concurrent_requests)?;
    load_model_with_family(
        ModelArtifacts::Safetensors(data),
        None,
        generation,
        concurrency,
    )
}

fn read_gguf(
    reader: &mut Cursor<&[u8]>,
    definition: &ProfileDefinition,
) -> Result<gguf_file::Content, CandleError> {
    let content = gguf_file::Content::read(reader)
        .map_err(|error| CandleError::InvalidQuantizedCheckpoint(error.to_string()))?;
    let expected_architecture = definition.config_identity.model_type;
    match content.metadata.get("general.architecture") {
        Some(gguf_file::Value::String(architecture)) if architecture == expected_architecture => {}
        Some(value) => {
            return Err(CandleError::InvalidQuantizedCheckpoint(format!(
                "general.architecture must be `{expected_architecture}`, found {value:?}"
            )));
        }
        None => {
            return Err(CandleError::InvalidQuantizedCheckpoint(
                "missing general.architecture metadata".to_string(),
            ));
        }
    }
    let requirements = gguf_requirements(definition)?;
    match content.metadata.get("general.file_type") {
        // Q4_K_M legitimately uses auxiliary F32/Q5/Q6/Q8 encodings for
        // selected tensors; per-tensor validation below enforces that mix.
        Some(gguf_file::Value::U32(actual)) if *actual == requirements.file_type => {}
        Some(value) => {
            return Err(CandleError::UnsupportedQuantization(format!(
                "general.file_type must identify Q4_K_M ({}), found {value:?}",
                requirements.file_type
            )));
        }
        None => {
            return Err(CandleError::InvalidQuantizedCheckpoint(
                "missing general.file_type metadata".to_string(),
            ));
        }
    }
    if metadata_usize(&content, "general.quantization_version")?
        != requirements.quantization_version
    {
        return Err(CandleError::UnsupportedQuantization(format!(
            "Q4_K_M checkpoint must use GGML quantization version {}",
            requirements.quantization_version
        )));
    }
    Ok(content)
}
