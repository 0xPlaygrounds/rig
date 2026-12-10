//! Artifact parsing and Candle weight loading.

use std::collections::HashSet;
#[cfg(all(test, not(target_family = "wasm")))]
use std::sync::Arc;
use std::sync::Mutex;

use candle_core::Device;
use candle_core::quantized::gguf_file;
use candle_nn::VarBuilder;
use candle_transformers::models::llama::{Cache, Config, Llama, LlamaConfig};
use candle_transformers::models::quantized_llama::ModelWeights as QuantizedLlama;
use candle_transformers::models::quantized_qwen3::ModelWeights as QuantizedQwen3;
use tokenizers::Tokenizer;

use crate::CandleError;
#[cfg(test)]
use crate::artifacts::ModelData;
use crate::artifacts::{GgufModelData, ModelArtifacts, require_nonempty};
use crate::generation::GenerationConfig;
#[cfg(target_family = "wasm")]
use crate::profile::ModelArchitecture;
use crate::profile::{
    ArtifactFormat, ConversationProtocol, ValidatedProfile, definition_for, validate_identity,
    validate_tokenizer_requirements,
};
#[cfg(all(test, not(target_family = "wasm")))]
use crate::runtime::TestControl;
use crate::runtime::{ConcurrencyGate, RuntimeDevice};
use crate::validation::{
    ModelIdentity, Qwen3Config, detect_model_family, metadata_usize, resolve_stop_tokens,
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

struct PreparedModel {
    model_id: String,
    profile: ValidatedProfile,
    tokenizer: Tokenizer,
    backend: PreparedBackend,
}

/// The weight loader a prepared profile selected, with the configuration it
/// loads from.
enum PreparedBackend {
    LlamaSafetensors(Config),
    LlamaGguf(Config),
    Qwen3Gguf(Qwen3Config),
}

pub(crate) fn load_model_with_family(
    artifacts: ModelArtifacts,
    selected_family: Option<ConversationProtocol>,
    generation: GenerationConfig,
    concurrency: ConcurrencyGate,
) -> Result<LoadedModel, CandleError> {
    let data = match artifacts {
        ModelArtifacts::Safetensors(data) => data,
        ModelArtifacts::Gguf(data) => {
            return load_gguf_model(
                GgufModelData {
                    config: &data.config,
                    tokenizer: &data.tokenizer,
                    weights: &data.weights,
                },
                selected_family,
                generation,
                concurrency,
            );
        }
    };
    require_nonempty(&data.config, "config")?;
    require_nonempty(&data.tokenizer, "tokenizer")?;
    require_nonempty(&data.weights, "weights")?;

    let prepared = prepare_model(
        &data.config,
        &data.tokenizer,
        selected_family,
        ArtifactFormat::Safetensors,
    )?;
    let PreparedBackend::LlamaSafetensors(config) = prepared.backend else {
        return Err(CandleError::UnsupportedModelFamily(
            "a GGUF profile cannot be loaded from safetensors artifacts".to_string(),
        ));
    };

    let runtime = RuntimeDevice::cpu();
    validate_checkpoint(&data.weights, &config)?;
    let load = || {
        let builder = VarBuilder::from_buffered_safetensors(
            data.weights,
            runtime.cache_dtype(),
            runtime.device(),
        )
        .map_err(|error| CandleError::InvalidCheckpoint(error.to_string()))?;
        let model = Llama::load(builder, &config)
            .map_err(|error| CandleError::ModelLoading(error.to_string()))?;
        let base_cache = Cache::new(true, runtime.cache_dtype(), &config, runtime.device())
            .map_err(|error| CandleError::ModelLoading(error.to_string()))?;
        Ok((model, base_cache))
    };
    #[cfg(not(target_family = "wasm"))]
    let (model, base_cache) = runtime.device().with_context(load)?;
    #[cfg(target_family = "wasm")]
    let (model, base_cache) = load()?;

    Ok(LoadedModel {
        model_id: prepared.model_id,
        model: LoadedWeights::Safetensors { model, base_cache },
        runtime,
        tokenizer: prepared.tokenizer,
        profile: prepared.profile,
        generation,
        concurrency,
        #[cfg(all(test, not(target_family = "wasm")))]
        test_control: None,
    })
}

pub(crate) fn load_gguf_model(
    data: GgufModelData<'_>,
    selected_family: Option<ConversationProtocol>,
    generation: GenerationConfig,
    concurrency: ConcurrencyGate,
) -> Result<LoadedModel, CandleError> {
    require_nonempty(data.config, "config")?;
    require_nonempty(data.tokenizer, "tokenizer")?;
    require_nonempty(data.weights, "weights")?;
    let prepared = prepare_model(
        data.config,
        data.tokenizer,
        selected_family,
        ArtifactFormat::Gguf,
    )?;
    #[cfg(target_family = "wasm")]
    if prepared.profile.definition.architecture == ModelArchitecture::Qwen3 {
        return Err(CandleError::UnsupportedModelFamily(
            "the validated Qwen3-4B profile is native-only because its runtime memory exceeds wasm32 linear-memory capacity; use SmolLM2 for WASM"
                .to_string(),
        ));
    }
    let runtime = RuntimeDevice::cpu();
    let load = || load_gguf(data.weights, &prepared, runtime.device());
    #[cfg(not(target_family = "wasm"))]
    let model = runtime.device().with_context(load)?;
    #[cfg(target_family = "wasm")]
    let model = load()?;
    Ok(LoadedModel {
        model_id: prepared.model_id,
        model,
        runtime,
        tokenizer: prepared.tokenizer,
        profile: prepared.profile,
        generation,
        concurrency,
        #[cfg(all(test, not(target_family = "wasm")))]
        test_control: None,
    })
}

fn prepare_model(
    config_bytes: &[u8],
    tokenizer_bytes: &[u8],
    selected_family: Option<ConversationProtocol>,
    artifact_format: ArtifactFormat,
) -> Result<PreparedModel, CandleError> {
    let identity: ModelIdentity = serde_json::from_slice(config_bytes)
        .map_err(|error| CandleError::Configuration(error.to_string()))?;
    let tokenizer = Tokenizer::from_bytes(tokenizer_bytes)
        .map_err(|error| CandleError::TokenizerLoading(error.to_string()))?;
    let is_qwen3 = identity.model_type.as_deref() == Some("qwen3")
        || identity
            .architectures
            .iter()
            .any(|architecture| architecture == "Qwen3ForCausalLM");
    if is_qwen3 {
        let config: Qwen3Config = serde_json::from_slice(config_bytes)
            .map_err(|error| CandleError::Configuration(error.to_string()))?;
        let detected_family = ConversationProtocol::Qwen3;
        if let Some(selected) = selected_family
            && selected != detected_family
        {
            return Err(CandleError::ModelFamilyMismatch {
                selected,
                detected: detected_family,
            });
        }
        let definition = definition_for(detected_family, artifact_format)?;
        validate_qwen3_config(&config, definition)?;
        validate_identity(
            definition,
            Some(config.model_type.as_str()),
            &config.architectures,
        )?;
        validate_tokenizer_requirements(
            definition,
            &tokenizer,
            config.vocab_size,
            Some(config.bos_token_id),
            &[config.eos_token_id],
        )?;
        let mut stop_tokens = HashSet::new();
        stop_tokens.insert(config.eos_token_id);
        return Ok(PreparedModel {
            model_id: model_id(detected_family, config_bytes, tokenizer_bytes),
            profile: ValidatedProfile::new(
                definition,
                config.vocab_size,
                config.max_position_embeddings,
                stop_tokens,
            )?,
            tokenizer,
            backend: PreparedBackend::Qwen3Gguf(config),
        });
    }

    let llama_config: LlamaConfig = serde_json::from_slice(config_bytes)
        .map_err(|error| CandleError::Configuration(error.to_string()))?;
    let config = llama_config.into_config(false);
    validate_model_config(&config)?;
    let detected_family = detect_model_family(&tokenizer)?;
    if let Some(selected) = selected_family
        && selected != detected_family
    {
        return Err(CandleError::ModelFamilyMismatch {
            selected,
            detected: detected_family,
        });
    }
    let definition = definition_for(detected_family, artifact_format)?;
    validate_identity(
        definition,
        identity.model_type.as_deref(),
        &identity.architectures,
    )?;
    validate_family_config(config_bytes, &config, definition)?;
    validate_tokenizer(&config, &tokenizer, definition)?;
    let stop_tokens = resolve_stop_tokens(&config, &tokenizer, definition)?;
    Ok(PreparedModel {
        model_id: model_id(detected_family, config_bytes, tokenizer_bytes),
        profile: ValidatedProfile::new(
            definition,
            config.vocab_size,
            config.max_position_embeddings,
            stop_tokens,
        )?,
        tokenizer,
        backend: match artifact_format {
            ArtifactFormat::Safetensors => PreparedBackend::LlamaSafetensors(config),
            ArtifactFormat::Gguf => PreparedBackend::LlamaGguf(config),
        },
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

fn load_gguf(
    weights: &[u8],
    prepared: &PreparedModel,
    device: &Device,
) -> Result<LoadedWeights, CandleError> {
    let mut reader = std::io::Cursor::new(weights);
    let content = gguf_file::Content::read(&mut reader)
        .map_err(|error| CandleError::InvalidQuantizedCheckpoint(error.to_string()))?;
    let definition = prepared.profile.definition;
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
    let requirements = definition.gguf.as_ref().ok_or_else(|| {
        CandleError::UnsupportedModelFamily(format!(
            "{} does not support GGUF artifacts",
            definition.name
        ))
    })?;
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
    match &prepared.backend {
        PreparedBackend::LlamaGguf(config) => {
            validate_gguf_metadata(&content, config, &prepared.tokenizer, definition)?;
            validate_gguf_tensors(&content, config, definition)?;
            QuantizedLlama::from_gguf(content, &mut reader, device)
                .map(|template| LoadedWeights::QuantizedLlama {
                    template,
                    pool: Mutex::new(Vec::new()),
                })
                .map_err(|error| CandleError::ModelLoading(error.to_string()))
        }
        PreparedBackend::Qwen3Gguf(config) => {
            validate_qwen3_gguf_metadata(&content, config, &prepared.tokenizer, definition)?;
            validate_qwen3_gguf_tensors(&content, config, definition)?;
            QuantizedQwen3::from_gguf(content, &mut reader, device)
                .map(|template| LoadedWeights::QuantizedQwen3 {
                    template,
                    pool: Mutex::new(Vec::new()),
                })
                .map_err(|error| CandleError::ModelLoading(error.to_string()))
        }
        PreparedBackend::LlamaSafetensors(_) => Err(CandleError::UnsupportedModelFamily(
            "a safetensors profile cannot be loaded from GGUF artifacts".to_string(),
        )),
    }
}
