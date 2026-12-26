//! Venice model identifiers and request parameters.
//!
//! [`from_env`] and [`new`] build a client on the [`VENICE`](crate::providers::openai::wire::VENICE) dialect.
//! Its `venice_parameters` request block and the reply's cost and echoed
//! parameters are typed in [`extension`].
//!
//! ```no_run
//! use rig_core::providers::venice;
//! let model = venice::from_env()?.chat(venice::QWEN3_5_9B);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

/// Venice's API root, and the default base URL of
/// [`openai::wire::VENICE`](crate::providers::openai::wire::VENICE).
pub const VENICE_API_BASE_URL: &str = "https://api.venice.ai/api/v1";

pub mod extension;

/// Identifier for `tts-kokoro`.
///
/// ```
/// use rig_core::providers::venice::TTS_KOKORO;
/// assert_eq!(TTS_KOKORO, "tts-kokoro");
/// ```
pub const TTS_KOKORO: &str = "tts-kokoro";
/// `tts-xai-v1`
pub const TTS_XAI_V1: &str = "tts-xai-v1";
/// `tts-elevenlabs-turbo-v2-5`
pub const TTS_ELEVENLABS_TURBO_V2_5: &str = "tts-elevenlabs-turbo-v2-5";
/// `tts-inworld-1-5-max`
pub const TTS_INWORLD_1_5_MAX: &str = "tts-inworld-1-5-max";

/// Identifier for `zai-org-glm-4.7`.
pub const GLM_4_7: &str = "zai-org-glm-4.7";
/// `zai-org-glm-5-2`
pub const GLM_5_2: &str = "zai-org-glm-5-2";
/// Identifier for `qwen3-5-9b`.
///
/// ```
/// use rig_core::providers::venice::QWEN3_5_9B;
/// assert_eq!(QWEN3_5_9B, "qwen3-5-9b");
/// ```
pub const QWEN3_5_9B: &str = "qwen3-5-9b";
/// `qwen3-5-397b-a17b`
pub const QWEN3_5_397B_A17B: &str = "qwen3-5-397b-a17b";
/// Identifier for `qwen3-vl-235b-a22b`.
pub const QWEN3_VL_235B_A22B: &str = "qwen3-vl-235b-a22b";
/// Identifier for `qwen3-coder-480b-a35b-instruct-turbo`.
pub const QWEN3_CODER_480B: &str = "qwen3-coder-480b-a35b-instruct-turbo";
/// Identifier for `venice-uncensored-1-2`.
pub const VENICE_UNCENSORED_1_2: &str = "venice-uncensored-1-2";
/// `gemini-3-6-flash`
pub const GEMINI_3_6_FLASH: &str = "gemini-3-6-flash";
/// `grok-4-6`
pub const GROK_4_6: &str = "grok-4-6";
/// `mistral-small-2603`
pub const MISTRAL_SMALL_2603: &str = "mistral-small-2603";
/// `mistral-small-3-2-24b-instruct`
pub const MISTRAL_SMALL_3_2_24B: &str = "mistral-small-3-2-24b-instruct";

/// `text-embedding-bge-m3`
///
/// ```
/// use rig_core::providers::venice::TEXT_EMBEDDING_BGE_M3;
/// assert_eq!(TEXT_EMBEDDING_BGE_M3, "text-embedding-bge-m3");
/// ```
pub const TEXT_EMBEDDING_BGE_M3: &str = "text-embedding-bge-m3";
/// `text-embedding-bge-en-icl`
pub const TEXT_EMBEDDING_BGE_EN_ICL: &str = "text-embedding-bge-en-icl";
/// `text-embedding-qwen3-8b`
pub const TEXT_EMBEDDING_QWEN3_8B: &str = "text-embedding-qwen3-8b";
/// `text-embedding-qwen3-0-6b`
pub const TEXT_EMBEDDING_QWEN3_0_6B: &str = "text-embedding-qwen3-0-6b";
/// `text-embedding-multilingual-e5-large-instruct`
pub const TEXT_EMBEDDING_MULTILINGUAL_E5_LARGE_INSTRUCT: &str =
    "text-embedding-multilingual-e5-large-instruct";

/// `venice-sd35`
pub const VENICE_SD35: &str = "venice-sd35";
/// Identifier for `z-image-turbo`.
pub const Z_IMAGE_TURBO: &str = "z-image-turbo";
/// Identifier for `qwen-image`.
pub const QWEN_IMAGE: &str = "qwen-image";
/// `flux-2-pro`
pub const FLUX_2_PRO: &str = "flux-2-pro";
/// `hunyuan-image-v3`
pub const HUNYUAN_IMAGE_V3: &str = "hunyuan-image-v3";

/// `openai/whisper-large-v3`
///
/// ```
/// use rig_core::providers::venice::WHISPER_LARGE_V3;
/// assert_eq!(WHISPER_LARGE_V3, "openai/whisper-large-v3");
/// ```
pub const WHISPER_LARGE_V3: &str = "openai/whisper-large-v3";
/// `nvidia/parakeet-tdt-0.6b-v3`
pub const PARAKEET_TDT_0_6B_V3: &str = "nvidia/parakeet-tdt-0.6b-v3";
/// `elevenlabs/scribe-v2`
pub const SCRIBE_V2: &str = "elevenlabs/scribe-v2";
/// `fal-ai/wizper`
pub const WIZPER: &str = "fal-ai/wizper";

/// The provider key: the dialect name, a reply's `Origin::provider` and
/// the typed provider-options key.
pub const PROVIDER_NAME: &str = "venice";

crate::client::macros::openai_vendor!(crate::providers::openai::wire::VENICE, "Venice");
