//! OpenRouter model identifiers.
//!
//! [`from_env`] and [`new`] build a client on the [`OPENROUTER`](crate::providers::openai::wire::OPENROUTER) dialect.
//! Routing preferences, model fallbacks and the reply's cost are typed in
//! [`extension`].
//!
//! ```no_run
//! use rig_core::completion::CompletionRequest;
//! use rig_core::providers::openrouter;
//! use rig_core::providers::openrouter::extension::{
//!     self as routing, ProviderPreferences, ProviderSortStrategy,
//! };
//!
//! # fn run() -> Result<(), Box<dyn std::error::Error>> {
//! let sonar = openrouter::from_env()?.chat(openrouter::PERPLEXITY_SONAR_PRO);
//!
//! let request = CompletionRequest::new("What is Rig?").opt(
//!     routing::PROVIDER,
//!     ProviderPreferences::new().sort(ProviderSortStrategy::Price),
//! );
//! # let _ = (sonar, request);
//! # Ok(())
//! # }
//! ```

pub mod extension;

/// The `openai/gpt-4o-mini-tts-2025-12-15` model.
pub const GPT_4O_MINI_TTS: &str = "openai/gpt-4o-mini-tts-2025-12-15";
/// The `mistralai/voxtral-mini-tts-2603` model.
pub const VOXTRAL_MINI_TTS: &str = "mistralai/voxtral-mini-tts-2603";
/// The `hexgrad/kokoro-82m` model.
///
/// ```
/// use rig_core::providers::openrouter::KOKORO_82M;
/// assert_eq!(KOKORO_82M, "hexgrad/kokoro-82m");
/// ```
pub const KOKORO_82M: &str = "hexgrad/kokoro-82m";

/// The `qwen/qwq-32b` model. Find more models at <https://openrouter.ai/models>.
pub const QWEN_QWQ_32B: &str = "qwen/qwq-32b";
/// The `anthropic/claude-3.7-sonnet` model. Find more models at <https://openrouter.ai/models>.
pub const CLAUDE_3_7_SONNET: &str = "anthropic/claude-3.7-sonnet";
/// The `perplexity/sonar-pro` model. Find more models at <https://openrouter.ai/models>.
///
/// ```
/// use rig_core::providers::openrouter::PERPLEXITY_SONAR_PRO;
/// assert_eq!(PERPLEXITY_SONAR_PRO, "perplexity/sonar-pro");
/// ```
pub const PERPLEXITY_SONAR_PRO: &str = "perplexity/sonar-pro";
/// The `google/gemini-2.0-flash-001` model. Find more models at <https://openrouter.ai/models>.
pub const GEMINI_FLASH_2_0: &str = "google/gemini-2.0-flash-001";

/// The `openai/whisper-1` model.
///
/// OpenRouter's speech-to-text route takes a JSON body carrying the audio as
/// a base64 `input_audio` block rather than a multipart upload. The gateway's
/// own usage fields (audio seconds, cost) stay readable on
/// [`TranscriptionResponse::raw`](crate::transcription::TranscriptionResponse::raw).
///
/// Timed segments and words come back with `response_format: "verbose_json"`;
/// words also need `"word"` in `timestamp_granularities`. Models that cannot
/// produce them reject `verbose_json` with a 400. Speaker labels need the
/// serving provider's own diarization option under `provider.options`, keyed
/// by its slug, and arrive as indices such as `"0"`.
///
/// ```no_run
/// use rig_core::providers::openrouter;
/// use rig_core::transcription::TranscriptionRequest;
/// use serde_json::json;
///
/// # async fn example() -> Result<(), Box<dyn std::error::Error>> {
/// let model = openrouter::from_env()?.transcription("microsoft/mai-transcribe-2");
/// let request = TranscriptionRequest::from_file("call.mp3")?
///     .additional_params(json!({
///         "response_format": "verbose_json",
///         "timestamp_granularities": ["segment", "word"],
///         "provider": {"options": {"azure": {"diarization": {"enabled": true}}}},
///     }));
/// for segment in model.call(request).await?.segments {
///     println!("{:?} {:.1}s: {}", segment.speaker, segment.start, segment.text);
/// }
/// # Ok(())
/// # }
/// ```
pub const WHISPER_1: &str = "openai/whisper-1";
/// The `openai/whisper-large-v3-turbo` model.
pub const WHISPER_LARGE_V3_TURBO: &str = "openai/whisper-large-v3-turbo";
/// The `openai/whisper-large-v3` model.
pub const WHISPER_LARGE_V3: &str = "openai/whisper-large-v3";
/// The `openai/gpt-4o-transcribe` model.
pub const GPT_4O_TRANSCRIBE: &str = "openai/gpt-4o-transcribe";
/// The `openai/gpt-4o-mini-transcribe` model.
pub const GPT_4O_MINI_TRANSCRIBE: &str = "openai/gpt-4o-mini-transcribe";
/// The `google/chirp-3` model.
pub const CHIRP_3: &str = "google/chirp-3";

/// The provider key: the dialect name, a reply's `Origin::provider` and
/// the typed provider-options key.
pub const PROVIDER_NAME: &str = "openrouter";

crate::client::macros::openai_vendor!(crate::providers::openai::wire::OPENROUTER, "OpenRouter");
