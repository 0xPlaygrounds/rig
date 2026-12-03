//! Volcengine Ark endpoints for OpenAI Chat Completions, Anthropic Messages,
//! native video jobs, and native audio generation.
//!
//! ```no_run
//! use rig_core::providers::ark::ArkConfig;
//!
//! # fn example(http: rig_core::http_client::DynHttpClient) -> Result<(), Box<dyn std::error::Error>> {
//! let ark = ArkConfig::from_env()?.connect(http);
//! let text = ark.chat("my-ark-text-model");
//! let video = ark.video(None)?;
//! # let _ = (text, video);
//! # Ok(())
//! # }
//! ```

pub use crate::client::ark::{Ark, ArkConfig, audio};

/// The provider name in the model registry.
pub const PROVIDER_NAME: &str = "ark";
/// Default OpenAI-compatible API root.
pub const OPENAI_BASE_URL: &str = "https://ark.cn-beijing.volces.com/api/v3";
/// Default Anthropic-compatible API root.
pub const ANTHROPIC_BASE_URL: &str = "https://ark.cn-beijing.volces.com/api/compatible";
/// The default Ark video model ID.
pub(crate) const SEEDANCE_2_5: &str = "doubao-seedance-2-5-260628";

/// The Seed Audio 1.5 model ID.
pub(crate) const SEED_AUDIO_1_5: &str = "doubao-seed-audio-1-5-261128";
