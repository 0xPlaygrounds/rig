//! Alibaba Cloud Model Studio endpoints for OpenAI Chat Completions,
//! Anthropic Messages, and native Wan video jobs.
//!
//! ```no_run
//! use rig_core::providers::bailian::BailianConfig;
//!
//! # fn example(http: rig_core::http_client::DynHttpClient) -> Result<(), Box<dyn std::error::Error>> {
//! let bailian = BailianConfig::from_env()?.connect(http);
//! let text = bailian.messages("my-bailian-text-model");
//! let video = bailian.video(None)?;
//! # let _ = (text, video);
//! # Ok(())
//! # }
//! ```

pub use crate::client::bailian::{Bailian, BailianConfig};

/// The provider name in the model registry.
pub const PROVIDER_NAME: &str = "bailian";
/// Default Beijing OpenAI-compatible API root.
pub const OPENAI_BASE_URL: &str = "https://dashscope.aliyuncs.com/compatible-mode/v1";
/// Default Beijing Anthropic-compatible API root.
pub const ANTHROPIC_BASE_URL: &str = "https://dashscope.aliyuncs.com/apps/anthropic";
/// The default Wan video model ID.
pub(crate) const WAN_3_0: &str = "wan3.0-video";
