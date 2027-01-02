//! Anthropic provider configuration and Messages-format endpoint wires.
//!
//! ```no_run
//! use rig_core::providers::anthropic;
//!
//! # fn run() -> Result<(), Box<dyn std::error::Error>> {
//! let provider = anthropic::Anthropic::from_env()?;
//!
//! let sonnet = provider.completion(anthropic::completion::CLAUDE_SONNET_4_6);
//! # Ok(())
//! # }
//! ```
//!
//! Pair a wire with a transport in a [`Model`](crate::Model) to send it.

pub mod completion;
pub mod extension;
pub mod modality;
mod options;
pub mod streaming;
pub mod wire;

/// The provider name Anthropic's own Messages API reports and keys its
/// typed options by.
pub const PROVIDER_NAME: &str = "anthropic";

pub use crate::client::anthropic::Anthropic;
pub use completion::{
    CLAUDE_FABLE_5, CLAUDE_FABLE_5_1, CLAUDE_FABLE_5_2, CLAUDE_HAIKU_4_5, CLAUDE_OPUS_4_6,
    CLAUDE_OPUS_4_7, CLAUDE_OPUS_4_8, CLAUDE_OPUS_5, CLAUDE_OPUS_5_5, CLAUDE_SONNET_4_6,
    CLAUDE_SONNET_5, CLAUDE_SONNET_5_5,
};
pub use modality::{Models, Verify};
#[doc(hidden)]
pub use options::{claude_effort, claude_reasoning};
pub use wire::{
    ANTHROPIC, Addressing, AnthropicConfig, Dialect, MaxTokens, Messages, Prepared, Quirks,
    ThinkingDisplay, ToolInputStreaming, compatible,
};
