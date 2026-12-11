#![cfg_attr(
    test,
    allow(
        clippy::expect_used,
        clippy::indexing_slicing,
        clippy::panic,
        clippy::unwrap_used,
        clippy::unreachable
    )
)]
//! The Vertex AI completion wires and the [`VertexAi`] transport they are
//! sent through: Gemini's `GenerateContent`, and Claude through
//! [`anthropic`]. Configure Application Default Credentials or supply
//! credentials or a prediction service through [`VertexAiBuilder`]. ADC
//! construction requires a Tokio runtime that remains alive and driven for
//! the transport's lifetime.
//!
//! ```no_run
//! use rig_core::Model;
//! use rig_vertexai::{VertexAi, completion::{GEMINI_2_5_FLASH, GenerateContent}};
//!
//! # async fn example() -> Result<(), rig_vertexai::client::VertexAiClientError> {
//! let model = VertexAi::from_env()?.completion(GEMINI_2_5_FLASH);
//! # let _ = model;
//! # Ok(())
//! # }
//! ```

pub mod anthropic;
mod auth;
pub mod client;
pub mod completion;
pub mod embedding;
pub mod extension;
pub mod google_tts;
pub(crate) mod types;

pub use auth::AdcCredentials;
pub use client::{VertexAi, VertexAiBuilder};
pub use google_tts::GoogleTts;
