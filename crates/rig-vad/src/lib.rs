#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(test, allow(clippy::panic))]
//! Local Silero ONNX voice activity detection implementing
//! [`rig_core::live::SpeechDetector`].
//!
//! This crate starts no background threads and reads no fixed model path: the
//! caller supplies the Silero ONNX model file or bytes, runs
//! [`SpeechDetector::push`](rig_core::live::SpeechDetector::push)
//! on whatever thread or executor it owns, and feeds the emitted
//! [`rig_core::live::Activity`] marks straight into a live session.
//!
//! ```no_run
//! use std::time::Duration;
//! use rig_core::live::{SpeechDetector, TrackAt};
//! use rig_vad::{Silero, SileroConfig};
//!
//! # fn run(model: &std::path::Path, frame: &[i16]) -> Result<(), rig_vad::VadError> {
//! let mut detector = Silero::from_file(model, SileroConfig::default())?;
//! for activity in detector.push(frame, TrackAt(Duration::ZERO)) {
//!     println!("{activity:?}");
//! }
//! # Ok(())
//! # }
//! ```

#[cfg(target_family = "wasm")]
compile_error!("rig-vad uses the native ONNX runtime");

#[cfg(not(target_family = "wasm"))]
mod config;
#[cfg(not(target_family = "wasm"))]
mod error;
#[cfg(not(target_family = "wasm"))]
mod silero;
#[cfg(not(target_family = "wasm"))]
mod state;

#[cfg(not(target_family = "wasm"))]
pub use config::{LagPolicy, SampleRate, SileroConfig, VadTier};
#[cfg(not(target_family = "wasm"))]
pub use error::VadError;
#[cfg(not(target_family = "wasm"))]
pub use silero::{SILERO_V5_SHA256, SILERO_V5_URL, Silero, sha256_hex, verify_model_sha256};
#[cfg(not(target_family = "wasm"))]
pub use state::{ProbScorer, VadDetector};
