//! Local CPU inference from caller-supplied, validated model artifacts.
//! Supports selected Llama, SmolLM2, and Qwen3 completion checkpoints and
//! YOLOv8 pose checkpoints ([`pose`]) without performing filesystem or
//! network access. WASM inference is synchronous; use a worker.
//!
//! ```
//! use rig_candle::ConversationProtocol;
//!
//! let protocol = ConversationProtocol::Qwen3;
//! ```

mod artifacts;
pub mod extension;
mod generation;
mod loader;
mod model;
pub mod pose;
mod profile;
mod protocol;
mod runtime;
mod types;
mod validation;

pub use artifacts::{GgufModelData, ModelArtifacts, ModelData};
pub use generation::{GenerationConfig, GenerationEvent};
pub use model::{
    CandleAdapter, CandleFrame, CandleModel, CandleModelBuilder, CandleRequest, Generation,
};
pub use profile::{ConversationProtocol, ModelArchitecture, Quantization};
pub use types::{CandleCompletionResponse, CandleError, CandleFault, FinishReason};
