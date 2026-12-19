//! Error types returned by [`crate::Silero`] and [`crate::VadDetector`].

/// Errors returned while validating VAD configuration, loading a Silero ONNX
/// model, or running inference.
#[derive(Debug, thiserror::Error)]
pub enum VadError {
    /// A configuration threshold or duration violated an invariant.
    #[error("invalid VAD configuration field `{field}`: {reason}")]
    InvalidConfig {
        /// Offending configuration field.
        field: &'static str,
        /// Why the value is invalid.
        reason: String,
    },

    /// The ONNX model could not be loaded or initialized.
    #[error("failed to load Silero ONNX model: {0}")]
    ModelLoad(String),

    /// ONNX inference failed or returned an unexpected tensor shape.
    #[error("Silero ONNX inference failed: {0}")]
    Inference(String),

    /// Model bytes did not match the pinned SHA-256 digest.
    #[error("Silero model SHA-256 mismatch: expected {expected}, got {actual}")]
    ChecksumMismatch {
        /// Expected lowercase hexadecimal SHA-256 digest.
        expected: String,
        /// Computed lowercase hexadecimal SHA-256 digest.
        actual: String,
    },

    /// Filesystem I/O failure while reading a model file.
    #[error("failed to read Silero model file: {0}")]
    Io(#[from] std::io::Error),
}
