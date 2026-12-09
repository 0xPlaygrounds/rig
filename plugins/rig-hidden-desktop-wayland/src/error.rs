//! The plugin's error type.

use rig_harness::rig_core::tool::ToolExecutionError;
use thiserror::Error;

/// Errors from argument validation, supervision, sway IPC, and the Wayland engine.
#[derive(Debug, Error)]
pub enum DesktopError {
    /// The caller supplied invalid tool arguments or configuration.
    #[error("{0}")]
    InvalidArgs(String),
    /// Supervision, IPC, Wayland, or input failed.
    #[error("{0}")]
    Failed(String),
    /// The turn was stopped while the work ran.
    #[error("stopped before the action finished")]
    Cancelled,
}

impl From<DesktopError> for ToolExecutionError {
    fn from(error: DesktopError) -> Self {
        match error {
            DesktopError::InvalidArgs(msg) => Self::invalid_args(msg),
            other => Self::other(other.to_string()),
        }
    }
}
