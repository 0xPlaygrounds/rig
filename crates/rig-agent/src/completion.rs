//! Runtime errors for the classic agent runtime, plus the portable completion contracts.
//!
//! ```
//! use rig_agent::completion::StructuredOutputError;
//! let error = StructuredOutputError::EmptyResponse;
//! assert!(error.provider_response_body().is_none());
//! ```

use thiserror::Error;

pub use rig_core::completion::*;

pub use crate::run::response::PromptError;

/// Why a typed run produced no value.
#[derive(Debug, Error)]
pub enum StructuredOutputError {
    /// The underlying run failed.
    #[error(transparent)]
    Prompt(#[from] PromptError),
    /// The accepted output did not deserialize into the requested type.
    #[error("structured output does not match the requested type: {error}")]
    Deserialization {
        /// The model's output that was parsed.
        output: String,
        /// Why it did not parse.
        error: serde_json::Error,
    },
    /// The model returned no accepted content.
    #[error("the model returned no structured output")]
    EmptyResponse,
}

impl From<&StructuredOutputError> for rig_core::error::OperationalError {
    fn from(error: &StructuredOutputError) -> Self {
        use rig_core::error::{ErrorKind, FailureClass};

        let kind = match error {
            StructuredOutputError::Prompt(prompt) => return Self::from(prompt),
            StructuredOutputError::Deserialization { .. } => ErrorKind::Json,
            StructuredOutputError::EmptyResponse => ErrorKind::Response,
        };
        Self {
            kind,
            class: FailureClass::Final,
            http_status: None,
        }
    }
}

// Explicit diagnostics follow the same path through both wrappers. A relayed
// report can carry a status or request id even without a preserved body.
macro_rules! response_accessors {
    ($($(#[$doc:meta])* $method:ident -> $ret:ty = $absent:expr;)+) => {
        impl PromptError {
            $(
                $(#[$doc])*
                pub fn $method(&self) -> $ret {
                    match self {
                        Self::Provider(error) => error.$method(),
                        Self::Report(report) => report.$method(),
                        _ => $absent,
                    }
                }
            )+
        }
        impl StructuredOutputError {
            $(
                $(#[$doc])*
                pub fn $method(&self) -> $ret {
                    match self {
                        Self::Prompt(error) => error.$method(),
                        _ => $absent,
                    }
                }
            )+
        }
    };
}

response_accessors! {
    /// The provider's preserved reply, when this error carries one.
    provider_response -> Option<&rig_core::ProviderResponseError> = None;
    /// The preserved provider reply body, which may contain sensitive text.
    provider_response_body -> Option<&str> = None;
    /// Parse the preserved reply body as JSON. Invalid JSON returns an error.
    provider_response_json -> Result<Option<serde_json::Value>, serde_json::Error> = Ok(None);
    /// The request identifier reported by the transport or a relay.
    provider_request_id -> Option<&str> = None;
    /// The HTTP status reported by the transport or a relay.
    provider_response_status -> Option<http::StatusCode> = None;
    /// The preserved reply headers, if captured.
    provider_response_headers -> Option<&http::HeaderMap> = None;
}

#[cfg(test)]
mod provider_response_tests;
