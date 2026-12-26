//! What the router and each session's process share: the answer to
//! `initialize`, and a response owed to the client.

use std::sync::{Mutex, PoisonError};

use agent_client_protocol::schema::{ProtocolVersion, v1 as acp};
use agent_client_protocol::{Error, JsonRpcResponse, Responder};
use tokio::sync::watch;

/// A response the app owes the client, answered once: with what it is sent,
/// else, once dropped, with what it was made to answer then, so no request
/// is left unanswered, however the session or the router ended.
pub(crate) struct Reply<T: JsonRpcResponse> {
    pending: Mutex<Option<Responder<T>>>,
    fallback: fn() -> Result<T, Error>,
    _held: Option<watch::Receiver<()>>,
}

impl<T: JsonRpcResponse> Reply<T> {
    /// Owed until sent; dropped unanswered, an error says the session ended.
    pub(crate) fn new(responder: Responder<T>) -> Self {
        Self {
            pending: Mutex::new(Some(responder)),
            fallback: || {
                Err(error(
                    Error::internal_error(),
                    "the session ended before it answered",
                ))
            },
            _held: None,
        }
    }

    /// Hold a subscription until the responder is called, even on drop.
    pub(crate) fn hold(mut self, held: watch::Receiver<()>) -> Self {
        self._held = Some(held);
        self
    }

    /// Answers with `result`, unless answered already.
    pub(crate) fn send(&self, result: Result<T, Error>) {
        let mut slot = crate::shared::lock(&self.pending);
        if let Some(responder) = slot.take() {
            responder.respond_with_result(result).ok();
        }
    }
}

impl<T: JsonRpcResponse> Drop for Reply<T> {
    fn drop(&mut self) {
        let slot = self
            .pending
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(responder) = slot.take() {
            responder.respond_with_result((self.fallback)()).ok();
        }
    }
}

impl Reply<acp::CloseSessionResponse> {
    /// Closing succeeds however the session or router ends.
    pub(crate) fn close(responder: Responder<acp::CloseSessionResponse>) -> Self {
        let mut reply = Self::new(responder);
        reply.fallback = || Ok(acp::CloseSessionResponse::new());
        reply
    }
}

/// The answer to `initialize`, of the router and of each session's
/// process alike: ACP v1, whatever version the client asked for.
pub(crate) fn initialized() -> acp::InitializeResponse {
    let prompts = acp::PromptCapabilities::new()
        .image(true)
        .embedded_context(true);
    let sessions = acp::SessionCapabilities::new()
        .list(acp::SessionListCapabilities::new())
        .resume(acp::SessionResumeCapabilities::new())
        .close(acp::SessionCloseCapabilities::new());
    let capabilities = acp::AgentCapabilities::new()
        .load_session(true)
        .prompt_capabilities(prompts)
        .mcp_capabilities(acp::McpCapabilities::new().http(true))
        .session_capabilities(sessions);
    acp::InitializeResponse::new(ProtocolVersion::V1)
        .agent_capabilities(capabilities)
        .agent_info(acp::Implementation::new(
            "rig",
            rig_harness::harness_protocol::long_version(),
        ))
}

/// An error of `kind` that says `why` as its message, which a client shows
/// as it is.
pub(crate) fn error(mut kind: Error, why: impl ToString) -> Error {
    kind.message = why.to_string();
    kind
}

/// An invalid-params error with `why` as its message.
pub(crate) fn invalid(why: impl ToString) -> Error {
    error(Error::invalid_params(), why)
}

/// An internal error with `why` as its message.
pub(crate) fn internal(why: impl ToString) -> Error {
    error(Error::internal_error(), why)
}
