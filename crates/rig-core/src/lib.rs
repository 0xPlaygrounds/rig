#![cfg_attr(docsrs, feature(doc_cfg))]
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
//! Provider-agnostic model, message, conversation, tool, and vector-store contracts.
//! Provider configurations build endpoint wires, and a [`Model`] binds a
//! wire to a [`driver::Transport`]; a [`DynModel`] is a model erased to
//! its operation, for consumers that store one. Companion crates supply
//! transports, agent runtimes, and external storage integrations.
//! [`tool::Review`] checks local decisions against cancellation and a deadline
//! on the caller's [`session::Clock`].
//!
//! `rig-core` does not force serde_json's `preserve_order` or `float_roundtrip`.
//! Without them, schema properties and JSON text in prompts, embeddings and
//! tool results use sorted object keys, and parsed floats can differ in their
//! low bits. Restore the previous configuration in your application's
//! dependencies with
//! `serde_json = { version = "1", features = ["preserve_order", "float_roundtrip"] }`.
//!
//! Cargo unifies these features: `rig-cassette` with `traffic` (including
//! `rig-plugins` with `traffic`) enables both. `rig-mcp-client` and the
//! `mongodb` feature of `rig-vector-stores` (through BSON) enable `preserve_order`.
//! Rig has no forwarding feature for either setting.
//!
//! ```no_run
//! use rig_core::DynModel;
//! use rig_core::completion::{CompletionRequest, CompletionResponse};
//! use rig_core::error::ProviderError;
//! use rig_core::operation::Completion;
//!
//! async fn ask(model: &DynModel<Completion>) -> Result<CompletionResponse, ProviderError> {
//!     let request = CompletionRequest::new("Who are you?");
//!     model.call(request).await
//! }
//! ```

extern crate self as rig;

pub mod audio_generation;
pub mod calls;
pub mod catalog;
pub mod client;
pub mod completion;
pub mod conversation;
pub mod decision;
pub mod driver;
pub mod effect;
pub mod embeddings;
pub mod error;
pub use rig_http::http_client;
pub mod id;
pub mod image_generation;
/// Internal JSON helpers shared with sibling runtime crates (e.g. `rig-agent`).
/// Not part of rig-core's stable public API.
#[doc(hidden)]
pub mod json_utils;
#[cfg(any(test, feature = "kit"))]
pub mod kit;
pub mod link;
pub mod live;
pub mod loaders;
pub mod model;
pub use rig_http::observer;
pub mod operation;
pub mod prelude;
pub(crate) mod provider_response;
pub mod providers;
pub mod redact;
pub mod rerank;
pub mod serve;
pub mod session;

pub mod streaming;
pub mod structured_output;
#[cfg(any(test, feature = "test-utils"))]
#[cfg_attr(docsrs, doc(cfg(feature = "test-utils")))]
pub mod test_utils;
pub mod tool;
pub mod transcription;
pub mod vector_store;
pub use rig_http::wasm_compat;
pub mod wire;
pub use rig_http::ws_client;

pub use completion::message;
pub use driver::{DynModel, Model};
pub use embeddings::Embed;
pub use error::{ErrorKind, ErrorReport, OperationalError, ProviderError};
pub use provider_response::{ProviderResponseError, classify_provider_code};
// `schemars`, `serde`, and `serde_json` are re-exported so macro-generated
// code (and downstream crates) can resolve them through Rig instead of
// requiring a direct dependency on each.
pub use schemars;
pub use serde;
pub use serde_json;

#[cfg(feature = "derive")]
#[cfg_attr(docsrs, doc(cfg(feature = "derive")))]
pub use rig_derive::ContextValue;
#[cfg(feature = "derive")]
#[cfg_attr(docsrs, doc(cfg(feature = "derive")))]
pub use rig_derive::Embed;

#[cfg(feature = "derive")]
#[cfg_attr(docsrs, doc(cfg(feature = "derive")))]
pub use rig_derive::rig_tool;

pub mod telemetry;

/// Milliseconds since the Unix epoch at `at`, also on the web; 0 before it.
pub fn millis(at: web_time::SystemTime) -> u64 {
    at.duration_since(web_time::UNIX_EPOCH)
        .map(|elapsed| u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or_default()
}

/// Milliseconds since the Unix epoch, also on the web.
pub fn now_ms() -> u64 {
    millis(web_time::SystemTime::now())
}

/// Lock `mutex`, taking the guard even if a panicking holder poisoned it.
pub(crate) fn lock<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

// Core forwards TLS to its direct dependency. It must be the same crate
// instance that rig-http uses to open sockets, even after publication.
#[cfg(all(feature = "tungstenite", not(target_family = "wasm")))]
const _: fn(
    tokio_tungstenite::WebSocketStream<()>,
) -> rig_http::tungstenite::tokio_tungstenite::WebSocketStream<()> = std::convert::identity;

// Native runtime values must retain their thread-safety bounds.
#[cfg(not(target_family = "wasm"))]
const _: fn() = || {
    fn assert_send_sync_static<T: Send + Sync + 'static>() {}
    fn assert_send_static<T: Send + 'static>() {}
    assert_send_sync_static::<tool::ManagedToolToken>();
    assert_send_sync_static::<streaming::StreamEvent>();
    // The serializable identity a typed view is resolved from.
    assert_send_sync_static::<completion::ModelRef>();
    assert_send_sync_static::<tool::DynamicTool>();
    // One erased transport, shared by every provider a host binds.
    assert_send_sync_static::<http_client::DynHttpClient>();
    // A live stream is owned by one poller: `Send` so it can move to a worker,
    // not `Sync`.
    assert_send_static::<streaming::Streamed<operation::Completion>>();
};
