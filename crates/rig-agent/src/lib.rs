#![cfg_attr(docsrs, feature(doc_cfg))]
#![deny(missing_docs)]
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
//! Direct model conversations and Rig's classic agent runtime. Import [`ModelExt`]
//! for direct answers, caller-owned chat, external decisions and agent configuration.
//! `model.instruct(system).prompt(input)` builds for one run. Use
//! `model.instruct(system).build()` to keep the agent for multiple runs.
//!
//! Portable contracts live in `rig_core`; recording accepts
//! [`rig_core::serve::Recorder`], with concrete replay adapters in `rig-cassette`.
//! Native and browser WASM targets are supported; WASI is not. MCP integration
//! is provided by the native-only `rig-rmcp` crate.

extern crate self as rig;

#[doc(hidden)]
pub use rig_core as __core;

pub mod agent;
pub mod completion;
pub mod extractor;
pub mod handlers;
/// Ready-made integrations: the CLI chatbot.
pub mod integrations;

/// Lock `mutex`, taking the guard even if a panicking holder poisoned it.
pub(crate) fn lock<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}
pub mod prelude;
pub mod run;
pub mod streaming;
#[cfg(any(test, feature = "test-utils"))]
#[cfg_attr(docsrs, doc(cfg(feature = "test-utils")))]
pub mod test_utils;
pub mod tool;

pub use agent::TypedPromptResponse;
pub use agent::{
    Agent, AgentBuilder, AgentHook, AgentRun, Chat, ChatReply, HookAction, HookContext, ModelExt,
    ModelRef, ModelSelection,
};

#[cfg(feature = "derive")]
#[cfg_attr(docsrs, doc(cfg(feature = "derive")))]
pub use rig_derive::rig_tool;

// Compile-time thread-safety contract: the agent surface must be safe to hold
// in shared host state (worker pools, ECS resources) on native targets.
#[cfg(not(target_family = "wasm"))]
const _: fn() = || {
    fn assert_send_sync_static<T: Send + Sync + 'static>() {}
    assert_send_sync_static::<Agent>();
    assert_send_sync_static::<AgentBuilder<agent::Running>>();
    assert_send_sync_static::<handlers::Handle<rig_core::completion::CompletionRequest>>();
    assert_send_sync_static::<agent::MultiTurnStreamItem>();
    assert_send_sync_static::<agent::RunEvents>();
    assert_send_sync_static::<agent::PromptResponse>();
    assert_send_sync_static::<tool::server::ToolServerHandle>();
    assert_send_sync_static::<tool::ToolSet>();
    assert_send_sync_static::<tool::ToolCatalog>();
};
