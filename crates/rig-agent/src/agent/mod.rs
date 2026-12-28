//! Configurable agents, builders, hooks, and blocking or streaming run interfaces.
//!
//! `AgentBuilder<Running>` owns execution and lifecycle policies. Tools and context can
//! be static or retrieved per turn; hooks can inject context through [`RequestPatch`].
//!
//! ```no_run
//! use rig_agent::prelude::*;
//! use rig_core::{Model, providers::openai::{self, OpenAI}};
//! # async fn run() -> Result<(), Box<dyn std::error::Error>> {
//! let model = OpenAI::from_env()?.completion(openai::GPT_5_2);
//! let agent = AgentBuilder::new(model).preamble("Be concise.").build();
//! let response = agent.prompt("Explain ownership.").await?;
//! # Ok(())
//! # }
//! ```
mod builder;
mod chat;
mod completion;
mod engine;
pub mod hook;
mod memory;
pub mod runner;
mod settings;
pub(crate) mod streaming;
mod telemetry;
mod tool;
mod typed;

/// Fallback display name used in telemetry spans and logs when an agent has no
/// configured name.
pub(crate) const UNKNOWN_AGENT_NAME: &str = "Unnamed Agent";

pub use crate::run::response::{CompletionCall, PromptResponse};
pub use crate::run::spec::RunSpec;
pub use crate::run::{
    AgentRun, AgentRunStep, ModelTurn, ModelTurnOutcome, OutputMode, PendingToolCall, TurnTools,
};
pub use builder::Building;
pub use chat::{Chat, ChatReply, ModelExt};
pub use completion::Agent;
pub(crate) use completion::register_generated;
pub use hook::{
    AgentHook, CompletionCallEvent, HookAction, HookContext, HookStack, InvalidToolCallAction,
    InvalidToolCallContext, InvalidToolCallReason, ModelSelection, ModelTurnFinished,
    ReasoningDelta, RequestPatch, RetryRequest, RunId, RunSettled, RunStart, Scratchpad,
    SettledOutcome, StepEventKind, TextDelta, ToolCallDelta,
};
pub use hook::{DispatchAction, DispatchDenial, DispatchEvent, OutcomeAction, OutcomeEvent};
pub use rig_core::completion::ModelRef;
/// Provider-neutral identity shared by core responses, stream terminals,
/// completion calls, and hook events.
pub use rig_core::completion::ResponseIdentity;
pub use rig_core::message::Text;
pub use runner::Running;
pub use settings::AgentBuilder;
pub use streaming::{
    MultiTurnStreamItem, RUN_EVENTS_CAPACITY, RunEvents, StreamToStdoutError, stream_to_stdout,
};
pub use typed::{TypedOutput, TypedPromptResponse};
