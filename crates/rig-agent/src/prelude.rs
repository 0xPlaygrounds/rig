//! Common imports for Rig's classic runtime.
//!
//! ```
//! use rig_agent::prelude::*;
//! use rig_core::operation::Completion;
//!
//! fn assistant(model: impl Into<DynModel<Completion>>) -> Agent {
//!     AgentBuilder::new(model).build()
//! }
//! ```

pub use crate::agent::{
    Agent, AgentBuilder, AgentHook, HookAction, HookContext, ModelRef, ModelSelection,
    MultiTurnStreamItem, RunEvents,
};
pub use crate::completion::{PromptError, StructuredOutputError};
pub use crate::tool::{ToolContext, ToolSet};
pub use rig_core::prelude::*;
