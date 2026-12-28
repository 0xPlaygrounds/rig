//! Tool authoring contracts, dispatch context, and canonical execution values.
//! [`Tool`] is the tool trait; each call gets a [`ToolContext`].
//!
//! ```
//! use rig_core::tool::ToolOutput;
//!
//! let output = ToolOutput::json(serde_json::json!({"count": 3}));
//! assert!(output.as_json().is_some());
//! ```

pub mod builtin;
mod cancel;
pub mod context;
pub mod contextual;
pub(crate) mod decode;
mod facts;
pub mod feedback;
mod footprint;
pub mod managed;
mod output;
mod registration;
mod result;
mod review;
pub mod schema;
pub mod validate;
pub use cancel::{CancelReason, CancelScope, CancelToken, Cancelled, CleanupGuard};
pub use context::{
    Caused, ContextValue, Produced, PublishedContext, ToolContext, ToolContextError,
    ToolResultContext,
};
pub use contextual::{DynamicTool, Tool, ToolEmbedding, ToolLiveness, tool_definition, tool_name};
pub use decode::decode_args;
pub use facts::{
    ChangeKind, ContentHash, ExitStatus, FileChange, FileRead, FileState, FilesChanged, FilesRead,
    Hunk, HunkLine, KeptEnd, Lines, LinesShown, OutputCut, UnsignedLine, content_hash,
};
pub use footprint::{Scope, Touches};
pub use managed::{ManagedToolSink, ManagedToolToken};
pub use output::{IntoToolOutput, ToolOutput};
pub use registration::RegisteredTool;
pub use result::{ToolErrorKind, ToolExecutionError, ToolResult};
pub use review::{Review, ReviewEnd};
pub use schema::{OptionalArguments, apply_optional_arguments, args_schema, args_schema_with};
