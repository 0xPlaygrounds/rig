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
//! Conversations over time, over rig-core's [`Conversation`]:
//! - [`recent`]: which newest messages a request sends.
//! - [`prepare_compaction`], [`apply_summary`]: compacting a long conversation.
//! - [`load`] and [`save`]: one [`Conversation`] log under one key. Use
//!   [`load_async`] and [`save_async`] with any [`AsyncStore`], such as a
//!   database or IndexedDB.
//! - [`Session`] and [`Writer`]: a multi-agent session in one store, with
//!   `agents: Vec<SavedAgent>` and shared saved values in the [`SESSION`] log.
//!   Use [`Session::read`] and [`Session::save`] for the whole session or
//!   [`Writer`] to append changes as they happen. Both APIs use [`FORMAT`].
//!   `Session::read` refuses the whole session if a log cannot be read.
//! - [`history`], [`as_of`], [`Session::as_of`]: how a conversation or session
//!   got where it is.
//! - [`rewrite`] (what it promises is on it): rewriting a saved session.
//! - [`SessionMeta`], [`read_conversation`]: what a session list shows, read without folding
//!   every log.
//! - [`Store`], [`MemoryStore`], `DirStore` (feature `fs`): where a session is kept; [`Files`],
//!   `DirFiles` and [`PluginFiles`] for named files on their own. Every [`Store`] is an
//!   [`AsyncStore`], its calls done when made. A log write appends only if the log is as long as
//!   the writer read it, the store checking and writing in one step, so of two saves that read
//!   one log the second is refused ([`SessionError::Changed`]) and writes nothing to it.
//!   `rig-sqlite` and `rig-postgres` keep sessions in a database with their `memory` feature, and
//!   `conformance` (feature `test-utils`) checks a store against the contract.
//!   A [`Replica`] lets a synchronous host use an async store with ordered write-behind.
//!
//! ```
//! use rig_core::message::Message;
//! use rig_memory::recent::{LastMessages, view};
//! use rig_memory::{MemoryStore, load, save};
//!
//! let store = MemoryStore::default();
//! let mut conversation = load(&store, "user-123")?;
//! conversation.extend([Message::user("My name is Alice."), Message::assistant("Hi Alice!")]);
//! save(&store, "user-123", &mut conversation)?;
//!
//! let resumed = load(&store, "user-123")?;
//! assert_eq!(resumed, conversation);
//! assert_eq!(view(resumed.messages(), &LastMessages(1)).len(), 1);
//! # Ok::<(), rig_memory::SessionError>(())
//! ```
//!
//! [`Conversation`]: rig_core::conversation::Conversation

mod blobs;
mod compaction;
#[cfg(any(test, feature = "test-utils"))]
pub mod conformance;
#[cfg(feature = "fs")]
mod dir;
pub mod fork;
mod format;
mod listing;
mod meta;
pub mod recent;
mod replica;
mod rewrite;
mod saved;
mod session;
mod store;
mod tokens;
mod writer;

pub use blobs::BLOBS;
pub use compaction::{
    CompactReason, CompactionPreparation, CompactionProgress, CompactionRun, CompactionSettings,
    FileLists, MIN_SUMMARY_OUTPUT, SUMMARIZATION_SYSTEM_PROMPT, SummaryFailure, SummaryState,
    already_compacted, apply_summary, clamp_max_tokens, estimate_message_tokens, estimate_tokens,
    find_cut_point, fit_prefix, fit_to_model, merge_split_turn, no_history, prepare_compaction,
    prepare_compaction_at, request_tokens, serialize_bounded, serialize_conversation,
    serialize_turn_prefix, summarization_request, summarized_in_log, summarized_prefix,
    summary_author, summary_budget, summary_in, summary_input_budget, summary_request,
    summary_state, summary_text, turn_prefix_budget, turn_prefix_request,
};
#[cfg(feature = "fs")]
pub use dir::{DirFiles, DirStore};
pub use format::{FORMAT, LogRewrite, Repair, SESSION, SessionError, Stamp};
pub use listing::read_conversation;
pub use meta::{META, SessionMeta, excerpt, title_of};
pub use replica::{Replica, ReplicaFailure};
pub use rewrite::{
    Messages, Place, Rewrite, Rewritten, RewrittenLog, Strings, map_strings, rewrite, rewrite_file,
};
pub use saved::{CURRENT, MODEL, TITLE};
pub use session::{
    LogRecord, SavedAgent, Session, Unreadable, as_of, history, load, load_async, save, save_async,
};
pub use store::{
    AsyncStore, Files, LogWriteError, MAX_NEW_LOG_NAME, MemoryStore, PLUGINS, PluginFiles, Store,
    check_log_name, check_name, check_new_log_name, same_log_name,
};
pub use tokens::{ATTACHMENT_TOKENS, Anchor, message_estimate, request_estimate, tool_estimate};
pub use writer::Writer;
