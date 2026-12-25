//! MCP servers' tools for the rig agent. The servers of `RIG_HOME/mcp.json`
//! and `<project>/.rig/mcp.json` (the common `mcpServers` format, stdio or
//! streamable HTTP), the project's entry replacing the user's of the same
//! name, and those a client of rig's names for the run ([`AddMcpServer`]),
//! connect in the background on rig's tokio runtime, each server's tools
//! registered as `<server>__<tool>` as the server lists them, with its
//! annotations, and removed when it disconnects; a lost server is connected
//! again with backoff.
//!
//! A server is an entity with an [`McpStatus`]; its tools are entities
//! [`McpToolOf`] it. A policy plugin keeps a server from running with an
//! [`McpHold`], as the opt-in [`approval::McpApprovalPlugin`] does until
//! the user approves a project's server. Each server that starts holds the
//! run's start ([`Starting`]) until its first attempt connected or failed,
//! which `connect_timeout_secs` bounds, so `--tools <server>__<tool>` can
//! name its tools in every front. `/mcp` shows the servers; `/mcp add` and
//! `/mcp remove` change the files, and `/mcp <verb>` runs a plugin's
//! `/mcp-<verb>`. The `[mcp]` table of `settings.toml` is [`McpSettings`].
//! [`McpPlugin`] reads the files; a front that hands rig its client's
//! servers adds [`McpCorePlugin`], which reads none. The `acp` feature adds
//! `acp::AcpPlugin` for editors. Both protocols require a native target.
//!
//! ```no_run
//! use rig_harness::prelude::*;
//!
//! App::new().add_plugins(rig_mcp_client::McpPlugin);
//! ```

#![cfg_attr(docsrs, feature(doc_cfg))]

#[cfg(all(target_family = "wasm", feature = "acp"))]
compile_error!("rig-acp runs sessions as processes: it needs a native target");
#[cfg(all(target_family = "wasm", not(feature = "acp")))]
compile_error!("rig-mcp-client needs a native target");

#[cfg(all(not(target_family = "wasm"), feature = "acp"))]
#[cfg_attr(docsrs, doc(cfg(feature = "acp")))]
pub mod acp;
#[cfg(not(target_family = "wasm"))]
pub mod approval;
#[cfg(not(target_family = "wasm"))]
mod config;
#[cfg(all(test, not(target_family = "wasm")))]
mod tests;

// Keep MCP's plugin names and reflected type paths at the crate root.
#[cfg(not(target_family = "wasm"))]
include!("mcp.rs");
