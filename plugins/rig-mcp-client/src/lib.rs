//! MCP servers' tools for the rig agent. [`mcp::McpPlugin`] connects the
//! servers in `mcp.json`. [`approval::McpApprovalPlugin`] asks before a
//! project's server starts. The `acp` feature adds `acp::AcpPlugin` for
//! editors. Both protocols require a native target.
//!
//! ```no_run
//! use rig_harness::prelude::*;
//!
//! App::new().add_plugins(rig_mcp_client::mcp::McpPlugin);
//! ```

#![cfg_attr(docsrs, feature(doc_cfg))]

#[cfg(target_family = "wasm")]
compile_error!("rig-mcp-client needs a native target");

#[cfg(all(not(target_family = "wasm"), feature = "acp"))]
#[cfg_attr(docsrs, doc(cfg(feature = "acp")))]
pub mod acp;
#[cfg(not(target_family = "wasm"))]
pub mod approval;
#[cfg(not(target_family = "wasm"))]
mod config;
#[cfg(not(target_family = "wasm"))]
pub mod mcp;
