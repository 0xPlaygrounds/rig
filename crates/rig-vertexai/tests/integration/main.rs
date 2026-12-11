//! The integration tests of rig-vertexai, one module per suite, linked into one
//! binary. `support` is the local endpoint the SDK suites share.

mod history_conformance;
mod http_and_embeddings;
mod raw_api;
mod runtime_ownership;
mod sdk_boundary;
mod streaming_conformance;
#[path = "../support/mod.rs"]
mod support;
