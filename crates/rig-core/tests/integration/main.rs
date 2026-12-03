//! The integration tests of rig-core, one module per suite, linked into one
//! binary. The websocket suites need the `tungstenite` feature.

#[cfg(not(target_family = "wasm"))]
mod custom_token_store;
#[cfg(not(target_family = "wasm"))]
mod macro_hygiene;
#[cfg(not(target_family = "wasm"))]
mod model_listing_warnings;
#[cfg(not(target_family = "wasm"))]
mod openai_responses_websocket;
#[cfg(not(target_family = "wasm"))]
mod out_of_tree_decoder;
#[cfg(not(target_family = "wasm"))]
mod provider_config_base_url_env;
mod pull_protocol;
#[cfg(feature = "tungstenite")]
mod streaming_conformance_websocket;
// Public so its wasm-only compile-time checks are not flagged unused.
pub mod wasm_local;
