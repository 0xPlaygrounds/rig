//! The integration tests of rig-core, one module per suite, linked into one
//! binary. The websocket session suite needs the `kit` feature, and the
//! websocket conformance suite the `tungstenite` feature.

mod custom_token_store;
mod decisions_http;
mod fallback;
mod layers;
#[cfg(all(feature = "reqwest", not(target_family = "wasm")))]
mod live_api_http;
#[cfg(all(feature = "tungstenite", not(target_family = "wasm")))]
mod live_backend_and_sideband;
#[cfg(all(feature = "tungstenite", not(target_family = "wasm")))]
mod live_capstone;
#[cfg(all(feature = "tungstenite", not(target_family = "wasm")))]
mod live_close;
#[cfg(all(feature = "tungstenite", not(target_family = "wasm")))]
mod live_controls;
#[cfg(feature = "kit")]
mod live_custom_provider;
#[cfg(all(feature = "tungstenite", not(target_family = "wasm")))]
mod live_decision_failures;
#[cfg(all(feature = "tungstenite", not(target_family = "wasm")))]
mod live_error_policy;
#[cfg(all(feature = "tungstenite", not(target_family = "wasm")))]
mod live_fake_smoke;
#[cfg(all(feature = "tungstenite", not(target_family = "wasm")))]
mod live_gemini;
#[cfg(all(feature = "tungstenite", not(target_family = "wasm")))]
mod live_health;
#[cfg(all(feature = "tungstenite", not(target_family = "wasm")))]
mod live_input_track;
#[cfg(all(feature = "tungstenite", not(target_family = "wasm")))]
mod live_language;
#[cfg(all(feature = "kit", feature = "tungstenite", not(target_family = "wasm")))]
mod live_laws;
#[cfg(all(feature = "tungstenite", not(target_family = "wasm")))]
mod live_observer;
#[cfg(all(feature = "tungstenite", not(target_family = "wasm")))]
mod live_receipts;
#[cfg(all(feature = "tungstenite", not(target_family = "wasm")))]
mod live_reply_boundary;
#[cfg(all(feature = "tungstenite", not(target_family = "wasm")))]
mod live_transport_events;
#[cfg(all(feature = "tungstenite", not(target_family = "wasm")))]
mod live_utterances;
#[cfg(all(feature = "tungstenite", not(target_family = "wasm")))]
mod live_xai;
mod macro_hygiene;
mod model_listing_warnings;
mod observer_scope;
#[cfg(feature = "kit")]
mod openai_responses_websocket;
mod out_of_tree_decoder;
mod provider_config_base_url_env;
mod provider_diagnostics;
mod pull_protocol;
mod response_limit;
mod speech_and_auth;
mod stall_resend;
#[cfg(feature = "tungstenite")]
mod streaming_conformance_websocket;
mod telemetry_fields;
