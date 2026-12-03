//! Shared implementation of repository test drivers, fixtures and matrix registration.

#![allow(
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::unwrap_used,
    clippy::unreachable
)]

#[cfg(feature = "full")]
pub mod bank;
#[cfg(feature = "full")]
pub mod cache_conformance;
#[cfg(feature = "full")]
pub mod cache_cost;
#[cfg(feature = "full")]
pub mod cache_longrun;
#[cfg(feature = "full")]
pub mod cache_prefix;
#[cfg(feature = "full")]
pub mod cassette_models;
#[cfg(feature = "full")]
pub mod cassettes;
#[cfg(feature = "full")]
pub mod citations;
#[cfg(feature = "full")]
pub mod comparison_guard;
pub mod goldens;
#[cfg(feature = "full")]
pub mod history_survival;
#[cfg(feature = "full")]
pub mod matrix;
#[cfg(feature = "full")]
pub mod matrix_registry;
#[cfg(feature = "full")]
pub mod model_session;
#[cfg(feature = "full")]
pub mod raw_capture;
#[cfg(feature = "full")]
pub mod reasoning;
#[cfg(feature = "full")]
pub mod rebased;
#[cfg(feature = "full")]
pub mod scenario_registry;
#[cfg(feature = "full")]
pub mod stream_faults;
#[cfg(feature = "full")]
pub mod support;
