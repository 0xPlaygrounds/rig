//! xAI Grok Voice Agent live voice sessions over `/v1/realtime`.
//!
//! Grok Voice speaks the OpenAI Realtime WebSocket protocol with xAI-specific
//! `session.update` framing (top-level `voice` and `turn_detection`,
//! configurable PCM16 / G.711 audio formats, and `language_hint` for in-place
//! transcription language updates). This module reuses [`Realtime`] directly
//! under the xAI dialect rather than duplicating a separate state machine.
//!
//! ```no_run
//! use rig_core::link::socket::Sockets;
//! use rig_core::live::LiveSetup;
//! use rig_core::providers::openai::OpenAIConfig;
//! use rig_core::providers::xai;
//! use rig_core::session::LinkSession;
//!
//! # fn open(backend: impl rig_core::ws_client::WebSocketClientExt) -> Result<(), Box<dyn std::error::Error>> {
//! let config = OpenAIConfig::from_env_with(&xai::DIALECT)?;
//! let setup = LiveSetup {
//!     model: xai::GROK_VOICE_LATEST.into(),
//!     instructions: "Be brief.".into(),
//!     ..LiveSetup::default()
//! };
//! let session = LinkSession::open(
//!     xai::live::new(setup),
//!     &Sockets::new(backend),
//!     xai::live::socket(&config, xai::GROK_VOICE_LATEST)?,
//! );
//! # drop(session); Ok(())
//! # }
//! ```

use crate::error::EncodeError;
use crate::http_client::{NoBody, Request};
use crate::live::{LiveSetup, LiveSideband};
use crate::providers::openai::OpenAIConfig;
use crate::providers::openai::realtime::{Realtime, RealtimeDialect};

pub use crate::providers::openai::realtime::RealtimeControl;

/// Latest Grok Voice Agent realtime model alias.
pub const GROK_VOICE_LATEST: &str = "grok-voice-latest";

/// Grok Voice 3.0 realtime model identifier.
pub const GROK_VOICE_3: &str = "grok-voice-3.0";

/// Built-in Grok Voice Agent voices (`Ara`, `Rex`, `Sal`, `Eve`, `Leo`).
pub const BUILTIN_VOICES: [&str; 5] = ["Ara", "Rex", "Sal", "Eve", "Leo"];

/// Build a WebSocket [`Realtime`] live voice machine configured for xAI's
/// Grok Voice Agent dialect.
///
/// Use [`Realtime::with_audio_format`] or [`Realtime::with_audio_formats`] to
/// select PCM16 (`8`/`16`/`22.05`/`24`/`32`/`44.1`/`48` kHz) or G.711
/// (`AudioFormat::G711Mu` / `AudioFormat::G711A`); the default is 24 kHz PCM16.
#[must_use]
pub fn new(setup: LiveSetup) -> Realtime {
    Realtime::new(setup).with_dialect(RealtimeDialect::Xai)
}

/// Build a sideband [`Realtime<LiveSideband>`] machine attached to an existing
/// xAI Grok Voice session.
#[must_use]
pub fn sideband(setup: LiveSetup) -> Realtime<LiveSideband> {
    Realtime::sideband(setup).with_dialect(RealtimeDialect::Xai)
}

/// Build the authenticated WebSocket handshake request for an xAI Grok Voice
/// session (`wss://api.x.ai/v1/realtime?model=...`).
///
/// # Errors
/// Returns [`EncodeError`] if the base URL cannot form a valid WebSocket URI.
pub fn socket(config: &OpenAIConfig, model: &str) -> Result<Request<NoBody>, EncodeError> {
    config.realtime_socket(model)
}

/// Build the authenticated WebSocket handshake request for an xAI Grok Voice
/// sideband connection (`wss://api.x.ai/v1/realtime?call_id=...`).
///
/// # Errors
/// Returns [`EncodeError`] if the base URL cannot form a valid WebSocket URI.
pub fn sideband_socket(config: &OpenAIConfig, call: &str) -> Result<Request<NoBody>, EncodeError> {
    config.realtime_sideband(call)
}

#[cfg(test)]
mod tests;
