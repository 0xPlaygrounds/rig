//! Voice control of rig through a live model (OpenAI Realtime, Gemini Live
//! or Grok Voice), which speaks and listens as agent 33. `engine` is the
//! provider-generic session, and `plugin` joins it to 33, which
//! `rig_basics::orchestrator` adds. `pipeline` is the other way to talk: speech to text, 33's own
//! model, then text to speech.
pub mod audio;
pub mod echo;
pub mod engine;
mod pipeline;
mod plugin;
mod sentence;
mod sentences;
pub mod trace;
mod trial;

pub use pipeline::{SttSettings, TtsSettings, call};
pub use plugin::{Talk, VoicePlugin, VoiceSettings, VoiceWanted};
