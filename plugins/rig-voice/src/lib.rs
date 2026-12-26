//! Voice control of rig through a live model (OpenAI Realtime, Gemini Live
//! or Grok Voice), which speaks and listens as agent 33. `engine` is the
//! provider-generic session, `tools` what 33 can do in rig, and `plugin`
//! joins them. `pipeline` is the other way to talk: speech to text, 33's own
//! model, then text to speech.
pub mod audio;
pub mod echo;
pub mod engine;
mod menu;
mod pipeline;
mod plugin;
mod roster;
pub mod script;
mod sentences;
mod tools;
pub mod trace;

pub use pipeline::{SttSettings, TtsSettings};
pub use plugin::{VoicePlugin, VoiceSettings, VoiceWanted};

pub mod multiplexer;
pub mod orchestrator;
pub use multiplexer::MultiplexerPlugin;
pub use orchestrator::OrchestratorPlugin;
