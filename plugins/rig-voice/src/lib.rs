//! Voice control of rig through a live model (OpenAI Realtime, Gemini Live
//! or Grok Voice), which speaks and listens as agent 33. `engine` is the
//! provider-generic session, `tools` what 33 can do in rig, and `plugin`
//! joins them.
pub mod audio;
pub mod echo;
pub mod engine;
mod menu;
mod plugin;
mod roster;
pub mod script;
mod tools;
pub mod trace;

pub use plugin::{VoicePlugin, VoiceSettings, VoiceWanted};

pub mod multiplexer;
pub mod orchestrator;
pub use multiplexer::MultiplexerPlugin;
pub use orchestrator::OrchestratorPlugin;
