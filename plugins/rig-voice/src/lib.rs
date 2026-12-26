//! Voice control of rig through a live model (OpenAI Realtime, Gemini Live
//! or Grok Voice). `engine` is the provider-generic session, `tools` what
//! the model can do in rig, `log` what was said and its panel, and `plugin`
//! joins them.
pub mod audio;
pub mod echo;
pub mod engine;
mod log;
mod menu;
mod plugin;
mod roster;
pub mod script;
mod tools;
pub mod trace;

pub use log::{Entry, Kind, VoiceLog};
pub use plugin::{VoicePlugin, VoiceSettings, VoiceWanted};

pub mod multiplexer;
pub mod orchestrator;
pub use multiplexer::MultiplexerPlugin;
pub use orchestrator::OrchestratorPlugin;
