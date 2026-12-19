//! Voice control of rig through a live model (OpenAI Realtime, Gemini Live
//! or Grok Voice). `engine` is the provider-generic session; `plugin` gives
//! the model rig's controls.
pub mod audio;
pub mod engine;
mod plugin;

pub use plugin::{VoicePlugin, VoiceSettings, VoiceWanted};
