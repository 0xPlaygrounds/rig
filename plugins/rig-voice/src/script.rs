//! A script in the live model's place: `[voice] script = "file.jsonl"`. It
//! tells the holder what a model would (heard, said, calls) and reads what
//! the holder answers, so the plugin's side of a voice session runs whole,
//! with rig's real tools, and no provider is dialed. For tests.

use std::path::Path;
use std::sync::mpsc::Receiver;

use crate::engine::{Config, Down, Up};

/// Runs the script until it was told to stop. `Ok` when stopped.
pub fn run(
    _script: &Path,
    _config: &Config,
    _downs: &Receiver<Down>,
    _tell: &impl Fn(Up),
) -> Result<(), String> {
    Err("the voice script source is not written yet".to_owned())
}
