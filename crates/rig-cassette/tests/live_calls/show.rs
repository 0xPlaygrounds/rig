//! A call as people read it: who said what, and what happened when.

use std::fmt::Write as _;
use std::time::Duration;

use serde_json::Value;

use super::call::{Call, Entry};
use super::compare::events;

/// The words a frame of `kind` adds to a transcript, and whose they are.
fn words<'a>(kind: &str, body: &'a Value) -> Option<(&'static str, &'a str)> {
    let kind = kind.to_ascii_lowercase();
    let stream = kind.ends_with(".delta") || kind.ends_with("transcription");
    if !stream || !kind.contains("transcript") {
        return None;
    }
    let who = if kind.contains("input") {
        "person"
    } else {
        "model"
    };
    let text = body.get("delta").or_else(|| body.get("text"))?;
    Some((who, text.as_str()?))
}

/// Whether `kind` is sound, or a frame that says nothing.
fn is_filler(kind: &str) -> bool {
    kind == "modelTurn.inlineData"
        || kind == "modelTurn.mimeType"
        || kind.starts_with("empty ")
        || kind.ends_with("audio.delta")
        || kind.ends_with("audio.append")
        || kind.ends_with("audio_buffer.append")
}

/// `call` with a line for each act, each stretch of words and each kind of event, at
/// the second it began. Sound is left out, and an event that repeats is counted.
#[must_use]
pub fn show(call: &Call) -> String {
    let mut lines: Vec<(Duration, &str, String, usize)> = Vec::new();
    for (at, entry) in &call.trace {
        let (who, frame) = match entry {
            Entry::Act(act) => {
                lines.push((*at, "", format!("[{act}]"), 1));
                continue;
            }
            Entry::Sent(frame) => (">", frame),
            Entry::Got(frame) => ("<", frame),
        };
        if frame.pointer("/realtimeInput/audio").is_some() {
            continue;
        }
        for (kind, body) in events(frame) {
            if is_filler(&kind) {
                continue;
            }
            // The two speak side by side: words join the last line of their speaker
            // that no act came after.
            if let Some((who, text)) = words(&kind, body) {
                let said = lines.iter_mut().rev();
                let mut said = said.take_while(|(_, of, ..)| !of.is_empty());
                match said.find(|(_, of, ..)| *of == who) {
                    Some((_, _, said, _)) => said.push_str(text),
                    None => lines.push((*at, who, text.to_owned(), 1)),
                }
                continue;
            }
            match lines.last_mut() {
                Some((_, of, said, times)) if *of == who && *said == kind => *times += 1,
                _ => lines.push((*at, who, kind, 1)),
            }
        }
    }
    let mut text = String::new();
    for (at, who, what, times) in lines {
        let times = if times > 1 {
            format!(" x{times}")
        } else {
            String::new()
        };
        let what = what.trim();
        // Writing to a String never fails.
        let _ = writeln!(text, "{:7.2}  {who:6}  {what}{times}", at.as_secs_f64());
    }
    let closed = call.closed.map(|code| format!("closed with {code}\n"));
    let broken = call.broken.iter().map(|law| format!("BROKE {law}\n"));
    let invalid = call
        .invalid
        .iter()
        .map(|why| format!("TESTS NOTHING: {why}\n"));
    text.extend(closed.into_iter().chain(broken).chain(invalid));
    text
}
