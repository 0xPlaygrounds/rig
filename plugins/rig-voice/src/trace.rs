//! The voice session's debug trace: `voice/debug.jsonl` of the session's
//! directory, one JSON object a line, each with `at_ms` (milliseconds since
//! the Unix epoch) and `t` (what it is). It holds what 33's conversation leaves
//! out: the session's settings and briefing, the microphone gate's
//! decisions and levels, when replies began and sounded, tool results,
//! usage, and the wire's frames without their audio. It is written from
//! both the plugin and the session's thread.

use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use rig_harness::rig_core::live::{LinkObservation, LinkObserver};
use serde_json::{Value, json};

/// A handle on the trace's file, or on nothing when tracing is off.
#[derive(Clone, Debug, Default)]
pub struct Trace(Option<Arc<Mutex<File>>>);

/// The longest text a record keeps of one field.
const FIELD: usize = 6000;

/// `text` cut to [`FIELD`] characters.
fn cut(text: &str) -> &str {
    match text.char_indices().nth(FIELD) {
        Some((at, _)) => text.get(..at).unwrap_or_default(),
        None => text,
    }
}

/// Now, in milliseconds since the Unix epoch.
pub fn now_ms() -> u64 {
    let since = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    u64::try_from(since.as_millis()).unwrap_or(u64::MAX)
}

impl Trace {
    /// A trace appended to `file`; one that records nothing when the file
    /// cannot be opened.
    pub fn open(file: &Path) -> Self {
        let made = file.parent().map_or(Ok(()), std::fs::create_dir_all);
        let opened = made.and_then(|()| File::options().create(true).append(true).open(file));
        Self(opened.ok().map(|file| Arc::new(Mutex::new(file))))
    }

    /// Whether it records.
    pub fn on(&self) -> bool {
        self.0.is_some()
    }

    /// Records `fields`, a JSON object, as a `kind`.
    pub fn record(&self, kind: &str, fields: Value) {
        let Some(file) = &self.0 else {
            return;
        };
        let mut record = serde_json::Map::new();
        record.insert("at_ms".to_owned(), json!(now_ms()));
        record.insert("t".to_owned(), json!(kind));
        if let Value::Object(fields) = fields {
            for (name, value) in fields {
                let value = match value {
                    Value::String(text) => Value::String(cut(&text).to_owned()),
                    other => other,
                };
                record.insert(name, value);
            }
        }
        if let (Ok(mut file), Ok(line)) = (file.lock(), serde_json::to_string(&record)) {
            // A trace that cannot be written is lost; the session goes on.
            drop(writeln!(file, "{line}"));
        }
    }
}

/// The wire's frames, without audio, and the machine's own decisions.
impl LinkObserver for Trace {
    fn observe(&self, observation: LinkObservation<'_>) {
        match observation {
            LinkObservation::Startup { frame } => self.record("wire_startup", json!({"frame": frame})),
            LinkObservation::Sent { frame, .. } => self.record("wire_sent", json!({"frame": frame})),
            LinkObservation::Received { frame } => {
                // A long response.done can put usage beyond the trace's text limit.
                // The link observer already withholds audio frames.
                if let Ok(value) = serde_json::from_str::<Value>(frame)
                    && let Some(usage) = value.pointer("/response/usage")
                        .or_else(|| value.get("usageMetadata"))
                        .or_else(|| value.get("usage"))
                        .filter(|usage| usage.is_object())
                {
                    self.record("usage", json!({
                        "event": value.get("type"), "response_id": value.pointer("/response/id"),
                        "usage": usage,
                    }));
                }
                self.record("wire_received", json!({"frame": frame}));
            }
            LinkObservation::StartupOutcome(outcome) => {
                self.record("startup", json!({"outcome": format!("{outcome:?}")}));
            }
            LinkObservation::Decision { kind, detail } => {
                self.record("decision", json!({"kind": kind, "detail": detail}));
            }
            LinkObservation::Health(_) => {}
        }
    }
}

#[cfg(test)]
mod tests;
