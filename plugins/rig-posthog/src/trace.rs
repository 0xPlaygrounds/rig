//! The whole session as one `$ai_trace`, sent when the app exits: the user's prompts as its
//! input and the main agent's last reply as its output, so the trace reads as what was asked and
//! what came of it. Both are written by people or the model, never by a tool.

use rig_core::conversation::AuthorKind;
use rig_core::effect::EffectRecord;
use rig_core::redact;
use rig_harness::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::capture::Captured;
use crate::event::{self, Session};

/// The event of the whole session.
pub const TRACE: &str = "$ai_trace";

/// Longest prompt kept, in characters.
const MAX_PROMPT: usize = 2000;

/// What the trace shows of the session. Kept with it, so the trace sent after a `/reload` or
/// `/resume` still starts at its first prompt.
#[derive(Resource, Reflect, Clone, Default, PartialEq, Serialize, Deserialize)]
#[reflect(opaque, Resource, Saved, Default, Clone, Serialize, Deserialize)]
pub struct Trace {
    prompts: Vec<String>,
    answer: Option<String>,
    failed: bool,
    started_ms: Option<u64>,
    finished_ms: Option<u64>,
}

impl Trace {
    /// Widens the session's span to `record`, and keeps it if it is a prompt from the user.
    pub fn learn(&mut self, record: &EffectRecord) {
        if let Some(at) = record.started_ms {
            self.started_ms = Some(self.started_ms.map_or(at, |started| started.min(at)));
        }
        if let Some(at) = record.finished_ms {
            self.finished_ms = Some(self.finished_ms.map_or(at, |finished| finished.max(at)));
        }
        if let Some(message) = MessageRecord::read(&record.kind)
            && message.author.kind == AuthorKind::User
        {
            let prompt = event::cut(&redact::text(message.text.trim()), MAX_PROMPT);
            if !prompt.is_empty() {
                self.prompts.push(prompt);
            }
        }
    }

    /// Takes a reply of the main agent: its text, if any, becomes the output.
    pub fn answered(&mut self, answer: &str, failed: bool) {
        if !answer.is_empty() {
            self.answer = Some(answer.to_owned());
        }
        self.failed = failed;
    }

    /// The `$ai_trace`, named `name`, or `None` before the user asked anything.
    pub fn event(&self, name: &str, session: &Session, captured: &Captured) -> Option<Value> {
        if self.prompts.is_empty() {
            return None;
        }
        let mut properties = Map::new();
        properties.insert("$ai_span_name".into(), json!(name));
        let prompts: Vec<_> = self
            .prompts
            .iter()
            .map(|prompt| json!({ "role": "user", "content": prompt }))
            .collect();
        properties.insert("$ai_input_state".into(), json!(prompts));
        if let Some(answer) = &self.answer {
            properties.insert(
                "$ai_output_state".into(),
                json!([{ "role": "assistant", "content": answer }]),
            );
        }
        if let (Some(started), Some(finished)) = (self.started_ms, self.finished_ms) {
            properties.insert(
                "$ai_latency".into(),
                json!(finished.saturating_sub(started) as f64 / 1000.0),
            );
        }
        properties.insert("$ai_is_error".into(), json!(self.failed));
        Some(event::shared(
            TRACE,
            properties,
            self.finished_ms,
            session,
            captured,
        ))
    }
}
