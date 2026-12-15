//! The Converse reassembler: a ConverseStream's events rebuild the
//! `ConverseOutput` a unary Converse call returns.

use std::collections::BTreeMap;

use rig_core::json_utils::Lenient;
use rig_core::wire::document::Reassemble;
use serde_json::{Map, Value};

use super::{Open, Projection, field, member};
use crate::completion::ConverseFrame;

/// A null only fills an absent key. Only event envelopes carry padding.
pub(super) fn merge(into: &mut Map<String, Value>, body: &Value, envelope: bool) {
    let Some(fields) = body.as_object() else {
        return;
    };
    for (key, value) in fields {
        if envelope && key == "p" {
            continue;
        }
        if !value.is_null() || !into.contains_key(key) {
            into.insert(key.clone(), value.clone());
        }
    }
}

impl Open {
    /// The block a `contentBlockStart` opens.
    fn started(kind: &str, body: &Value) -> Self {
        if kind == "toolUse" {
            return Self::call(body);
        }
        let fields = body.as_object().cloned().unwrap_or_default();
        match kind {
            "toolResult" => Self::RawResult {
                fields,
                content: Vec::new(),
            },
            "image" => Self::RawImage {
                fields,
                chunks: Vec::new(),
            },
            kind => Self::Other {
                kind: kind.to_owned(),
                fields,
            },
        }
    }
}

/// The `ConverseOutput` a ConverseStream adds up to.
///
/// `messageStart` gives `output.message.role`. Each `contentBlockStart` and
/// `contentBlockDelta`, by `contentBlockIndex`, builds
/// `output.message.content[i]`: text appends, and citations make it a
/// `citationsContent` block; reasoning text and signature append, and
/// redacted chunks join as bytes; a tool use's `input` appends and is
/// parsed as JSON; a tool result's content and an image's bytes collect.
/// `messageStop` gives `stopReason` and `additionalModelResponseFields`,
/// and `metadata` gives `usage`, `metrics`, `trace`, `performanceConfig`
/// and `serviceTier`. The stream's padding is dropped, and an exception
/// adds nothing. A whole reply is its own document.
#[derive(Debug, Default)]
pub struct ConverseOutput {
    role: Option<Value>,
    blocks: BTreeMap<u64, Open>,
    /// What `messageStop` and `metadata` state.
    top: Map<String, Value>,
    whole: Option<Value>,
}

impl rig_core::wire::document::Serves<rig_core::operation::Completion> for ConverseOutput {}

impl Reassemble<ConverseFrame> for ConverseOutput {
    fn absorb(&mut self, frame: &ConverseFrame) {
        let event = match frame {
            ConverseFrame::Whole(document) => {
                self.whole = Some(document.clone());
                return;
            }
            ConverseFrame::Event(event) => event,
        };
        let Some((kind, payload)) = member(event) else {
            return;
        };
        let index = payload.u64("contentBlockIndex").unwrap_or(0);
        match kind {
            "messageStart" => {
                if let Some(role) = payload.get("role") {
                    self.role = Some(role.clone());
                }
            }
            "contentBlockStart" => {
                if let Some((kind, body)) = payload.get("start").and_then(member) {
                    self.blocks.insert(index, Open::started(kind, body));
                }
            }
            "contentBlockDelta" => {
                if let Some((kind, body)) = payload.get("delta").and_then(member) {
                    self.blocks
                        .entry(index)
                        .or_insert_with(|| {
                            Open::implicit(kind)
                                .unwrap_or_else(|| Open::started(kind, &Value::Null))
                        })
                        .absorb(kind, body);
                }
            }
            "messageStop" | "metadata" => merge(&mut self.top, payload, true),
            _ => {}
        }
    }

    fn finish(self) -> Value {
        if let Some(whole) = self.whole {
            return whole;
        }
        let mut message = Map::new();
        if let Some(role) = self.role {
            message.insert("role".to_owned(), role);
        }
        if !self.blocks.is_empty() {
            let content = self
                .blocks
                .into_values()
                .map(|open| open.finish(Projection::Document).unwrap_or_default())
                .collect();
            message.insert("content".to_owned(), Value::Array(content));
        }
        let mut document = Map::new();
        if !message.is_empty() {
            document.insert(
                "output".to_owned(),
                field("message", Value::Object(message)),
            );
        }
        document.extend(self.top);
        if document.is_empty() {
            Value::Null
        } else {
            Value::Object(document)
        }
    }
}
