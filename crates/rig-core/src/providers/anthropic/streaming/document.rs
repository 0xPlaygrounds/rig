//! The Messages reassembler: a streamed reply rebuilt into the `Message` a
//! unary reply is, so one reading of `raw` serves both.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value, json};

use super::MessagesEvent;
use crate::wire::document::{Reassemble, keep, slot};

/// Rebuilds the `Message` a streamed Messages reply adds up to.
///
/// `message_start.message` is the skeleton. Each `content_block_start`
/// appends its block to `content`, whatever its wire index says. Text,
/// thinking and signature deltas append; `input_json_delta` fragments are
/// parsed into the block's `input` at `content_block_stop` (`{}` when none
/// streamed); a `citations_delta` appends to `citations`; any other delta
/// merges into its block as the decoder merges it. `message_delta` folds
/// its fields and its cumulative `usage` over the skeleton. A whole
/// `message` frame is the document. A reply that failed or was cut short
/// yields the message so far, and one that stated none yields `Null`.
#[derive(Debug, Default)]
pub struct Message {
    /// The message so far; `None` until a frame states part of it.
    message: Option<Map<String, Value>>,
    /// The input JSON streamed to each block not yet stopped.
    inputs: BTreeMap<usize, String>,
    closed: BTreeSet<usize>,
    positions: BTreeMap<usize, usize>,
    replays: super::Replays,
}

impl Message {
    fn message(&mut self) -> &mut Map<String, Value> {
        self.message.get_or_insert_with(Map::new)
    }

    /// The block at `index` in `content`, when one was placed there.
    fn block(&mut self, index: usize) -> Option<&mut Map<String, Value>> {
        let index = self.positions.get(&index).copied()?;
        self.message
            .as_mut()?
            .get_mut("content")?
            .as_array_mut()?
            .get_mut(index)?
            .as_object_mut()
    }

    /// Append a new block to `content`, mapping its wire index to where it
    /// went for subsequent deltas. The wire index never sizes `content`.
    fn place(&mut self, index: usize, block: Map<String, Value>) {
        if let Some(Value::Array(content)) = slot(self.message(), "content", Value::Array) {
            let position = content.len();
            content.push(Value::Object(block));
            self.positions.insert(index, position);
        }
    }

    fn delta(&mut self, index: usize, delta: &Map<String, Value>) {
        let kind = delta
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        // A gateway that skips `content_block_start` still streams the
        // block's text, so the first delta opens it, as the decoder does.
        if self.block(index).is_none() {
            let opened = match kind {
                "text_delta" => json!({"type": "text", "text": ""}),
                "thinking_delta" => json!({"type": "thinking", "thinking": ""}),
                _ => Value::Null,
            };
            if let Value::Object(block) = opened {
                self.place(index, block);
            }
        }
        if kind == "input_json_delta" {
            if let Some(fragment) = delta.get("partial_json").and_then(Value::as_str) {
                self.inputs.entry(index).or_default().push_str(fragment);
            }
            return;
        }
        let Some(block) = self.block(index) else {
            return;
        };
        if kind == "text_delta"
            && delta.len() == 2
            && let Some(Value::String(fragment)) = delta.get("text")
            && let Some(Value::String(existing)) = block.get_mut("text")
        {
            existing.push_str(fragment);
            return;
        }
        if kind == "thinking_delta"
            && delta.len() == 2
            && let Some(Value::String(fragment)) = delta.get("thinking")
            && let Some(Value::String(existing)) = block.get_mut("thinking")
        {
            existing.push_str(fragment);
            return;
        }
        if kind == "citations_delta" {
            let citation = delta.get("citation").cloned().unwrap_or_default();
            if let Some(Value::Array(citations)) = slot(block, "citations", Value::Array) {
                citations.push(citation);
            }
            return;
        }
        let mut item = Value::Object(std::mem::take(block));
        crate::operation::completion::merge(&mut item, delta);
        if let Value::Object(item) = item {
            *block = item;
        }
    }

    /// Set the `input` of the block at `index` from the JSON streamed to
    /// it. Input that does not parse leaves the input the block opened
    /// with.
    fn settle(&mut self, index: usize) {
        let Some(json) = self.inputs.remove(&index) else {
            return;
        };
        let Ok(input) = crate::json_utils::parse_tool_arguments(&json) else {
            return;
        };
        if let Some(block) = self.block(index) {
            block.insert("input".to_owned(), input);
        }
    }

    fn message_delta(&mut self, event: &MessagesEvent) {
        if let Some(Value::Object(delta)) = event.fields.get("delta") {
            let message = self.message();
            for (key, value) in delta {
                keep(message, key, value);
            }
        }
        if let Some(Value::Object(terminal)) = event.fields.get("usage") {
            let usage = self
                .message()
                .entry("usage")
                .or_insert_with(|| Value::Object(Map::new()));
            if !usage.is_object() {
                *usage = Value::Object(Map::new());
            }
            if let Value::Object(usage) = usage {
                // Zero input is how some gateways leave the count out of
                // `message_delta`, as the decoder reads it.
                let started = usage
                    .get("input_tokens")
                    .and_then(Value::as_u64)
                    .is_some_and(|tokens| tokens > 0);
                for (key, value) in terminal {
                    if key == "input_tokens" && started && value.as_u64() == Some(0) {
                        continue;
                    }
                    keep(usage, key, value);
                }
            }
        }
    }
}

impl crate::wire::document::Serves<crate::operation::Completion> for Message {}

impl Reassemble<MessagesEvent> for Message {
    fn absorb(&mut self, event: &MessagesEvent) {
        match event.kind() {
            "message" => {
                if let Value::Object(message) = &event.fields {
                    self.message = Some(message.clone());
                    self.inputs.clear();
                }
            }
            "message_start" => {
                if let Some(Value::Object(start)) = event.fields.get("message")
                    && self.replays.message_start()
                {
                    let message = self.message();
                    for (key, value) in start {
                        keep(message, key, value);
                    }
                }
            }
            "content_block_start" => {
                // Only a closed index can be replayed. A block still open
                // keeps its first start, as the decoder's does.
                if let (Ok(index), Ok(block)) = (event.index(), event.item("content_block")) {
                    if self.closed.contains(&index) {
                        if !self.replays.takes(index, block) {
                            return;
                        }
                        self.closed.remove(&index);
                    } else if self.block(index).is_some() {
                        return;
                    } else {
                        self.replays.accept(index, block);
                    }
                    self.place(index, block.clone());
                }
            }
            "content_block_delta" => {
                if let (Ok(index), Ok(delta)) = (event.index(), event.item("delta"))
                    && !self.replays.replayed.contains(&index)
                {
                    self.delta(index, delta);
                }
            }
            "content_block_stop" => {
                if let Ok(index) = event.index()
                    && !self.replays.replayed.remove(&index)
                {
                    self.settle(index);
                    self.closed.insert(index);
                }
            }
            "message_delta" => self.message_delta(event),
            // `message_stop`, `ping` and `error` add nothing: a failed
            // reply keeps the message so far.
            _ => {}
        }
    }

    fn finish(mut self) -> Value {
        let open: Vec<usize> = self.inputs.keys().copied().collect();
        for index in open {
            self.settle(index);
        }
        self.message.map_or(Value::Null, Value::Object)
    }
}

#[cfg(test)]
mod tests;
