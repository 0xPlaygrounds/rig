// The design, prompts and logic of this module are ported from the pi coding agent's compaction
// (https://github.com/badlogic/pi-mono, packages/coding-agent/src/core/compaction), under its
// license:
//
// MIT License
//
// Copyright (c) 2025 Mario Zechner
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! When to compact, where to cut, and the summary requests: pure functions over a conversation's
//! messages. The caller sends the requests, reads the replies with [`summary_text`] and puts the
//! summary in with [`apply_summary`](crate::apply_summary).

use std::borrow::Borrow;
use std::collections::BTreeSet;
use std::sync::Arc;

use rig_core::catalog::ModelSpec;
use rig_core::completion::{
    AssistantContent, CompletionRequest, CompletionResponse, Message, Reasoning, UnsupportedOption,
};
use rig_core::conversation::Conversation;
use rig_core::message::{StopReason, ToolResultContent, UserContent};
use serde::{Deserialize, Serialize};

use super::{SummaryState, summarized_prefix};

/// When compaction runs and how much it keeps: `[compaction]` in settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CompactionSettings {
    /// Whether a conversation is compacted on its own: near the window, and after a request
    /// refused as too long or a reply the window cut short. `/compact` works either way.
    pub enabled: bool,
    /// Tokens of the model's input limit kept free for the reply.
    pub reserve_tokens: u64,
    /// About how many tokens of the newest messages stay as they are.
    pub keep_recent_tokens: u64,
}

impl Default for CompactionSettings {
    /// Enabled, 16384 tokens reserved, 20000 kept.
    fn default() -> Self {
        Self {
            enabled: true,
            reserve_tokens: 16_384,
            keep_recent_tokens: 20_000,
        }
    }
}

impl CompactionSettings {
    /// Whether a context of `context_tokens` in a window of `context_window` tokens is compacted
    /// on its own: when enabled and it leaves less than the reserve free.
    pub fn should_compact(&self, context_tokens: u64, context_window: u64) -> bool {
        self.enabled && context_tokens > context_window.saturating_sub(self.reserve_tokens)
    }
}

/// Characters an image counts for.
const ESTIMATED_IMAGE_CHARS: u64 = 4_800;

/// The length of `text` in UTF-16 code units, as JavaScript counts it.
fn chars(text: &str) -> u64 {
    if text.is_ascii() {
        return text.len() as u64;
    }
    let mut count = 0u64;
    for &byte in text.as_bytes() {
        if byte < 0x80 || (0xC0..0xF0).contains(&byte) {
            count += 1;
        } else if byte >= 0xF0 {
            count += 2;
        }
    }
    count
}

/// Per-byte UTF-16 code unit contribution of a UTF-8 byte inside a
/// `serde_json`-escaped string (excluding surrounding quotes).
const UTF16_JSON_LEN: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        #[allow(clippy::indexing_slicing)]
        {
            table[i] = match i as u8 {
                b'"' | b'\\' | 0x08 | 0x0C | b'\n' | b'\r' | b'\t' => 2,
                0x00..=0x1F => 6,
                0x20..=0x7F => 1,
                0x80..=0xBF => 0,
                0xC0..=0xEF => 1,
                0xF0..=0xFF => 2,
            };
        }
        i += 1;
    }
    table
};

/// Exact UTF-16 code unit count of a JSON-escaped string (excluding surrounding
/// quotes), matching `serde_json::to_string`.
#[allow(clippy::indexing_slicing)]
fn json_escaped_utf16_len(text: &str) -> u64 {
    let bytes = text.as_bytes();
    let (mut a0, mut a1, mut a2, mut a3) = (0u64, 0u64, 0u64, 0u64);
    let mut chunks = bytes.chunks_exact(4);
    for chunk in &mut chunks {
        if let [b0, b1, b2, b3] = *chunk {
            a0 += u64::from(UTF16_JSON_LEN[usize::from(b0)]);
            a1 += u64::from(UTF16_JSON_LEN[usize::from(b1)]);
            a2 += u64::from(UTF16_JSON_LEN[usize::from(b2)]);
            a3 += u64::from(UTF16_JSON_LEN[usize::from(b3)]);
        }
    }
    let mut total = a0 + a1 + a2 + a3;
    for &b in chunks.remainder() {
        total += u64::from(UTF16_JSON_LEN[usize::from(b)]);
    }
    total
}

/// Exact UTF-16 code unit count of a JSON object map serialized by `serde_json`.
fn map_utf16_len(map: &serde_json::Map<String, serde_json::Value>) -> u64 {
    let mut len = 2u64.saturating_add(map.len().saturating_sub(1) as u64);
    for (key, val) in map {
        // `"key":val` adds 2 quotes + 1 colon around the escaped key.
        len = len
            .saturating_add(3)
            .saturating_add(json_escaped_utf16_len(key))
            .saturating_add(json_utf16_len(val));
    }
    len
}

/// Exact UTF-16 code unit count of `serde_json::to_string(value)` without
/// allocating a `String`.
fn json_utf16_len(value: &serde_json::Value) -> u64 {
    match value {
        serde_json::Value::Null => 4,
        serde_json::Value::Bool(true) => 4,
        serde_json::Value::Bool(false) => 5,
        serde_json::Value::Number(number) => {
            struct Counter(u64);
            impl std::io::Write for Counter {
                fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                    self.0 = self.0.saturating_add(buf.len() as u64);
                    Ok(buf.len())
                }
                fn flush(&mut self) -> std::io::Result<()> {
                    Ok(())
                }
            }
            let mut counter = Counter(0);
            let _ = serde_json::to_writer(&mut counter, number);
            counter.0
        }
        serde_json::Value::String(text) => 2u64.saturating_add(json_escaped_utf16_len(text)),
        serde_json::Value::Array(items) => {
            let mut len = 2u64.saturating_add(items.len().saturating_sub(1) as u64);
            for item in items {
                len = len.saturating_add(json_utf16_len(item));
            }
            len
        }
        serde_json::Value::Object(map) => map_utf16_len(map),
    }
}

/// Characters of tool-result content, an image as [`ESTIMATED_IMAGE_CHARS`].
fn result_chars(content: &[ToolResultContent]) -> u64 {
    content
        .iter()
        .map(|part| match part {
            ToolResultContent::Text(text) => chars(&text.text),
            ToolResultContent::Image(_) => ESTIMATED_IMAGE_CHARS,
            ToolResultContent::Json { value } => json_utf16_len(value),
        })
        .fold(0, u64::saturating_add)
}

/// Calls `visit` with the character count of each message pi would make of
/// `message`: each tool result is a message of its own, beside the rest of a
/// user message.
fn for_each_message_chars(message: &Message, mut visit: impl FnMut(u64)) {
    match message {
        Message::System { content } => visit(chars(content)),
        Message::User { content } => {
            let mut rest = None::<u64>;
            for item in content {
                match item {
                    UserContent::ToolResult(result) => visit(result_chars(&result.content)),
                    UserContent::Text(text) => {
                        rest = Some(rest.unwrap_or(0).saturating_add(chars(&text.text)));
                    }
                    UserContent::Image(_) => {
                        rest = Some(rest.unwrap_or(0).saturating_add(ESTIMATED_IMAGE_CHARS));
                    }
                    _ => rest = Some(rest.unwrap_or(0)),
                }
            }
            if let Some(rest) = rest {
                visit(rest);
            }
        }
        Message::Assistant(reply) => {
            let total = reply
                .content
                .iter()
                .map(|item| match item {
                    AssistantContent::Text(text) => chars(&text.text),
                    AssistantContent::Reasoning(reasoning) => chars(&reasoning.text),
                    AssistantContent::ToolCall(call) => chars(call.function.name.as_str())
                        .saturating_add(map_utf16_len(&call.function.arguments)),
                    _ => 0,
                })
                .fold(0, u64::saturating_add);
            visit(total);
        }
    }
}

/// The estimated tokens of `message`, at four characters a token, rounded up: on the high side,
/// as pi's compaction counts. Each tool result counts as a message of its own, rounded apart,
/// beside the rest of a user message.
pub fn estimate_message_tokens(message: &Message) -> u64 {
    let mut total = 0u64;
    for_each_message_chars(message, |count| {
        total = total.saturating_add(count.div_ceil(4));
    });
    total
}

/// The estimated tokens of `messages` ([`estimate_message_tokens`]).
pub fn estimate_tokens(messages: &[impl Borrow<Message>]) -> u64 {
    messages
        .iter()
        .map(|message| estimate_message_tokens(message.borrow()))
        .fold(0, u64::saturating_add)
}

/// Tokens of `chars` characters at pi-ai's 3.5 characters a token, rounded up.
fn provider_tokens(chars: u64) -> u64 {
    chars.saturating_mul(2).div_ceil(7)
}

/// The tokens of a request as pi-ai's provider layer estimates them before it fits the output
/// limit: the `system` prompt and the `tools` (their definitions as JSON) and each message at 3.5
/// characters a token, or, with an `anchor` (the tokens reported for the reply at that index), that
/// count plus an estimate of the messages after it.
pub fn request_tokens(
    (system, tools): (Option<&str>, Option<&str>),
    messages: &[impl Borrow<Message>],
    anchor: Option<(u64, usize)>,
) -> u64 {
    let estimate = |messages: &[_]| {
        let mut total = 0u64;
        for message in messages {
            for_each_message_chars(Borrow::<Message>::borrow(message), |count| {
                total = total.saturating_add(provider_tokens(count));
            });
        }
        total
    };
    if let Some((tokens, at)) = anchor {
        let after = messages.get(at.saturating_add(1)..).unwrap_or_default();
        return tokens.saturating_add(estimate(after));
    }
    let system = system.map_or(0, |text| provider_tokens(chars(text)));
    let tools = tools.map_or(0, |json| provider_tokens(chars(json)));
    system
        .saturating_add(tools)
        .saturating_add(estimate(messages))
}

/// Whether `message` answers tool calls: a user message holding a tool result.
fn is_tool_result(message: &Message) -> bool {
    matches!(message, Message::User { content } if content.iter().any(|item| matches!(item, UserContent::ToolResult(_))))
}

/// Whether `message` starts a turn: a user or system message that is no tool result.
fn is_turn_start(message: &Message) -> bool {
    !matches!(message, Message::Assistant(_)) && !is_tool_result(message)
}

/// For each of `messages`, whether a compaction may keep from it: no tool result, and nothing
/// between a call and its result, so a result is never kept without its call. Keeping from the
/// reply that made a call keeps its results too.
fn cut_points(messages: &[Arc<Message>]) -> Vec<bool> {
    let mut allowed: Vec<bool> = messages
        .iter()
        .map(|message| !is_tool_result(message))
        .collect();
    let mut calls: Vec<(usize, &rig_core::message::CallId)> = Vec::new();
    for (at, message) in messages.iter().enumerate() {
        match &**message {
            Message::Assistant(reply) => {
                calls.extend(reply.tool_calls().map(|call| (at, &call.id)))
            }
            Message::User { content } => {
                for result in content.iter().filter_map(UserContent::as_tool_result) {
                    let made = calls.iter().rev().find(|(_, id)| **id == result.call);
                    if let Some(&(made, _)) = made {
                        for inside in allowed.iter_mut().take(at.saturating_add(1)).skip(made + 1) {
                            *inside = false;
                        }
                    }
                }
            }
            Message::System { .. } => {}
        }
    }
    allowed
}

/// Whether a compaction of `messages` may keep from index `at`: from a message outside every
/// tool exchange that is no tool result, or from the end, keeping none.
pub(crate) fn may_keep_from(messages: &[Arc<Message>], at: usize) -> bool {
    at == messages.len() || cut_points(messages).get(at) == Some(&true)
}

/// The index of the first message kept by the cut of `messages[start..end]` that keeps about
/// `keep_recent_tokens`: walking back from the newest message until that many are counted, it
/// cuts at the nearest message at or after that point that is no tool result and lies outside
/// every tool exchange. Cut at a reply, its results stay after it, and the turn it is part of is
/// split. With nothing to cut at, it keeps from `start`. After an overflow (`overflowed`), a last
/// message over the budget alone, or a trailing tool exchange over it with no cut point after its
/// call, is summarized too, as the turn's earlier part, since sending it again would overflow
/// again.
pub fn find_cut_point(
    messages: &[Arc<Message>],
    (start, end): (usize, usize),
    keep_recent_tokens: u64,
    overflowed: bool,
) -> usize {
    let end = end.min(messages.len());
    let allowed = cut_points(messages);
    let cut_points: Vec<usize> = (start..end)
        .filter(|&at| allowed.get(at).copied().unwrap_or(false))
        .collect();
    let Some(&first) = cut_points.first() else {
        return start;
    };
    let mut cut = first;
    let mut accumulated = 0u64;
    for at in (start..end).rev() {
        let tokens = messages
            .get(at)
            .map_or(0, |message| estimate_message_tokens(message));
        if tokens == 0 {
            continue;
        }
        accumulated = accumulated.saturating_add(tokens);
        if accumulated >= keep_recent_tokens {
            // Trailing tool results over the budget keep the reply that called them.
            let after = cut_points
                .iter()
                .copied()
                .find(|&candidate| candidate >= at);
            cut = after.or(cut_points.last().copied()).unwrap_or(first);
            if overflowed && (after.is_none() || cut.saturating_add(1) == end) {
                cut = end;
            }
            break;
        }
    }
    cut
}

/// When keeping from `first_kept` splits a turn (it keeps from a reply, or nothing of the last
/// turn), the index of the message that started that turn, at or after `start`.
fn split_turn_start(messages: &[Arc<Message>], start: usize, first_kept: usize) -> Option<usize> {
    let starts = |at: usize| messages.get(at).is_some_and(|it| is_turn_start(it));
    let last = messages.len().checked_sub(1)?;
    (!starts(first_kept)).then(|| (start..=first_kept.min(last)).rev().find(|&at| starts(at)))?
}

/// A compaction ready to summarize ([`prepare_compaction`]).
#[derive(Clone, Debug, PartialEq)]
pub struct CompactionPreparation {
    /// Every message the summary replaces, as the conversation holds them now: all before the
    /// first one kept, earlier summaries included.
    pub replaces: Vec<Arc<Message>>,
    /// The messages summarized into the history summary, after the earlier summaries.
    pub to_summarize: Vec<Arc<Message>>,
    /// When the cut splits a turn, that turn's messages before the cut, summarized apart.
    pub turn_prefix: Vec<Arc<Message>>,
    /// The newest compaction's state, an empty one included, as pi keeps it; `None` before the
    /// first compaction.
    pub previous: Option<SummaryState>,
    /// The files read and not changed, and the files changed, by every summarized message and
    /// earlier compaction.
    pub files: FileLists,
}

/// The files a compaction lists after its summary.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FileLists {
    /// Files only read, sorted.
    pub read_files: Vec<String>,
    /// Files edited or written, sorted.
    pub modified_files: Vec<String>,
}

/// What a compaction of `conversation`, keeping about `keep_recent_tokens`, summarizes, or `None`
/// when nothing would be, as when nothing was added since the last one
/// ([`already_compacted`](super::already_compacted)); `overflowed` after the provider refused a
/// request as too long ([`find_cut_point`]), which is compacted for even then, as the summary
/// before it may have gone in after its prompt. The earlier summaries ([`summarized_prefix`])
/// are never cut again: the new summary updates the newest one.
pub fn prepare_compaction(
    conversation: &Conversation,
    keep_recent_tokens: u64,
    overflowed: bool,
) -> Option<CompactionPreparation> {
    if !overflowed && super::already_compacted(conversation) {
        return None;
    }
    let messages = conversation.messages();
    let range = (summarized_prefix(conversation), messages.len());
    let first_kept = find_cut_point(messages, range, keep_recent_tokens, overflowed);
    prepare_compaction_at(conversation, first_kept)
}

/// What a compaction of `conversation` that keeps from message `first_kept` summarizes: the
/// messages after the earlier summaries and before it (or before the start of the turn it
/// splits), and a split turn's earlier part. `None` when `first_kept` replaces no message after
/// the earlier summaries, lies past the end, or would keep a tool result without its call.
pub fn prepare_compaction_at(
    conversation: &Conversation,
    first_kept: usize,
) -> Option<CompactionPreparation> {
    let messages = conversation.messages();
    let start = summarized_prefix(conversation);
    if first_kept <= start || !may_keep_from(messages, first_kept) {
        return None;
    }
    let turn_start = split_turn_start(messages, start, first_kept);
    let to_summarize = messages.get(start..turn_start.unwrap_or(first_kept))?;
    let turn_prefix = turn_start.and_then(|turn_start| messages.get(turn_start..first_kept));
    let turn_prefix = turn_prefix.unwrap_or_default();
    let previous = (start > 0).then(|| super::summary_state(conversation));
    let mut ops = FileOperations::default();
    if let Some(state) = &previous {
        ops.read.extend(state.read_files.iter().cloned());
        ops.edited.extend(state.modified_files.iter().cloned());
    }
    for message in to_summarize.iter().chain(turn_prefix) {
        ops.extract(message);
    }
    Some(CompactionPreparation {
        replaces: messages.get(..first_kept)?.to_vec(),
        to_summarize: to_summarize.to_vec(),
        turn_prefix: turn_prefix.to_vec(),
        previous,
        files: ops.lists(),
    })
}

/// The files the built-in file tools were called with.
#[derive(Default)]
struct FileOperations {
    read: BTreeSet<String>,
    written: BTreeSet<String>,
    edited: BTreeSet<String>,
}

impl FileOperations {
    /// Adds the `path` of each `read`, `write` and `edit` call of `message`.
    fn extract(&mut self, message: &Message) {
        let Message::Assistant(reply) = message else {
            return;
        };
        for call in reply.tool_calls() {
            let Some(path) = call
                .function
                .arguments
                .get("path")
                .and_then(|path| path.as_str())
                .filter(|path| is_listed(path))
            else {
                continue;
            };
            let set = match call.function.name.as_str() {
                "read" => &mut self.read,
                "write" => &mut self.written,
                "edit" => &mut self.edited,
                _ => continue,
            };
            set.insert(path.to_owned());
        }
    }

    /// The files only read, and the files changed.
    fn lists(&self) -> FileLists {
        let modified: BTreeSet<&String> = self.edited.iter().chain(&self.written).collect();
        FileLists {
            read_files: self
                .read
                .iter()
                .filter(|path| !modified.contains(path))
                .cloned()
                .collect(),
            modified_files: modified.into_iter().cloned().collect(),
        }
    }
}

/// Whether a file list holds `path`: not an empty one, and not one over several lines, which
/// would read back as several.
fn is_listed(path: &str) -> bool {
    !path.is_empty() && !path.contains('\n')
}

/// The file lists as tags after a summary, or nothing when both are empty.
pub(crate) fn format_file_operations(read_files: &[String], modified_files: &[String]) -> String {
    let lists = [
        ("read-files", read_files),
        ("modified-files", modified_files),
    ];
    let mut text = String::new();
    for (tag, files) in lists {
        let files = files.iter().map(String::as_str);
        let files: Vec<&str> = files.filter(|path| is_listed(path)).collect();
        if !files.is_empty() {
            text.push_str(&format!("\n\n<{tag}>\n{}\n</{tag}>", files.join("\n")));
        }
    }
    text
}

/// `body` without the file list tagged `tag` that [`format_file_operations`] put at its end, and
/// that list; all of `body` and no files when it ends in none.
pub(crate) fn take_file_list<'t>(body: &'t str, tag: &str) -> (&'t str, Vec<String>) {
    let (open, close) = (format!("\n\n<{tag}>\n"), format!("\n</{tag}>"));
    let listed = body.strip_suffix(close.as_str());
    match listed.and_then(|listed| listed.rsplit_once(open.as_str())) {
        Some((rest, files)) => (rest, files.split('\n').map(str::to_owned).collect()),
        None => (body, Vec::new()),
    }
}

/// `summary` without the file lists a model wrote at its end, as one that copies the previous
/// summary's does: rig lists the files itself, from the tool calls.
pub(crate) fn without_file_lists(summary: &str) -> &str {
    let mut text = summary;
    loop {
        let end = text.trim_end();
        let tagged = ["read-files", "modified-files"]
            .into_iter()
            .find_map(|tag| {
                let listed = end.strip_suffix(&format!("</{tag}>"))?;
                listed.rfind(&format!("<{tag}>"))
            });
        match tagged.and_then(|at| end.get(..at)) {
            Some(before) => text = before.trim_end(),
            None => return text,
        }
    }
}

/// The most characters of a tool result a summary request shows.
const TOOL_RESULT_MAX_CHARS: usize = 2_000;

/// `text` cut to `max_chars` UTF-16 code units, saying how many more there were. A character
/// that would straddle the cut is left out whole.
fn truncate_for_summary(text: &str, max_chars: usize) -> String {
    let total = text.encode_utf16().count();
    if total <= max_chars {
        return text.to_owned();
    }
    format!(
        "{}\n\n[... {} more characters truncated]",
        text.get(..head_end(text, max_chars)).unwrap_or_default(),
        total - max_chars
    )
}

/// `messages` as labeled text, so the model reads them rather than continues them. Thinking is
/// left out, and tool results are cut to 2000 characters.
pub fn serialize_conversation(messages: &[impl Borrow<Message>]) -> String {
    let parts: Vec<String> = messages
        .iter()
        .flat_map(|message| message_parts(message.borrow()))
        .collect();
    parts.join("\n\n")
}

/// What separates two parts of a serialized conversation.
const PART_SEPARATOR_CHARS: u64 = 2;

/// The most UTF-16 code units of text that `budget` tokens hold at 3.5 characters a token, the
/// inverse of [`provider_tokens`].
fn budget_chars(budget: u64) -> u64 {
    budget.saturating_mul(7) / 2
}

/// The number of messages in the longest prefix of `messages` whose serialization
/// ([`serialize_conversation`]) fits `budget` tokens; at least one when there are any, so a
/// message over the budget alone is a prefix of its own, which [`serialize_bounded`] shortens.
pub fn fit_prefix(messages: &[impl Borrow<Message>], budget: u64) -> usize {
    let allowed = budget_chars(budget);
    let mut used = None::<u64>;
    for (at, message) in messages.iter().enumerate() {
        // Messages with nothing serialized before this one stay in its chunk.
        let had_before = used.is_some();
        for part in message_parts(message.borrow()) {
            let separator = used.map_or(0, |_| PART_SEPARATOR_CHARS);
            let total = used
                .unwrap_or(0)
                .saturating_add(separator)
                .saturating_add(chars(&part));
            if total > allowed {
                return if had_before { at } else { at + 1 };
            }
            used = Some(total);
        }
    }
    messages.len()
}

/// [`serialize_conversation`] held to `budget` tokens (by `provider_tokens`), always: the same
/// text when it fits, else each part longer than a common length, note included, is cut to its
/// head and tail around a note of how much was left out, user and assistant text and tool
/// arguments as well as tool results. A part no longer than its note is never cut. When even
/// that does not fit, the whole text is cut to its head and tail, and below the length of that
/// note it is cut to its head alone. Characters are never split.
pub fn serialize_bounded(messages: &[impl Borrow<Message>], budget: u64) -> String {
    let parts: Vec<String> = messages
        .iter()
        .flat_map(|message| message_parts(message.borrow()))
        .collect();
    let lengths: Vec<u64> = parts.iter().map(|part| chars(part)).collect();
    let separators = PART_SEPARATOR_CHARS.saturating_mul(lengths.len().saturating_sub(1) as u64);
    let allowed = budget_chars(budget);
    // At most what a part becomes held to `cap`, which never shrinks as `cap` grows.
    let cost = |cap: u64| {
        lengths
            .iter()
            .map(|&length| match cuts(length, cap) {
                true => cap.max(marker_chars(length)),
                false => length,
            })
            .fold(separators, u64::saturating_add)
    };
    let longest = lengths.iter().copied().max().unwrap_or(0);
    if cost(longest) <= allowed {
        return parts.join("\n\n");
    }
    if cost(0) > allowed {
        return head_and_tail(&parts.join("\n\n"), allowed);
    }
    // The largest common length every part is held to.
    let (mut low, mut high) = (0, longest);
    while low < high {
        let middle = low + (high - low).div_ceil(2);
        match cost(middle) <= allowed {
            true => low = middle,
            false => high = middle - 1,
        }
    }
    let cut: Vec<String> = parts
        .iter()
        .zip(&lengths)
        .map(|(part, &length)| match cuts(length, low) {
            true => head_and_tail(part, low),
            false => part.clone(),
        })
        .collect();
    cut.join("\n\n")
}

/// Whether a part `length` characters long is cut when parts are held to `cap`: when it is
/// longer than both `cap` and its note.
fn cuts(length: u64, cap: u64) -> bool {
    length > cap && length > marker_chars(length)
}

/// `text` held to `allowed` UTF-16 code units: its head and tail around a note when at least one
/// character of `text` fits beside the note, else its head alone (never a marker-only string).
fn head_and_tail(text: &str, allowed: u64) -> String {
    let note = marker_chars(chars(text));
    match allowed.checked_sub(note) {
        Some(keep) if keep > 0 => elide(text, to_usize(keep)),
        _ => text
            .get(..head_end(text, to_usize(allowed)))
            .unwrap_or_default()
            .to_owned(),
    }
}

/// `value` as a `usize`, saturating.
fn to_usize(value: u64) -> usize {
    usize::try_from(value).unwrap_or(usize::MAX)
}

/// The byte index where the longest head of `text` of at most `units` UTF-16 code units ends,
/// never splitting a character.
fn head_end(text: &str, units: usize) -> usize {
    let mut counted = 0;
    let mut end = 0;
    for (at, character) in text.char_indices() {
        counted += character.len_utf16();
        if counted > units {
            break;
        }
        end = at + character.len_utf8();
    }
    end
}

/// The note in place of `left_out` characters an elided part leaves out.
fn marker(left_out: u64) -> String {
    format!("\n[... {left_out} characters truncated ...]\n")
}

/// The most characters the note of a part `length` characters long takes.
fn marker_chars(length: u64) -> u64 {
    chars(&marker(length))
}

/// `text` cut to about `keep` UTF-16 code units, half from its head and half from its tail around
/// a note of what was left out; `text` itself when it fits.
fn elide(text: &str, keep: usize) -> String {
    let total = text.encode_utf16().count();
    if total <= keep {
        return text.to_owned();
    }
    let head_units = keep / 2;
    let tail_units = keep - head_units;
    let head_bytes = head_end(text, head_units);
    let mut units = 0;
    let mut tail_start = text.len();
    for (at, character) in text.char_indices().rev() {
        units += character.len_utf16();
        if units > tail_units || at < head_bytes {
            break;
        }
        tail_start = at;
    }
    let head = text.get(..head_bytes).unwrap_or_default();
    let tail = text.get(tail_start..).unwrap_or_default();
    let left_out = total.saturating_sub(chars(head) as usize + chars(tail) as usize);
    format!("{head}{}{tail}", marker(left_out as u64))
}

/// The labeled parts of `message` in a serialized conversation.
fn message_parts(message: &Message) -> Vec<String> {
    let mut parts = Vec::new();
    match message {
        Message::System { content } if !content.is_empty() => {
            parts.push(format!("[User]: {content}"));
        }
        Message::System { .. } => {}
        Message::User { content } => {
            for result in content.iter().filter_map(UserContent::as_tool_result) {
                let text: String = result.content.iter().map(|part| part.to_text("")).collect();
                if !text.is_empty() {
                    parts.push(format!(
                        "[Tool result]: {}",
                        truncate_for_summary(&text, TOOL_RESULT_MAX_CHARS)
                    ));
                }
            }
            let text: String = content
                .iter()
                .filter_map(|item| match item {
                    UserContent::Text(text) => Some(text.text.as_str()),
                    _ => None,
                })
                .collect();
            if !text.is_empty() {
                parts.push(format!("[User]: {text}"));
            }
        }
        Message::Assistant(reply) => {
            let calls: Vec<String> = reply
                .tool_calls()
                .map(|call| {
                    let arguments: Vec<String> = call
                        .function
                        .arguments
                        .iter()
                        .map(|(key, value)| format!("{key}={value}"))
                        .collect();
                    format!("{}({})", call.function.name.as_str(), arguments.join(", "))
                })
                .collect();
            let texts: Vec<&str> = reply
                .content
                .iter()
                .filter_map(AssistantContent::as_text)
                .collect();
            if !texts.is_empty() {
                parts.push(format!("[Assistant]: {}", texts.join("\n")));
            }
            if !calls.is_empty() {
                parts.push(format!("[Assistant tool calls]: {}", calls.join("; ")));
            }
        }
    }
    parts
}

/// The system prompt of every summary request.
pub const SUMMARIZATION_SYSTEM_PROMPT: &str = "You are a context summarization assistant. Your task is to read a conversation between a user and an AI assistant, then produce a structured summary following the exact format specified.

Do NOT continue the conversation. Do NOT respond to any questions in the conversation. ONLY output the structured summary.";

const SUMMARIZATION_PROMPT: &str = "The messages above are a conversation to summarize. Create a structured context checkpoint summary that another LLM will use to continue the work.

Use this EXACT format:

## Goal
[What is the user trying to accomplish? Can be multiple items if the session covers different tasks.]

## Constraints & Preferences
- [Any constraints, preferences, or requirements mentioned by user]
- [Or \"(none)\" if none were mentioned]

## Progress
### Done
- [x] [Completed tasks/changes]

### In Progress
- [ ] [Current work]

### Blocked
- [Issues preventing progress, if any]

## Key Decisions
- **[Decision]**: [Brief rationale]

## Next Steps
1. [Ordered list of what should happen next]

## Critical Context
- [Any data, examples, or references needed to continue]
- [Or \"(none)\" if not applicable]

Keep each section concise. Preserve exact file paths, function names, and error messages.";

const UPDATE_SUMMARIZATION_PROMPT: &str = "The messages above are NEW conversation messages to incorporate into the existing summary provided in <previous-summary> tags.

Update the existing structured summary with new information. RULES:
- PRESERVE all existing information from the previous summary
- ADD new progress, decisions, and context from the new messages
- UPDATE the Progress section: move items from \"In Progress\" to \"Done\" when completed
- UPDATE \"Next Steps\" based on what was accomplished
- PRESERVE exact file paths, function names, and error messages
- If something is no longer relevant, you may remove it

Use this EXACT format:

## Goal
[Preserve existing goals, add new ones if the task expanded]

## Constraints & Preferences
- [Preserve existing, add new ones discovered]

## Progress
### Done
- [x] [Include previously done items AND newly completed items]

### In Progress
- [ ] [Current work - update based on progress]

### Blocked
- [Current blockers - remove if resolved]

## Key Decisions
- **[Decision]**: [Brief rationale] (preserve all previous, add new)

## Next Steps
1. [Update based on current state]

## Critical Context
- [Preserve important context, add new if needed]

Keep each section concise. Preserve exact file paths, function names, and error messages.";

const TURN_PREFIX_SUMMARIZATION_PROMPT: &str = "The messages above are earlier context from an ongoing conversation. Later messages are stored separately and do not need to be reconstructed.

Create a concise checkpoint of the user's request and the progress shown above. This checkpoint will be placed before the later messages so the conversation can continue with the necessary context.

## Original Request
[What did the user ask for?]

## Progress So Far
- [Key decisions and work completed in these messages]

## Context Needed to Continue
- [Information from these messages needed to understand the later work]

Only summarize information explicitly present above. Do not infer or recreate later messages.";

/// Tokens a request leaves free below the window besides its output, for an input counted higher
/// than estimated.
const CONTEXT_SAFETY_TOKENS: u64 = 4_096;

/// The share of the input also left free while that leaves [`MIN_OUTPUT_WITH_RATIO_MARGIN`].
const CONTEXT_SAFETY_PERCENT: u64 = 15;

/// The least output the ratio margin is kept for; below it only the fixed margin is.
const MIN_OUTPUT_WITH_RATIO_MARGIN: u64 = 32_768;

/// `max_tokens` fitted into `spec`'s context window after an input of `input_tokens`, leaving a
/// margin for an input counted higher than estimated: unchanged when the window is not known, and
/// never below 1.
pub fn clamp_max_tokens(spec: &ModelSpec, input_tokens: u64, max_tokens: u64) -> u64 {
    let Some(window) = spec
        .context_window
        .map(u64::from)
        .filter(|&window| window > 0)
    else {
        return max_tokens.max(1);
    };
    let ratio = input_tokens
        .saturating_mul(CONTEXT_SAFETY_PERCENT)
        .div_ceil(100);
    let margin = CONTEXT_SAFETY_TOKENS.max(ratio);
    let mut room = window.saturating_sub(input_tokens).saturating_sub(margin);
    if room < MIN_OUTPUT_WITH_RATIO_MARGIN {
        let fixed = window
            .saturating_sub(input_tokens)
            .saturating_sub(CONTEXT_SAFETY_TOKENS);
        room = MIN_OUTPUT_WITH_RATIO_MARGIN.min(fixed);
    }
    max_tokens.min(room.max(1))
}

/// The least output a summary request leaves room for, or the model's output limit when that is
/// lower ([`summary_input_budget`]).
pub const MIN_SUMMARY_OUTPUT: u64 = 4_096;

/// The most input tokens of a summary request to `spec`, by [`request_tokens`], beyond the
/// `overhead` of its system prompt and instructions, so that [`clamp_max_tokens`] still leaves it
/// [`MIN_SUMMARY_OUTPUT`]: the largest input `X` within the input limit for which
/// `X + max(4096, ceil(15% of X)) + output` fits the window. With no window known, the input
/// limit less the overhead. `Some(0)` when the overhead alone leaves no room; `None` when neither
/// is known.
pub fn summary_input_budget(spec: &ModelSpec, overhead: u64) -> Option<u64> {
    let limit = spec.input_limit().map(u64::from);
    let Some(window) = spec
        .context_window
        .map(u64::from)
        .filter(|&window| window > 0)
    else {
        return limit.map(|limit| limit.saturating_sub(overhead));
    };
    let output = spec.output_limit().map_or(MIN_SUMMARY_OUTPUT, |most| {
        MIN_SUMMARY_OUTPUT.min(u64::from(most))
    });
    let room = window.saturating_sub(output);
    let fixed = room.saturating_sub(CONTEXT_SAFETY_TOKENS);
    // `X + ceil(15X / 100) <= room` exactly when `115X <= 100 room`.
    let ratio = room.saturating_mul(100) / CONTEXT_SAFETY_PERCENT.saturating_add(100);
    let limit = limit.unwrap_or(u64::MAX);
    Some(fixed.min(ratio).min(limit).saturating_sub(overhead))
}

/// The tokens a summary request with the user message `prompt` costs before its conversation: the
/// system prompt and `prompt` by [`request_tokens`], and one for rounding the two apart.
fn prompt_overhead(prompt: &str) -> u64 {
    let system = Some(SUMMARIZATION_SYSTEM_PROMPT);
    let tokens = request_tokens((system, None), &[Message::user(prompt)], None);
    tokens.saturating_add(1)
}

/// The serialized `messages`, held to `budget` tokens when given ([`serialize_bounded`]).
fn conversation_text(messages: &[impl Borrow<Message>], budget: Option<u64>) -> String {
    match budget {
        Some(budget) => serialize_bounded(messages, budget),
        None => serialize_conversation(messages),
    }
}

/// The smaller of two budgets, either of which may be unbounded.
fn tighter(spec: Option<u64>, asked: Option<u64>) -> Option<u64> {
    match (spec, asked) {
        (Some(spec), Some(asked)) => Some(spec.min(asked)),
        (spec, asked) => spec.or(asked),
    }
}

/// A one-off summary request to `spec`: `system`, then `prompt` as the user's message, with the
/// `reasoning` effort when the model takes it and no prompt-cache writes. Its output limit is
/// `max_output` exactly when given, as a caller that fitted its own sets it, else the model's
/// output limit fitted by pi's clamp to the room the input leaves ([`clamp_max_tokens`]).
///
/// # Errors
///
/// When `spec` does not take its default options.
pub fn summarization_request(
    (system, prompt): (&str, String),
    spec: &ModelSpec,
    reasoning: Option<Reasoning>,
    max_output: Option<u64>,
) -> Result<CompletionRequest, UnsupportedOption> {
    let mut options = spec.default_options(reasoning);
    options.cache = None;
    if reasoning.is_some() && spec.validate(&options).is_err() {
        options.reasoning = None;
    }
    spec.validate(&options)?;
    // On a model that caches by default, explicitly none, which survives the defaults filled in
    // when the call starts; a model with no prompt cache is sent no cache option at all, as pi
    // passes its retention only to providers that take one.
    if spec.default_options(None).cache.is_some() {
        options.cache = Some(rig_core::completion::CacheRetention::None);
    }
    let input = request_tokens(
        (Some(system), None),
        &[Message::user(prompt.as_str())],
        None,
    );
    let request = CompletionRequest::new(Message::user(prompt))
        .preamble(system.to_owned())
        .options(options);
    let fitted = |most| clamp_max_tokens(spec, input, u64::from(most));
    let most = max_output.or_else(|| spec.output_limit().map(fitted));
    Ok(match most {
        Some(most) => request.max_tokens(most),
        None => request,
    })
}

/// `prompt` followed by the user's `instructions`, when there are any.
fn with_focus(prompt: &str, instructions: &str) -> String {
    let instructions = instructions.trim();
    if instructions.is_empty() {
        prompt.to_owned()
    } else {
        format!("{prompt}\n\nAdditional focus: {instructions}")
    }
}

/// The history summary prompt around `conversation`, updating `previous` when there is one.
fn history_prompt(conversation: &str, previous: Option<&str>, instructions: &str) -> String {
    let base = match previous {
        Some(_) => UPDATE_SUMMARIZATION_PROMPT,
        None => SUMMARIZATION_PROMPT,
    };
    let mut prompt = format!("<conversation>\n{conversation}\n</conversation>\n\n");
    if let Some(previous) = previous {
        prompt.push_str(&format!(
            "<previous-summary>\n{previous}\n</previous-summary>\n\n"
        ));
    }
    prompt.push_str(&with_focus(base, instructions));
    prompt
}

/// The split turn prompt around `conversation`.
fn turn_prefix_prompt(conversation: &str, instructions: &str) -> String {
    let prompt = format!(
        "# Conversation\n{conversation}\n\n# Instructions\n{TURN_PREFIX_SUMMARIZATION_PROMPT}"
    );
    with_focus(&prompt, instructions)
}

/// The most tokens of serialized conversation a history summary request to `spec` carries
/// ([`summary_request`]), updating `previous` and focused on `instructions`, by
/// [`summary_input_budget`]; `None` when neither `spec`'s window nor its input limit is known.
pub fn summary_budget(
    (previous, instructions): (Option<&SummaryState>, &str),
    spec: &ModelSpec,
) -> Option<u64> {
    let previous = previous.and_then(SummaryState::previous_summary);
    let empty = history_prompt("", previous.as_deref(), instructions);
    summary_input_budget(spec, prompt_overhead(&empty))
}

/// The most tokens of serialized conversation a split turn's summary request to `spec` carries
/// ([`turn_prefix_request`]), focused on `instructions`; `None` when neither `spec`'s window nor
/// its input limit is known.
pub fn turn_prefix_budget(instructions: &str, spec: &ModelSpec) -> Option<u64> {
    let empty = turn_prefix_prompt("", instructions);
    summary_input_budget(spec, prompt_overhead(&empty))
}

/// The request for the history summary of `messages` to `spec` with the `reasoning` effort,
/// updating `previous` (the newest summary, sent with its file lists) when it holds anything,
/// focused on `instructions`. The messages are serialized within `budget` tokens and within
/// [`summary_budget`], so the reply keeps room ([`serialize_bounded`]); unbounded only when
/// neither is known.
///
/// # Errors
///
/// As [`summarization_request`].
pub fn summary_request(
    messages: &[impl Borrow<Message>],
    (previous, instructions): (Option<&SummaryState>, &str),
    spec: &ModelSpec,
    reasoning: Option<Reasoning>,
    budget: Option<u64>,
) -> Result<CompletionRequest, UnsupportedOption> {
    let budget = tighter(summary_budget((previous, instructions), spec), budget);
    // An empty previous summary reads as none, as pi's `if (previousSummary)` reads it.
    let previous = previous.and_then(SummaryState::previous_summary);
    let conversation = conversation_text(messages, budget);
    let prompt = history_prompt(&conversation, previous.as_deref(), instructions);
    summarization_request((SUMMARIZATION_SYSTEM_PROMPT, prompt), spec, reasoning, None)
}

/// The request for the summary of a split turn's earlier part, `messages`, to `spec` with the
/// `reasoning` effort, focused on `instructions`, the messages held to `budget` tokens and
/// [`turn_prefix_budget`] as [`summary_request`] holds them.
///
/// # Errors
///
/// As [`summarization_request`].
pub fn turn_prefix_request(
    messages: &[impl Borrow<Message>],
    instructions: &str,
    spec: &ModelSpec,
    reasoning: Option<Reasoning>,
    budget: Option<u64>,
) -> Result<CompletionRequest, UnsupportedOption> {
    let budget = tighter(turn_prefix_budget(instructions, spec), budget);
    let conversation = conversation_text(messages, budget);
    let prompt = turn_prefix_prompt(&conversation, instructions);
    summarization_request((SUMMARIZATION_SYSTEM_PROMPT, prompt), spec, reasoning, None)
}

/// The history summary when a split turn's earlier part has no messages of its own to summarize:
/// the previous summary without its file lists, or a note that there is none.
pub fn no_history(previous: Option<&SummaryState>) -> String {
    previous
        .map_or("No prior history.", |state| &state.summary)
        .to_owned()
}

/// One summary of a split turn: the `history` summary, without file lists a model wrote at its
/// end, then its earlier part's `prefix`.
pub fn merge_split_turn(history: &str, prefix: &str) -> String {
    let history = without_file_lists(history);
    format!("{history}\n\n---\n\n**Turn Context (split turn):**\n\n{prefix}")
}

/// Why a summary reply cannot be used.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SummaryFailure {
    /// The reply failed, for this reason.
    #[error("{0} failed: {1}")]
    Failed(&'static str, String),
    /// The reply hit the output limit, so the summary is incomplete.
    #[error("{0} failed: generation hit the token cap and the summary is incomplete")]
    Truncated(&'static str),
    /// The model called a tool.
    #[error("{0} attempted to call a tool")]
    CalledTool(&'static str),
    /// The summary has no text.
    #[error("{0} failed: the summary is empty")]
    Empty(&'static str),
}

/// The summary in `response`, a reply to the request `label` names, its text parts joined by
/// newlines, or why it cannot become a session's checkpoint: an errored reply, one cut at the
/// output limit, one that calls a tool, or one with no text.
///
/// # Errors
///
/// [`SummaryFailure`].
pub fn summary_text(
    response: &CompletionResponse,
    label: &'static str,
) -> Result<String, SummaryFailure> {
    match response.stop() {
        StopReason::Error(why) | StopReason::Aborted(why) => {
            let why = if why.is_empty() {
                "Unknown error".to_owned()
            } else {
                why
            };
            Err(SummaryFailure::Failed(label, why))
        }
        StopReason::Length => Err(SummaryFailure::Truncated(label)),
        _ if response.tool_calls().next().is_some() => Err(SummaryFailure::CalledTool(label)),
        _ => {
            let texts: Vec<&str> = response
                .choice
                .iter()
                .filter_map(AssistantContent::as_text)
                .collect();
            let text = texts.join("\n");
            match text.trim().is_empty() {
                true => Err(SummaryFailure::Empty(label)),
                false => Ok(text),
            }
        }
    }
}

#[cfg(test)]
mod tests;
