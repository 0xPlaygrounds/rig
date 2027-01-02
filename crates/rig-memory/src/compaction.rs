//! Single-call conversation compaction: pick one cut point, render older messages
//! into one authority-weighted prompt bounded to the model's budget, and splice the
//! resulting summary atomically when the replaced prefix is unchanged.

use std::borrow::{Borrow, Cow};
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use rig_core::catalog::{ModelSpec, ReasoningSupport};
use rig_core::completion::{
    AssistantContent, CacheRetention, CompletionRequest, CompletionResponse, Effort, Message,
    Reasoning, UnsupportedOption,
};
use rig_core::conversation::{
    Author, Change, Conversation, Entry, MessageId, ResultFacts, Spliced, pairing,
};
use rig_core::error::{ResponseError, ResponseFault};
use rig_core::message::{StopReason, UserContent};
use serde::{Deserialize, Serialize};

use crate::session::Fold;
use crate::{SessionError, Store, message_estimate};

const OPENS: &str = "The conversation history before this point was compacted into the following summary:\n\n<summary>\n";
const CLOSES: &str = "\n</summary>";
const SUMMARY_OUTPUT: u64 = 4_096;
const SAFETY_TOKENS: u64 = 4_096;

const SYSTEM_PROMPT: &str = "You are a context summarization assistant. Produce a concise, \
structured summary so another assistant can continue seamlessly. Do NOT continue the conversation \
or answer questions. ONLY output the summary.";

const BODY_PROMPT: &str = "Create a structured checkpoint (under 2,000 tokens) prioritizing active \
user goals, constraints, and corrections over old detail. Keep exact file paths, symbols, \
commands, and errors needed to resume.\n\n\
## Goal\n## Constraints & Decisions\n## Progress (Done / In Progress)\n## Next Steps\n## Critical Context";

const UPDATE_PROMPT: &str = "Update <previous-summary> with the NEW messages into one replacement \
checkpoint. Carry forward open obligations, apply user corrections, and drop superseded plans.";

/// Settings under `[compaction]` controlling automatic threshold compaction.
#[derive(
    rig_core::schemars::JsonSchema, Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize,
)]
#[schemars(crate = "rig_core::schemars", extend("x-rig-public" = true))]
#[serde(default, deny_unknown_fields)]
pub struct CompactionSettings {
    /// Whether automatic threshold and overflow compaction runs. `/compact` works either way.
    pub enabled: bool,
    /// Input tokens kept free below the model's context window.
    pub reserve_tokens: u64,
    /// Approximate newest tokens kept verbatim after compaction.
    pub keep_recent_tokens: u64,
}

impl Default for CompactionSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            reserve_tokens: 16_384,
            keep_recent_tokens: 20_000,
        }
    }
}

impl CompactionSettings {
    /// Whether `context_tokens` leaves less than `reserve_tokens` free in `context_window`.
    pub fn should_compact(&self, context_tokens: u64, context_window: u64) -> bool {
        self.enabled && context_tokens > context_window.saturating_sub(self.reserve_tokens)
    }
}

/// Planned single-call compaction cut over a conversation prefix.
#[derive(Clone, Debug, PartialEq)]
pub struct CompactionCut {
    /// Leading messages replaced by the summary, including any earlier summary entry.
    pub replaces: Vec<Arc<Message>>,
    /// New messages after earlier summaries to summarize in one call.
    pub messages: Vec<Arc<Message>>,
    /// Previous leading summary body, when updating an existing checkpoint.
    pub previous: Option<String>,
}

/// Author tag recorded on compaction summary entries.
pub fn summary_author() -> Author {
    Author::plugin("compaction")
}

/// Summary entry id introduced by a compaction splice, or `None` for other changes.
pub fn summary_in(change: &Change) -> Option<MessageId> {
    let Change::Splice { removed, with, .. } = change else {
        return None;
    };
    if removed
        .iter()
        .all(|id| with.iter().any(|e| e.id == Some(*id)))
    {
        return None;
    }
    let author = summary_author();
    with.iter()
        .find(|e| e.author.as_ref() == Some(&author))
        .and_then(|e| e.id)
}

/// Number of leading summary entries in `conversation`.
pub fn summarized_prefix(conversation: &Conversation) -> usize {
    let author = summary_author();
    conversation
        .entries()
        .take_while(|e| e.author == Some(&author))
        .count()
}

/// Whether `conversation` already ends at its latest summary entry.
pub fn already_compacted(conversation: &Conversation) -> bool {
    let author = summary_author();
    conversation
        .entries()
        .find(|e| e.author == Some(&author))
        .is_some_and(|e| conversation.entries().all(|o| o.id <= e.id))
}

/// Strips the `<summary>` wrapper from a stored summary entry.
pub fn summary_body(text: &str) -> &str {
    text.strip_prefix(OPENS)
        .and_then(|rest| rest.strip_suffix(CLOSES))
        .unwrap_or(text)
}

/// Newest leading summary body in `conversation`, or `None` before any compaction.
pub fn previous_summary(conversation: &Conversation) -> Option<String> {
    let at = summarized_prefix(conversation).checked_sub(1)?;
    let text = conversation.messages().get(at)?.rag_text()?;
    let body = summary_body(&text);
    (!body.trim().is_empty()).then(|| body.to_owned())
}

fn is_tool_result(message: &Message) -> bool {
    matches!(
        message,
        Message::User { content } if content.iter().any(|c| matches!(c, UserContent::ToolResult(_)))
    )
}

fn is_plain_user(message: &Message) -> bool {
    matches!(
        message,
        Message::User { content }
            if !content.is_empty() && !content.iter().any(|c| matches!(c, UserContent::ToolResult(_)))
    )
}

/// Whether keeping `messages[at..]` leaves no orphaned tool result: none
/// comes before the first assistant message kept, also behind a system or
/// user message.
pub fn may_keep_from(messages: &[impl Borrow<Message>], at: usize) -> bool {
    pairing::safe_start(messages, at) == at.min(messages.len())
}

/// First legal message index in `from..to` keeping approximately `keep_recent_tokens`.
pub fn find_cut_point(
    messages: &[impl Borrow<Message>],
    (from, to): (usize, usize),
    keep_recent_tokens: u64,
) -> usize {
    let end = to.min(messages.len());
    if from >= end {
        return from;
    }
    let (mut kept, mut cut) = (0u64, end);
    for i in (from..end).rev() {
        let Some(m) = messages.get(i) else { break };
        kept = kept.saturating_add(message_estimate(m.borrow()).saturating_sub(4) as u64);
        cut = i;
        if kept >= keep_recent_tokens {
            break;
        }
    }
    while cut > from && !may_keep_from(messages, cut) {
        cut -= 1;
    }
    cut
}

/// Plans a single-call compaction keeping roughly `keep_recent_tokens` of newest messages.
pub fn plan_compaction(
    conversation: &Conversation,
    keep_recent_tokens: u64,
) -> Option<CompactionCut> {
    if already_compacted(conversation) {
        return None;
    }
    let from = summarized_prefix(conversation);
    let cut = find_cut_point(
        conversation.messages(),
        (from, conversation.messages().len()),
        keep_recent_tokens,
    );
    plan_compaction_at(conversation, cut)
}

/// Plans a single-call compaction replacing `messages[..first_kept]` when legal and non-empty.
pub fn plan_compaction_at(conversation: &Conversation, first_kept: usize) -> Option<CompactionCut> {
    let messages = conversation.messages();
    let from = summarized_prefix(conversation);
    if first_kept <= from || first_kept > messages.len() || !may_keep_from(messages, first_kept) {
        return None;
    }
    Some(CompactionCut {
        replaces: messages.get(..first_kept)?.to_vec(),
        messages: messages.get(from..first_kept)?.to_vec(),
        previous: (from > 0).then(|| previous_summary(conversation)).flatten(),
    })
}

/// Caps compaction reasoning effort to `Off`, `Minimal`, or `Low` so summary calls stay fast.
pub fn compaction_reasoning(spec: &ModelSpec, asked: Option<Reasoning>) -> Option<Reasoning> {
    match &spec.reasoning {
        ReasoningSupport::None => None,
        ReasoningSupport::Listed {
            levels,
            budget,
            can_disable,
            ..
        } => {
            if *can_disable {
                return Some(Reasoning::Off);
            }
            [Effort::Minimal, Effort::Low]
                .into_iter()
                .find(|e| levels.contains(e))
                .or_else(|| levels.first().copied())
                .map(Reasoning::Effort)
                .or_else(|| {
                    budget
                        .as_ref()
                        .map(|r| Reasoning::Budget { tokens: *r.start() })
                })
        }
        _ => Some(match asked {
            Some(Reasoning::Off) => Reasoning::Off,
            Some(Reasoning::Effort(Effort::Minimal)) => Reasoning::Effort(Effort::Minimal),
            _ => Reasoning::Effort(Effort::Low),
        }),
    }
}

fn truncate_str(text: &str, max_bytes: usize) -> Cow<'_, str> {
    if text.len() <= max_bytes {
        return Cow::Borrowed(text);
    }
    if max_bytes < 48 {
        let end = text.floor_char_boundary(max_bytes);
        return Cow::Owned(text.get(..end).unwrap_or_default().to_owned());
    }
    let marker = format!("\n[... {} bytes omitted ...]\n", text.len() - max_bytes);
    let keep = max_bytes.saturating_sub(marker.len());
    let head = text.floor_char_boundary(keep / 2);
    let tail = text.ceil_char_boundary(text.len().saturating_sub(keep - keep / 2));
    Cow::Owned(format!(
        "{}{marker}{}",
        text.get(..head).unwrap_or_default(),
        text.get(tail..).unwrap_or_default()
    ))
}

fn render_message(message: &Message, tool_cap: usize, text_cap: usize) -> String {
    let mut parts = Vec::new();
    match message {
        Message::System { .. } => {}
        Message::User { content } => {
            for item in content {
                match item {
                    UserContent::ToolResult(r) => {
                        let raw: String = r.content.iter().map(|p| p.to_text("[image]")).collect();
                        if !raw.is_empty() {
                            parts.push(format!(
                                "[Tool `{}`]: {}",
                                r.name.as_str(),
                                truncate_str(&raw, tool_cap)
                            ));
                        }
                    }
                    UserContent::Text(t) if !t.text.is_empty() => {
                        parts.push(format!("[User]: {}", truncate_str(&t.text, text_cap)));
                    }
                    UserContent::Image(_) => parts.push("[User image]".to_owned()),
                    _ => {}
                }
            }
        }
        Message::Assistant(reply) => {
            let text: Vec<&str> = reply
                .content
                .iter()
                .filter_map(AssistantContent::as_text)
                .collect();
            if !text.is_empty() {
                parts.push(format!(
                    "[Assistant]: {}",
                    truncate_str(&text.join("\n"), text_cap)
                ));
            }
            let calls: Vec<&str> = reply
                .tool_calls()
                .map(|c| c.function.name.as_str())
                .collect();
            if !calls.is_empty() {
                parts.push(format!("[Tool calls]: {}", calls.join(", ")));
            }
        }
    }
    parts.join("\n")
}

/// Renders `messages` into ONE authority-weighted transcript strictly within `byte_budget`.
pub fn serialize_for_budget(messages: &[impl Borrow<Message>], byte_budget: usize) -> String {
    if messages.is_empty() || byte_budget == 0 {
        return String::new();
    }
    let len = messages.len();
    let recent_start = len.saturating_sub((len / 4).max(16));
    let mut rendered: Vec<Option<String>> = messages
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let msg = m.borrow();
            let recent = i >= recent_start;
            let tool_cap = if recent { 800 } else { 180 };
            let text_cap = if is_plain_user(msg) || i == 0 {
                byte_budget / 3
            } else if recent {
                2_000
            } else {
                600
            };
            let s = render_message(msg, tool_cap, text_cap.max(120));
            (!s.is_empty()).then_some(s)
        })
        .collect();

    let mut bytes: usize = rendered
        .iter()
        .filter_map(|s| s.as_ref().map(|t| t.len() + 2))
        .sum();
    let target = byte_budget.saturating_sub(256);
    for tier in 0..4u8 {
        for (i, slot) in rendered.iter_mut().enumerate() {
            if bytes <= target {
                break;
            }
            let Some(msg) = messages.get(i).map(Borrow::borrow) else {
                continue;
            };
            if i == 0 || is_plain_user(msg) {
                continue;
            }
            let drop = match tier {
                0 => i < recent_start && is_tool_result(msg),
                1 => i < recent_start,
                2 => i >= recent_start && is_tool_result(msg),
                _ => i >= recent_start,
            };
            if drop && let Some(text) = slot.take() {
                bytes = bytes.saturating_sub(text.len() + 2);
            }
        }
    }

    let (mut out, mut skipped) = (Vec::new(), 0usize);
    for slot in rendered {
        match slot {
            Some(text) => {
                if skipped > 0 {
                    out.push(format!("[... {skipped} older messages omitted ...]"));
                    skipped = 0;
                }
                out.push(text);
            }
            None => skipped += 1,
        }
    }
    if skipped > 0 {
        out.push(format!("[... {skipped} older messages omitted ...]"));
    }
    truncate_str(&out.join("\n\n"), byte_budget).into_owned()
}

/// Builds ONE bounded summary request with prompt caching disabled and reasoning capped.
///
/// # Errors
///
/// Returns [`UnsupportedOption`] when `spec` rejects its default options.
pub fn summary_request(
    messages: &[impl Borrow<Message>],
    (previous, focus): (Option<&str>, &str),
    spec: &ModelSpec,
    reasoning: Option<Reasoning>,
    byte_budget: Option<usize>,
) -> Result<CompletionRequest, UnsupportedOption> {
    let model_bytes = spec
        .context_window
        .or(spec.input_limit())
        .map(u64::from)
        .filter(|&w| w > 0)
        .map(|w| {
            let input = w.saturating_sub(SUMMARY_OUTPUT + SAFETY_TOKENS);
            let input = spec
                .input_limit()
                .map_or(input, |l| input.min(u64::from(l)));
            usize::try_from(input.saturating_mul(3)).unwrap_or(usize::MAX)
        });
    let budget = match (model_bytes, byte_budget) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    let prev = previous.map(str::trim).filter(|s| !s.is_empty()).map(|p| {
        budget.map_or_else(
            || p.to_owned(),
            |b| truncate_str(p, (b / 3).max(256)).into_owned(),
        )
    });
    let conv_budget = budget
        .map(|b| {
            b.saturating_sub(
                prev.as_deref()
                    .map_or(0, |p| p.len() + UPDATE_PROMPT.len() + 64),
            )
        })
        .unwrap_or(usize::MAX);
    let mut prompt = format!(
        "<conversation>\n{}\n</conversation>\n\n",
        serialize_for_budget(messages, conv_budget)
    );
    if let Some(prev) = &prev {
        prompt.push_str(&format!(
            "<previous-summary>\n{prev}\n</previous-summary>\n\n{UPDATE_PROMPT}\n\n"
        ));
    }
    prompt.push_str(BODY_PROMPT);
    if !focus.trim().is_empty() {
        prompt.push_str("\n\nAdditional focus: ");
        prompt.push_str(focus.trim());
    }

    let capped = compaction_reasoning(spec, reasoning);
    let mut options = spec.default_options(capped);
    options.cache = None;
    if capped.is_some() && spec.validate(&options).is_err() {
        options.reasoning = None;
    }
    spec.validate(&options)?;
    if spec.default_options(None).cache.is_some() {
        options.cache = Some(CacheRetention::None);
    }
    let mut request = CompletionRequest::new(Message::user(prompt))
        .preamble(SYSTEM_PROMPT.to_owned())
        .options(options);
    if let Some(out) = spec.output_limit().map(u64::from) {
        let cap = if spec.reasoning == ReasoningSupport::None
            || request.options.reasoning == Some(Reasoning::Off)
        {
            out.min(SUMMARY_OUTPUT)
        } else {
            out
        };
        request = request.max_tokens(cap.max(1));
    }
    Ok(request)
}

/// Extracts plain summary text from a model reply, or returns why it failed.
///
/// # Errors
///
/// [`Refused`](ResponseFault::Refused) on provider failure,
/// [`TooMuch`](ResponseFault::TooMuch) on truncation,
/// [`Mismatch`](ResponseFault::Mismatch) on tool calls, or
/// [`Missing`](ResponseFault::Missing) on empty output.
pub fn extract_summary(response: &CompletionResponse) -> Result<String, ResponseError> {
    let refuse = |fault: ResponseFault, detail| Err(fault.error(detail));
    match response.stop() {
        StopReason::Error(_) | StopReason::Aborted(_) => {
            refuse(ResponseFault::Refused, "summary call failed or aborted")
        }
        StopReason::Length => refuse(ResponseFault::TooMuch, "summary hit the output token limit"),
        _ if response.tool_calls().next().is_some() => {
            refuse(ResponseFault::Mismatch, "summary attempted a tool call")
        }
        _ => {
            let text = response
                .choice
                .iter()
                .filter_map(AssistantContent::as_text)
                .collect::<Vec<_>>()
                .join("\n");
            if text.trim().is_empty() {
                refuse(ResponseFault::Missing, "summary was empty")
            } else {
                Ok(text)
            }
        }
    }
}

/// Atomically splices `summary` in place of `replaces` when the prefix is unchanged and legal.
pub fn apply_summary(
    conversation: &mut Conversation,
    replaces: &[Arc<Message>],
    summary: &str,
) -> Option<Spliced> {
    let end = replaces.len();
    let now = conversation.messages();
    let read = now.get(..end).filter(|slice| !slice.is_empty())?;
    let same = read.iter().zip(replaces).all(|(a, b)| Arc::ptr_eq(a, b));
    if !same || !may_keep_from(now, end) || summary.trim().is_empty() {
        return None;
    }
    let entry = Entry::new(Message::user(format!("{OPENS}{summary}{CLOSES}"))).by(summary_author());
    Some(conversation.splice(..end, [entry], summary_author()))
}

/// Entries replaced by each compaction in `log` of `store`, keyed by the summary entry id.
///
/// # Errors
///
/// As [`load`](crate::load).
pub fn summarized_in_log(
    store: &dyn Store,
    log: &str,
) -> Result<BTreeMap<MessageId, Vec<Entry>>, SessionError> {
    let mut replaced = BTreeMap::new();
    Fold::Replay(&mut |before, recorded| {
        let change = &recorded.change;
        let (Some(summary), Change::Splice { removed, with, .. }) = (summary_in(change), change)
        else {
            if matches!(change, Change::Reset { .. }) {
                replaced.clear();
            }
            return;
        };
        let taken = removed
            .iter()
            .filter(|id| !with.iter().any(|e| e.id == Some(**id)))
            .filter_map(|id| before.entry(before.index_of(*id)?));
        replaced.entry(summary).or_insert_with(|| taken.collect());
    })
    .read(store, log)
    .and_then(crate::session::conversation_of)?;
    Ok(replaced)
}

/// A live or archived entry, borrowed from its conversation or archive.
#[derive(Clone, Copy)]
pub struct HistoryEntry<'a> {
    /// The message shared with the conversation or its archive.
    pub message: &'a Arc<Message>,
    /// The original id, if numbered.
    pub id: Option<MessageId>,
    /// Who supplied the message.
    pub author: Option<&'a Author>,
    /// What the calls answered by this entry published.
    pub facts: &'a ResultFacts,
    /// Whether this entry marks a stopped turn.
    pub stop: bool,
    /// Whether a summary removed this entry from the live conversation.
    pub archived: bool,
    /// Whether this occurrence was reached before any other with this id.
    pub first: bool,
    /// For a summary, the number of originals expanded before it. Zero on a repeat.
    pub summary: Option<usize>,
    made: Option<u64>,
}

impl From<HistoryEntry<'_>> for Entry {
    fn from(item: HistoryEntry<'_>) -> Self {
        Self {
            message: item.message.clone(),
            id: item.id,
            made: item.made,
            author: item.author.cloned(),
            facts: item.facts.clone(),
        }
    }
}

/// The live entries with their archived originals immediately before them.
/// Follows each id once across the whole conversation, even in a cycle.
pub fn ordered_history<'a>(
    conversation: &'a Conversation,
    replaced: Option<&'a BTreeMap<MessageId, Vec<Entry>>>,
) -> Vec<HistoryEntry<'a>> {
    let mut ordered = Vec::with_capacity(conversation.messages().len());
    let replaced = replaced.filter(|map| !map.is_empty());
    let mut seen = HashSet::new();
    let mut pending = Vec::new();
    let mut leaves = 0;
    for (message, live) in conversation.messages().iter().zip(conversation.entries()) {
        let root = HistoryEntry {
            message,
            id: Some(live.id),
            author: live.author,
            made: Some(live.made),
            facts: live.facts,
            stop: live.is_stop_marker(),
            archived: false,
            summary: None,
            first: true,
        };
        pending.push((root, None));
        while let Some((mut item, before)) = pending.pop() {
            if let Some(before) = before {
                item.summary = Some(leaves - before);
            } else if let Some(id) = item.id
                && let Some(archive) = replaced
            {
                item.first = seen.insert(id);
                if let Some(entries) = archive.get(&id) {
                    item.summary = Some(0);
                    if item.first {
                        // Return to this summary after counting the leaves of its subtree.
                        pending.push((item, Some(leaves)));
                        for entry in entries.iter().rev() {
                            let child = HistoryEntry {
                                message: &entry.message,
                                id: entry.id,
                                author: entry.author.as_ref(),
                                made: entry.made,
                                facts: &entry.facts,
                                stop: entry.is_stop_marker(),
                                archived: true,
                                ..root
                            };
                            pending.push((child, None));
                        }
                        continue;
                    }
                }
            }
            leaves += usize::from(item.summary.unwrap_or_default() == 0);
            ordered.push(item);
        }
    }
    ordered
}

#[cfg(test)]
mod tests;
