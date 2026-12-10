//! The rules pairing a conversation's tool calls with their results:
//! which result answers which call ([`answered_by`]), validation and repair
//! of a message list, the same repair over entries that keeps their ids
//! ([`normalize`]), the calls a cut-short conversation still owes, and
//! where a window of it may start.
//!
//! ```
//! use rig_core::{conversation::pairing, message::Message};
//!
//! pairing::validate(&[Message::user("Hello"), Message::assistant("Hi")])?;
//! # Ok::<(), pairing::PairingError>(())
//! ```

use std::borrow::Borrow;
use std::collections::HashSet;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::{Author, Entry, MessageId, ResultFacts};
use crate::message::{
    AssistantContent, AssistantMessage, CallId, Message, Origin, StopReason, ToolCall, ToolName,
    UserContent,
};
use crate::tool::feedback::tool_result_message;

/// Why a history is not a canonical conversation, or what [`pair`] repaired.
/// See [`validate`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PairingError {
    /// Two assistant messages adjacent in the input that could merge (index
    /// of the second). Two that cannot may stand side by side: a different
    /// origin, or a different outcome.
    #[error("consecutive assistant messages at index {index}")]
    ConsecutiveAssistant {
        /// Index of the offending (second) assistant message.
        index: usize,
    },
    /// An assistant tool call nothing answered before the next assistant
    /// message, a user message with more than results, or the end.
    #[error("tool call `{call_id}` at index {index} has no result in the following message")]
    UnansweredToolCall {
        /// Index of the assistant message carrying the call.
        index: usize,
        /// The unanswered call id.
        call_id: CallId,
    },
    /// A tool result that answers no call still waiting for one.
    #[error(
        "tool result `{call_id}` at index {index} answers no call from the preceding assistant message"
    )]
    OrphanToolResult {
        /// Index of the user message carrying the result.
        index: usize,
        /// The orphan result's call id.
        call_id: CallId,
    },
}

/// A tool call's place: its reply's entry and its index among the reply's
/// tool calls. Unlike a provider's call id, no two calls of one
/// conversation share one; across agents, pair it with the agent.
///
/// ```
/// use rig_core::conversation::{CallRef, Conversation};
/// use rig_core::message::{AssistantContent, AssistantMessage, Message, ToolCall, ToolFunction, ToolName};
///
/// let look = ToolFunction::new(ToolName::new("look")?, serde_json::json!({}));
/// let call = AssistantContent::ToolCall(ToolCall::from_wire("c1", look));
/// let mut conversation = Conversation::new();
/// let reply = conversation.push(Message::Assistant(AssistantMessage::new(vec![call.clone(), call])));
/// let second = CallRef { reply, index: 1 };
/// assert_eq!(second.wire(), format!("{reply}/1"));
/// let pending = conversation.pending_calls();
/// assert_eq!(pending.get(1).map(|(at, _)| *at), Some(second));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CallRef {
    pub reply: MessageId,
    pub index: u32,
}

impl CallRef {
    /// Its text form, such as `m4/1`.
    pub fn wire(&self) -> String {
        format!("{}/{}", self.reply, self.index)
    }

    /// The tool calls of `message`, the entry `reply`, with their places.
    pub fn calls(
        reply: MessageId,
        message: &AssistantMessage,
    ) -> impl Iterator<Item = (Self, &ToolCall)> {
        (0..).zip(message.tool_calls()).map(move |(index, call)| {
            let at = Self { reply, index };
            (at, call)
        })
    }
}

/// The answer of each of `calls`, in call order: the n-th answer with an id
/// answers the n-th call with that id, as [`pair`] pairs them. `None` for a
/// call nothing answers; an answer no call waits for is dropped.
///
/// ```
/// use rig_core::conversation::pairing::answered_by;
/// use rig_core::message::CallId;
///
/// let id = CallId::from_wire("c1");
/// let answers = [(&id, "first"), (&id, "second")];
/// assert_eq!(answered_by([&id, &id, &id], answers), [Some("first"), Some("second"), None]);
/// ```
pub fn answered_by<'c, 'a, T>(
    calls: impl IntoIterator<Item = &'c CallId>,
    answers: impl IntoIterator<Item = (&'a CallId, T)>,
) -> Vec<Option<T>> {
    let mut waiting: Vec<(usize, &CallId)> = calls.into_iter().enumerate().collect();
    let mut found: Vec<Option<T>> = waiting.iter().map(|_| None).collect();
    for (id, answer) in answers {
        if let Some((at, _)) = take(&mut waiting, id, |(_, id)| id)
            && let Some(slot) = found.get_mut(at)
        {
            *slot = Some(answer);
        }
    }
    found
}

/// The item of each of `calls`, in call order: the one kept at its place
/// for its id, else one of the rest, kept elsewhere or without a place,
/// that [`answered_by`] pairs with it. An edit that deletes a call moves
/// the next into its place, so a place holds its item only for its call.
pub fn placed<T: Copy>(
    calls: &[(CallRef, &CallId)],
    items: &[(&CallId, Option<CallRef>, T)],
) -> Vec<Option<T>> {
    let kept: Vec<Option<usize>> = calls
        .iter()
        .map(|(place, call)| {
            let here =
                |(id, at, _): &(&CallId, Option<CallRef>, T)| *at == Some(*place) && id == call;
            items.iter().position(here)
        })
        .collect();
    let rest = (0..)
        .zip(items)
        .filter(|(at, _)| !kept.contains(&Some(*at)));
    let waiting = calls.iter().zip(&kept).filter(|(_, kept)| kept.is_none());
    let mut paired = answered_by(
        waiting.map(|((_, id), _)| *id),
        rest.map(|(_, &(id, _, item))| (id, item)),
    )
    .into_iter();
    kept.into_iter()
        .map(|kept| match kept {
            Some(at) => items.get(at).map(|&(.., item)| item),
            None => paired.next().flatten(),
        })
        .collect()
}

/// Rejects what [`pair`] would repair: consecutive assistant messages, a
/// call nothing answered, and a result no waiting call asked for.
///
/// Call ids are matched as a multiset in call order, so a turn that repeats
/// an id is answered by one result per occurrence. A turn that ended in an
/// error or was aborted owes no results. A turn's results may be split over
/// adjacent user messages or around system messages, which reset the
/// consecutive-assistant check but keep calls waiting.
pub fn validate(messages: &[impl Borrow<Message>]) -> Result<(), PairingError> {
    if let Some(error) = first_parting_error(messages) {
        return Err(error);
    }

    let mut after_turn: Option<&AssistantMessage> = None;
    let mut waiting: Vec<&CallId> = Vec::new();
    let mut waiting_at: usize = 0;
    let mut i = 0;

    while let Some(msg) = messages.get(i).map(Borrow::borrow) {
        let index = i;
        i += 1;
        match msg {
            Message::Assistant(turn) => {
                if let Some(before) = after_turn
                    && turns_merge(before, turn)
                {
                    return Err(PairingError::ConsecutiveAssistant { index });
                }
                if let Some(call_id) = waiting.first() {
                    return Err(PairingError::UnansweredToolCall {
                        index: waiting_at,
                        call_id: (*call_id).clone(),
                    });
                }
                if !(turn.content.is_empty() && after_turn.is_some()) {
                    after_turn = Some(turn);
                }
                if !turn.stop.as_ref().is_some_and(|stop| stop.is_failure()) {
                    waiting.clear();
                    waiting.extend(turn.tool_calls().map(|call| &call.id));
                    waiting_at = index;
                }
            }
            Message::System { .. } => {
                after_turn = None;
            }
            Message::User { content } => {
                after_turn = None;
                if content.is_empty() {
                    if let Some(call_id) = waiting.first() {
                        return Err(PairingError::UnansweredToolCall {
                            index: waiting_at,
                            call_id: (*call_id).clone(),
                        });
                    }
                    continue;
                }
                // Group adjacent non-empty user messages into one step, matching `steps()`.
                let mut saw_non_result = false;
                let mut cur_index = index;
                let mut cur_content = content;
                loop {
                    for part in cur_content {
                        let UserContent::ToolResult(result) = part else {
                            saw_non_result = true;
                            continue;
                        };
                        if let Some(pos) = waiting.iter().position(|id| *id == &result.call) {
                            waiting.remove(pos);
                        } else {
                            return Err(PairingError::OrphanToolResult {
                                index: cur_index,
                                call_id: result.call.clone(),
                            });
                        }
                    }
                    let Some(Message::User { content: next }) = messages.get(i).map(Borrow::borrow)
                    else {
                        break;
                    };
                    if next.is_empty() {
                        break;
                    }
                    cur_index = i;
                    cur_content = next;
                    i += 1;
                }
                if saw_non_result && let Some(call_id) = waiting.first() {
                    return Err(PairingError::UnansweredToolCall {
                        index: waiting_at,
                        call_id: (*call_id).clone(),
                    });
                }
            }
        }
    }

    if let Some(call_id) = waiting.first() {
        return Err(PairingError::UnansweredToolCall {
            index: waiting_at,
            call_id: (*call_id).clone(),
        });
    }
    Ok(())
}

/// The first error `parting_turns` would report on `messages`: an empty
/// assistant turn followed (across systems/users) by a tool result.
fn first_parting_error(messages: &[impl Borrow<Message>]) -> Option<PairingError> {
    let mut result: Option<(usize, &CallId)> = None;
    for (index, message) in messages.iter().enumerate().rev() {
        match message.borrow() {
            Message::System { .. } => {}
            Message::User { content } => {
                let found = content
                    .iter()
                    .find_map(UserContent::as_tool_result)
                    .map(|found| (index, &found.call));
                result = found.or(result);
            }
            Message::Assistant(turn) if turn.content.is_empty() => {
                if let Some((at, call_id)) = result {
                    return Some(PairingError::OrphanToolResult {
                        index: at,
                        call_id: call_id.clone(),
                    });
                }
            }
            _ => result = None,
        }
    }
    None
}

/// The text of the result rig sends for a tool call nothing answered.
pub const NO_RESULT_PROVIDED: &str = "No result provided";

/// How [`pair`] reads a history.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pairing {
    /// Results before the first assistant turn answer calls the provider
    /// holds for a stored conversation, so they are kept, one per id.
    pub stored: bool,
    /// Every unanswered call gets a [`NO_RESULT_PROVIDED`] result. Without
    /// it, as for a request that sends calls as text, none is made up.
    pub answers: bool,
}

impl Pairing {
    /// A history read on its own: nothing is stored, every call is answered.
    pub const fn canonical() -> Self {
        Self {
            stored: false,
            answers: true,
        }
    }
}

/// A history with its calls and results paired.
#[derive(Debug, Clone, PartialEq)]
pub struct Paired {
    /// The paired history.
    pub messages: Vec<Message>,
    /// What was repaired, in order, by input index; empty for a canonical one.
    pub repairs: Vec<PairingError>,
}

/// `messages` read as a canonical conversation and repaired into one
/// [`validate`] accepts, losing no turn: the lenient load of a
/// history from outside the protocol, such as a stored transcript, and the
/// close of a run's history at cancellation. Beyond [`pair`], an assistant
/// turn left directly after another is merged into it when the two can
/// share an origin and ended the same way, and an empty turn before a tool
/// result is left out; `repairs` reports the input as [`pair`] read it.
pub fn repair(messages: Vec<Message>) -> Paired {
    let shaped = shape(messages, true);
    Paired {
        messages: shaped.messages,
        repairs: shaped.repairs,
    }
}

/// `entries` repaired as [`repair`] repairs messages, keeping ids: what
/// the conversation holds after [`Conversation::normalize`].
///
/// [`Conversation::normalize`]: super::Conversation::normalize
#[derive(Debug, Clone, PartialEq)]
pub struct Normalized {
    /// The repaired entries, each with the id, author and made-time of the
    /// first entry it holds anything of; made-up results that no user
    /// entry follows to take them are a new entry by [`Author::rig`].
    pub entries: Vec<Entry>,
    /// What was repaired, as [`repair`] reports it.
    pub repairs: Vec<PairingError>,
    /// Each entry merged into another: the id kept, and the id merged into
    /// it.
    pub merged: Vec<(MessageId, MessageId)>,
    /// The ids of entries nothing was kept of, such as one holding only
    /// results no call asked for.
    pub dropped: Vec<MessageId>,
}

/// `entries` repaired as [`repair`] repairs their messages, but that user
/// entries side by side stay apart: an assistant entry directly after
/// another is merged into it as [`repair`] says (the later stop
/// standing) and keeps the first's id, author and made-time; a result no
/// call waits for is dropped, and an entry left empty with it; a made-up
/// result for a call nothing answered goes into the next user entry, else
/// a new entry by [`Author::rig`]; a system entry arriving while calls wait
/// moves after the entries that answer them. A list [`repair`] leaves as it
/// is comes back unchanged.
pub fn normalize(entries: Vec<Entry>) -> Normalized {
    let (messages, metas): (Vec<Message>, Vec<Meta>) = entries
        .into_iter()
        .map(|entry| {
            let message = Arc::unwrap_or_clone(entry.message);
            (message, (entry.author, entry.id, entry.made, entry.facts))
        })
        .unzip();
    let shaped = shape(messages, false);
    let mut used = HashSet::new();
    let mut merged = Vec::new();
    let mut entries = Vec::with_capacity(shaped.messages.len());
    for (message, sources) in shaped.messages.into_iter().zip(shaped.sources) {
        // The facts of every entry it holds anything of, found by call.
        let facts = sources
            .iter()
            .filter_map(|source| metas.get(*source))
            .fold(ResultFacts::default(), |facts, (.., more)| facts.and(more));
        let mut free = sources.iter().filter(|source| used.insert(**source));
        let kept = free.next().and_then(|source| metas.get(*source));
        let into = kept.and_then(|(_, id, ..)| *id);
        for gone in free.filter_map(|source| metas.get(*source)?.1) {
            if let Some(into) = into {
                merged.push((into, gone));
            }
        }
        let (author, id, made) = match kept {
            Some((author, id, made, _)) => (author.clone(), *id, *made),
            // Part of an entry already kept, by its author, or results
            // made up, by rig.
            None => {
                let first = sources.first().and_then(|source| metas.get(*source));
                let author =
                    first.map_or_else(|| Some(Author::rig()), |(author, ..)| author.clone());
                (author, None, None)
            }
        };
        entries.push(Entry {
            message: Arc::new(message),
            author,
            id,
            made,
            facts,
        });
    }
    let dropped = metas.iter().enumerate();
    let dropped = dropped.filter(|(source, _)| !used.contains(source));
    Normalized {
        entries,
        repairs: shaped.repairs,
        merged,
        dropped: dropped.filter_map(|(_, (_, id, ..))| *id).collect(),
    }
}

/// An entry without its message: author, id, made-time and facts.
type Meta = (Option<Author>, Option<MessageId>, Option<u64>, ResultFacts);

/// Messages after [`pair`]'s walk and [`merge_turns`], each with the input
/// indices it holds anything of (the first is the one it stands for), and
/// what the first walk repaired.
struct Shaped {
    messages: Vec<Message>,
    sources: Vec<Vec<usize>>,
    repairs: Vec<PairingError>,
}

/// `messages` read as a canonical conversation and paired, with adjacent
/// user messages made one when `merge_users`, then adjacent turns merged,
/// paired again until none is left.
fn shape(messages: Vec<Message>, merge_users: bool) -> Shaped {
    let canonical = |messages: Vec<Message>| {
        let history = messages.into_iter().map(Some).collect();
        walk(history, Pairing::canonical(), merge_users, true)
    };
    let mut shaped = canonical(messages);
    // Each merge removes a turn, so this ends.
    while merge_turns(&mut shaped) {
        let again = canonical(std::mem::take(&mut shaped.messages));
        let sources = again.sources.iter().map(|sources| {
            let earlier = sources.iter().filter_map(|at| shaped.sources.get(*at));
            earlier.flatten().copied().collect()
        });
        shaped.sources = sources.collect();
        shaped.messages = again.messages;
    }
    shaped
}

/// Whether two assistant turns in a row can be one. Replay trusts a turn's
/// one origin for every block, so the two must match on what replay
/// compares, not on one reply's ids, or both have none. This is an
/// equivalence, so the order merges happen in cannot change the result:
/// a turn with no origin never joins one with, and each replays as it is.
fn share_origin(first: Option<&Origin>, later: Option<&Origin>) -> bool {
    match (first, later) {
        (Some(first), Some(later)) => {
            first.same_model(&later.api, &later.provider, &later.model)
                && first.context == later.context
        }
        (None, None) => true,
        _ => false,
    }
}

/// Whether `later`, directly after `first`, merges into it. An empty turn has
/// nothing to protect, so it always does. Turns with different outcomes stay
/// apart: one stop stands for a merged turn, and it decides what the whole
/// turn sends.
fn turns_merge(first: &AssistantMessage, later: &AssistantMessage) -> bool {
    first.content.is_empty()
        || later.content.is_empty()
        || (matches!(first.stop, Some(StopReason::Error(_)))
            == matches!(later.stop, Some(StopReason::Error(_)))
            && matches!(first.stop, Some(StopReason::Aborted(_)))
                == matches!(later.stop, Some(StopReason::Aborted(_)))
            && share_origin(first.origin.as_ref(), later.origin.as_ref()))
}

/// Merge every assistant turn directly after another that
/// [`turns_merge`] says can merge into it, the later turn's stop standing;
/// whether any was merged. An empty turn changes nothing about the turn it
/// merges with: an empty first turn gives way to the later's origin, and an
/// empty later turn's stop is dropped.
fn merge_turns(shaped: &mut Shaped) -> bool {
    let before = shaped.messages.len();
    let mut messages: Vec<Message> = Vec::with_capacity(before);
    let mut sources: Vec<Vec<usize>> = Vec::with_capacity(before);
    let all = shaped.messages.drain(..).zip(shaped.sources.drain(..));
    for (mut message, mut from) in all {
        if let Message::Assistant(turn) = &mut message
            && let Some(Message::Assistant(previous)) = messages.last_mut()
            && turns_merge(previous, turn)
        {
            let first_empty = previous.content.is_empty();
            if first_empty {
                previous.origin = turn.origin.take();
            }
            if first_empty || !turn.content.is_empty() {
                previous.stop = turn.stop.take();
            }
            previous.content.append(&mut turn.content);
            if let Some(into) = sources.last_mut() {
                into.append(&mut from);
            }
            continue;
        }
        messages.push(message);
        sources.push(from);
    }
    shaped.messages = messages;
    shaped.sources = sources;
    shaped.messages.len() < before
}

/// The one rule for when a tool call is answered.
/// `None` is a turn the caller emptied; it ends waiting calls like a turn.
///
/// - A result answers the first call of the turn before it still waiting
///   with its id; a result nothing waits for is dropped.
/// - A turn that ended in an error or was aborted is kept; its calls wait
///   for nothing.
/// - A call still waiting at a user message with more than results, the
///   next turn or the end gets a [`close_pending`] result, before the user
///   message's own content.
/// - Adjacent non-empty user messages become one, and a system message
///   arriving while calls wait is held until they are answered.
pub fn pair(history: Vec<Option<Message>>, pairing: Pairing) -> Paired {
    let shaped = walk(history, pairing, true, false);
    Paired {
        messages: shaped.messages,
        repairs: shaped.repairs,
    }
}

/// [`pair`]'s walk, noting where each message came from when `sourced`.
/// Without `merge_users`, the content of adjacent user messages answers
/// calls as one but stays in the message it came from, and a held system
/// message goes after them whole.
fn walk(
    history: Vec<Option<Message>>,
    pairing: Pairing,
    merge_users: bool,
    sourced: bool,
) -> Shaped {
    let capacity = history.len();
    // The ids results before the first turn took, when calls are stored.
    let mut stored = pairing.stored.then(Vec::new);
    let mut walk = Walk {
        answers: pairing.answers,
        merge_users,
        sourced,
        shaped: Vec::with_capacity(capacity),
        sources: if sourced {
            Vec::with_capacity(capacity)
        } else {
            Vec::new()
        },
        ..Walk::default()
    };
    let parting = if sourced {
        parting_turns(&history)
    } else {
        Vec::new()
    };
    walk.repairs
        .extend(parting.iter().map(|(_, why)| why.clone()));

    let mut iter = history
        .into_iter()
        .enumerate()
        .filter(|(index, _)| !parting.iter().any(|(at, _)| *at == *index))
        .peekable();

    while let Some((index, message)) = iter.next() {
        match message {
            None => {
                walk.close();
                stored = None;
                walk.gap = true;
                walk.after_turn = None;
            }
            Some(Message::Assistant(turn)) => {
                let prev_after = walk.after_turn;
                if let Some(prev_idx) = prev_after
                    && let Some(Message::Assistant(before)) = walk.shaped.get(prev_idx)
                    && turns_merge(before, &turn)
                {
                    walk.repairs
                        .push(PairingError::ConsecutiveAssistant { index });
                }
                walk.close();
                stored = None;
                walk.gap = false;
                let turn_empty = turn.content.is_empty();
                let record_calls = !turn.stop.as_ref().is_some_and(|stop| stop.is_failure());
                let shaped_idx = walk.shaped.len();
                walk.put(Message::Assistant(turn), [index]);
                walk.after_turn = if turn_empty && prev_after.is_some() {
                    prev_after
                } else {
                    Some(shaped_idx)
                };
                if record_calls {
                    walk.waiting.clear();
                    if let Some(Message::Assistant(pushed)) = walk.shaped.get(shaped_idx) {
                        for (pos, block) in pushed.content.iter().enumerate() {
                            if matches!(block, AssistantContent::ToolCall(_)) {
                                walk.waiting.push(pos);
                            }
                        }
                    }
                    walk.waiting_at = index;
                    walk.waiting_shaped = shaped_idx;
                }
            }
            Some(system @ Message::System { .. }) => {
                walk.after_turn = None;
                if walk.waiting.is_empty() {
                    walk.gap = false;
                    walk.put(system, [index]);
                } else {
                    walk.held.push((index, system));
                }
            }
            Some(Message::User { content }) => {
                walk.after_turn = None;
                if content.is_empty() {
                    walk.close();
                    walk.put(
                        Message::User {
                            content: Vec::new(),
                        },
                        [index],
                    );
                    walk.gap = false;
                    continue;
                }

                // Fast path: isolated non-empty user message with no pending
                // carry-over, held systems, gap merge, or stored pre-turn mode.
                let next_is_non_empty_user = matches!(
                    iter.peek(),
                    Some((_, Some(Message::User { content: next }))) if !next.is_empty()
                );
                if !next_is_non_empty_user
                    && walk.pending.is_empty()
                    && walk.held.is_empty()
                    && stored.is_none()
                    && !walk.gap
                {
                    if walk.waiting.is_empty() && !content.iter().any(is_result) {
                        walk.put(Message::User { content }, [index]);
                        continue;
                    }
                    if walk.matches_all_waiting_cleanly(&content) {
                        walk.waiting.clear();
                        walk.put(Message::User { content }, [index]);
                        continue;
                    }
                }

                // General path: group any adjacent non-empty user messages.
                let mut parts: Vec<(usize, UserContent)> =
                    content.into_iter().map(|part| (index, part)).collect();
                while matches!(
                    iter.peek(),
                    Some((_, Some(Message::User { content: next }))) if !next.is_empty()
                ) {
                    if let Some((next_idx, Some(Message::User { content: next }))) = iter.next() {
                        parts.extend(next.into_iter().map(|part| (next_idx, part)));
                    }
                }

                let mut resolved = Vec::with_capacity(parts.len());
                for (part_index, part) in parts {
                    let UserContent::ToolResult(result) = part else {
                        resolved.push((Some(part_index), part));
                        continue;
                    };
                    let answers = match &mut stored {
                        Some(taken) if !taken.contains(&result.call) => {
                            taken.push(result.call.clone());
                            true
                        }
                        Some(_) => false,
                        None => walk.take_waiting(&result.call),
                    };
                    if answers {
                        resolved.push((Some(part_index), UserContent::ToolResult(result)));
                    } else {
                        walk.repairs.push(PairingError::OrphanToolResult {
                            index: part_index,
                            call_id: result.call,
                        });
                    }
                }
                if resolved.is_empty() && walk.waiting.is_empty() {
                    // Only results nothing waits for: the gap stays open.
                    continue;
                }
                let only_results =
                    !resolved.is_empty() && resolved.iter().all(|(_, part)| is_result(part));
                if walk.pending.is_empty() {
                    walk.pending_gap = walk.gap;
                }
                walk.pending.extend(resolved);
                walk.gap = false;
                // pi holds a system message while calls wait, so results
                // split around one still answer the turn.
                if only_results && !walk.waiting.is_empty() {
                    continue;
                }
                walk.close();
            }
        }
    }
    walk.close();
    Shaped {
        messages: walk.shaped,
        sources: walk.sources,
        repairs: walk.repairs,
    }
}

pub(crate) fn is_result(part: &UserContent) -> bool {
    matches!(part, UserContent::ToolResult(_))
}

/// The user message closing `calls` nothing answered: a [`NO_RESULT_PROVIDED`]
/// error result per occurrence, in call order, exactly as [`pair`] closes them.
pub fn close_pending<'a>(calls: impl IntoIterator<Item = &'a ToolCall>) -> Message {
    close_pending_with(calls, NO_RESULT_PROVIDED)
}

/// [`close_pending`], each error result saying `why`, such as why the
/// calls never ran.
pub fn close_pending_with<'a>(calls: impl IntoIterator<Item = &'a ToolCall>, why: &str) -> Message {
    let calls = calls.into_iter();
    Message::User {
        content: unanswered(calls.map(|call| (&call.id, &call.function.name)), why),
    }
}

fn unanswered<'a>(
    calls: impl IntoIterator<Item = (&'a CallId, &'a ToolName)>,
    why: &str,
) -> Vec<UserContent> {
    calls
        .into_iter()
        .map(|(id, name)| tool_result_message(id.clone(), name.clone(), why.to_owned()))
        .collect()
}

/// Takes the first of `waiting` with the id `id`.
fn take<T>(waiting: &mut Vec<T>, id: &CallId, id_of: impl Fn(&T) -> &CallId) -> Option<T> {
    let at = waiting.iter().position(|call| id_of(call) == id)?;
    Some(waiting.remove(at))
}

/// The empty turns before a tool result, with no other turn between, and
/// why each is left out of a repair. A result answers only a turn before
/// it, so such a turn can only part it from its call; a result after it is
/// an orphan as the input reads, so the history was never valid.
fn parting_turns(history: &[Option<Message>]) -> Vec<(usize, PairingError)> {
    let mut parting = Vec::new();
    let mut result = None;
    for (index, message) in history.iter().enumerate().rev() {
        match message {
            Some(Message::System { .. }) => {}
            Some(Message::User { content }) => {
                let found = content.iter().find_map(UserContent::as_tool_result);
                let found = found.map(|found| (index, found.call.clone()));
                result = found.or(result);
            }
            Some(Message::Assistant(turn)) if turn.content.is_empty() => {
                if let Some((at, call_id)) = &result {
                    let why = PairingError::OrphanToolResult {
                        index: *at,
                        call_id: call_id.clone(),
                    };
                    parting.push((index, why));
                }
            }
            _ => result = None,
        }
    }
    parting
}

/// The state of [`pair`]'s walk.
#[derive(Default)]
struct Walk {
    answers: bool,
    /// Whether the content of adjacent user messages becomes one message.
    merge_users: bool,
    /// Whether `sources` is kept.
    sourced: bool,
    shaped: Vec<Message>,
    /// Parallel to `shaped` when `sourced`: the input indices each holds
    /// anything of.
    sources: Vec<Vec<usize>>,
    repairs: Vec<PairingError>,
    /// Indices into `shaped[waiting_shaped]`'s `AssistantMessage::content` for
    /// each tool call still waiting, in call order.
    waiting: Vec<usize>,
    /// Input index of the waiting assistant turn (for `UnansweredToolCall`).
    waiting_at: usize,
    /// Index in `shaped` of the waiting assistant turn.
    waiting_shaped: usize,
    /// System messages that arrived while calls waited, with their indices.
    held: Vec<(usize, Message)>,
    /// Whether a turn was emptied since the last message pushed.
    gap: bool,
    /// Results answering some waiting calls while others still wait, and
    /// content after them, each with its index (none for one made up).
    pending: Vec<(Option<usize>, UserContent)>,
    pending_gap: bool,
    /// Index in `shaped` of the turn just walked, when the last step was a
    /// turn. An empty turn after another leaves that one here.
    after_turn: Option<usize>,
}

impl Walk {
    fn put(&mut self, message: Message, sources: impl IntoIterator<Item = usize>) {
        self.shaped.push(message);
        if self.sourced {
            self.sources.push(sources.into_iter().collect());
        }
    }

    /// Removes the first waiting call matching `call_id`, returning `true` if found.
    fn take_waiting(&mut self, call_id: &CallId) -> bool {
        let Some(Message::Assistant(turn)) = self.shaped.get(self.waiting_shaped) else {
            return false;
        };
        let Some(pos) = self.waiting.iter().position(|&block_idx| {
            matches!(
                turn.content.get(block_idx),
                Some(AssistantContent::ToolCall(call)) if &call.id == call_id
            )
        }) else {
            return false;
        };
        self.waiting.remove(pos);
        true
    }

    /// Returns `true` when `content` answers every waiting call with zero
    /// orphan results and already has all tool results ordered before any
    /// non-result parts.
    fn matches_all_waiting_cleanly(&self, content: &[UserContent]) -> bool {
        let count = self.waiting.len();
        if count == 0 || count > 64 {
            return false;
        }
        let Some(Message::Assistant(turn)) = self.shaped.get(self.waiting_shaped) else {
            return false;
        };
        let mut matched_mask: u64 = 0;
        let mut saw_non_result = false;
        for part in content {
            let UserContent::ToolResult(result) = part else {
                saw_non_result = true;
                continue;
            };
            if saw_non_result {
                return false;
            }
            let Some(pos) = self
                .waiting
                .iter()
                .enumerate()
                .position(|(slot, &block_idx)| {
                    (matched_mask & (1_u64 << slot)) == 0
                        && matches!(
                            turn.content.get(block_idx),
                            Some(AssistantContent::ToolCall(call)) if call.id == result.call
                        )
                })
            else {
                return false;
            };
            matched_mask |= 1_u64 << pos;
        }
        matched_mask.count_ones() as usize == count
    }

    /// Push the pending user content with a result added for each waiting
    /// call, then the held system messages. The results go before its first
    /// non-result part, in call order. Nothing is pushed for empty content,
    /// and content after a gap is appended to a user message that ends
    /// `shaped`. Without `merge_users`, each message's content stays its
    /// own, the made-up results go into the first, and the held system
    /// messages follow them all.
    fn close(&mut self) {
        if self.pending.is_empty() && self.waiting.is_empty() && self.held.is_empty() {
            return;
        }
        let mut content = std::mem::take(&mut self.pending);
        let merge = std::mem::take(&mut self.pending_gap);
        let missing = if self.answers && !self.waiting.is_empty() {
            let index = self.waiting_at;
            let mut missing = Vec::with_capacity(self.waiting.len());
            if let Some(Message::Assistant(turn)) = self.shaped.get(self.waiting_shaped) {
                for &block_idx in &self.waiting {
                    if let Some(AssistantContent::ToolCall(call)) = turn.content.get(block_idx) {
                        self.repairs.push(PairingError::UnansweredToolCall {
                            index,
                            call_id: call.id.clone(),
                        });
                        missing.push(tool_result_message(
                            call.id.clone(),
                            call.function.name.clone(),
                            NO_RESULT_PROVIDED.to_owned(),
                        ));
                    }
                }
            }
            self.waiting.clear();
            missing
        } else {
            self.waiting.clear();
            Vec::new()
        };
        if !self.merge_users {
            self.close_apart(content, missing);
            return;
        }
        let at = content
            .iter()
            .position(|(_, part)| !is_result(part))
            .unwrap_or(content.len());
        content.splice(at..at, missing.into_iter().map(|part| (None, part)));
        // Results come first: Anthropic requires it, and Chat sends them as
        // tool messages that must follow the turn directly.
        content.sort_by_key(|(_, part)| !is_result(part));
        // A held system message goes right after the results, before the
        // user's own text, as pi places it.
        let at = content
            .iter()
            .position(|(_, part)| !is_result(part))
            .unwrap_or(content.len());
        let text = if self.held.is_empty() {
            Vec::new()
        } else {
            content.split_off(at)
        };
        if !content.is_empty() {
            let (sources, content) = sourced(content);
            match self.shaped.last_mut() {
                // Only `pair` leaves a gap to merge across, and it keeps no
                // sources.
                Some(Message::User { content: previous }) if merge => previous.extend(content),
                _ => self.put(Message::User { content }, sources),
            }
        }
        for (index, system) in std::mem::take(&mut self.held) {
            self.put(system, [index]);
        }
        if !text.is_empty() {
            let (sources, content) = sourced(text);
            self.put(Message::User { content }, sources);
        }
    }

    /// [`close`](Self::close) without `merge_users`: each input message's
    /// pending content as its own message, results first, the `missing`
    /// results in the first (else a message of their own), then the held
    /// system messages.
    fn close_apart(
        &mut self,
        content: Vec<(Option<usize>, UserContent)>,
        missing: Vec<UserContent>,
    ) {
        let mut messages: Vec<(Option<usize>, Vec<UserContent>)> = Vec::new();
        for (source, part) in content {
            match messages.last_mut() {
                Some((last, parts)) if *last == source => parts.push(part),
                _ => messages.push((source, vec![part])),
            }
        }
        match messages.first_mut() {
            Some((_, parts)) => {
                let at = parts.iter().position(|part| !is_result(part));
                let at = at.unwrap_or(parts.len());
                parts.splice(at..at, missing);
            }
            None if !missing.is_empty() => messages.push((None, missing)),
            None => {}
        }
        for (source, mut content) in messages {
            content.sort_by_key(|part| !is_result(part));
            self.put(Message::User { content }, source);
        }
        for (index, system) in std::mem::take(&mut self.held) {
            self.put(system, [index]);
        }
    }
}

/// `content` without its indices, and the indices it holds, each once in
/// the order first met.
fn sourced(content: Vec<(Option<usize>, UserContent)>) -> (Vec<usize>, Vec<UserContent>) {
    let mut sources: Vec<usize> = Vec::new();
    let parts = content.into_iter().map(|(source, part)| {
        if let Some(source) = source
            && !sources.contains(&source)
        {
            sources.push(source);
        }
        part
    });
    let parts = parts.collect();
    (sources, parts)
}

/// The tool calls of the last assistant message in `messages` that no
/// later tool result answers, in call order: what a conversation cut short
/// still owes the model. A turn that ended in an error or was aborted owes
/// none, as its calls never run.
pub fn pending_calls(messages: &[impl Borrow<Message>]) -> Vec<ToolCall> {
    let pending = pending(messages);
    let calls = pending.into_iter().flat_map(|(_, calls)| calls);
    calls.map(|(_, call)| call.clone()).collect()
}

/// [`pending_calls`], with the index of the message asking for them and
/// each call's place among its tool calls.
pub(crate) fn pending<M: Borrow<Message>>(
    messages: &[M],
) -> Option<(usize, Vec<(u32, &ToolCall)>)> {
    let (at, reply) = messages
        .iter()
        .map(Borrow::borrow)
        .enumerate()
        .rev()
        .find_map(|(at, message)| match message {
            Message::Assistant(reply) => Some((at, reply)),
            _ => None,
        })?;
    if reply.stop.as_ref().is_some_and(|stop| stop.is_failure()) {
        return None;
    }
    let results = messages
        .iter()
        .skip(at + 1)
        .flat_map(|message| message.borrow().results())
        .map(|result| (&result.call, ()));
    let answered = answered_by(reply.tool_calls().map(|call| &call.id), results);
    let calls = (0..).zip(reply.tool_calls()).zip(answered);
    let calls = calls.filter_map(|(call, answer)| answer.is_none().then_some(call));
    Some((at, calls.collect()))
}

/// The first index at or after `at` a request may start `messages` from:
/// past every tool result before the first assistant turn from `at`, since
/// its call is cut off, with any text or system message among them. Paired
/// results later on are left alone. `at` past the end is the end.
pub fn safe_start(messages: &[impl Borrow<Message>], at: usize) -> usize {
    messages
        .iter()
        .map(Borrow::borrow)
        .enumerate()
        .skip(at)
        .take_while(|(_, message)| !matches!(message, Message::Assistant(_)))
        .filter(|(_, message)| message.results().next().is_some())
        .last()
        .map_or(at.min(messages.len()), |(index, _)| index + 1)
}

#[cfg(test)]
mod tests;
