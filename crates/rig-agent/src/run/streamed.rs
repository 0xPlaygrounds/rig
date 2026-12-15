//! Streamed-turn assembly and early invalid-call diagnostics for [`super::AgentRun`].
//!
//! Drivers ingest a completion stream's items, resolve invalid calls before
//! continuing, and finish with the response the stream folded into. The
//! assembler performs no I/O. Forward items returned directly by ingestion,
//! repair or cut-off retention.
//!
//! ```
//! use rig_agent::run::streamed::StreamedTurnAssembler;
//! let assembler = StreamedTurnAssembler::new(Default::default());
//! assert_eq!(assembler.excluded_assistant_content(), 0);
//! ```

use std::{
    collections::{BTreeMap, VecDeque},
    ops::ControlFlow,
};

use serde::{Deserialize, Serialize};

use rig_core::completion::Message;
use rig_core::error::ProviderError;
use rig_core::message::{AssistantContent, AssistantMessage, ToolCall, ToolName};
use rig_core::streaming::{Item, Part, PartKind, StreamEvent};

use super::{AgentRun, InvalidToolCallAction, PromptError, Recovery, RunState, TurnPolicy};

/// Detect unknown payloads containing assistant content that assembly would lose:
/// tagged assistant blocks or text with a malformed provider item.
fn unknown_payload_loses_assistant_content(payload: &serde_json::Value) -> bool {
    // Read by reference to avoid cloning large unknown payloads.
    if rig_core::json_utils::from_value::<AssistantContent>(payload).is_ok() {
        return true;
    }
    // Malformed metadata must not hide the loss of an otherwise valid text field.
    payload
        .get("text")
        .is_some_and(serde_json::Value::is_string)
        && payload.get("native").is_some()
}

/// One invalid tool call surfaced mid-stream, awaiting a resolution from
/// `AgentRun::resolve_streamed_invalid_tool_call`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamedInvalidToolCall {
    /// The rejected tool call.
    pub tool_call: ToolCall,
    /// Raw argument payload for diagnostics, when available.
    pub args: Option<String>,
    /// The tool policy of the turn the call was judged under.
    pub policy: TurnPolicy,
}

/// Snapshot of a streamed turn at the moment an invalid tool call appeared.
/// Used by the machine to build diagnostics and rollback messages from
/// exactly what the model has produced so far.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartialStreamedTurn {
    /// The turn the reply began, with no content: its origin, so a rolled
    /// back turn is known to come from its model. A reply cut before its end
    /// keeps no provider item, so the rolled back turn replays canonically.
    #[serde(default)]
    pub head: AssistantMessage,
    /// The parts that arrived so far, in response order, text still
    /// streaming included.
    pub content: Vec<AssistantContent>,
    /// Tool calls already validated (or repaired) this turn, in end order.
    pub pending_tool_calls: Vec<ToolCall>,
}

impl PartialStreamedTurn {
    /// The assistant message representing this partial turn, in response
    /// order: each validated call as validated, `current_tool_call` in its
    /// own place, and any other call left out. A call keeps a provider item
    /// only where the partial reply kept it, which a reply cut before its
    /// end never does. `None` when the turn has produced no representable
    /// content.
    pub fn assistant_message(&self, current_tool_call: Option<ToolCall>) -> Option<Message> {
        let (content, _) = self.content_with(current_tool_call);
        if content.is_empty() {
            return None;
        }
        Some(Message::Assistant(self.head.clone().with_content(content)))
    }

    /// The content of [`Self::assistant_message`], and the position in it
    /// of `current_tool_call`. In the resolved content, validated names
    /// are allowed and the current invalid name is not.
    fn content_with(
        &self,
        current_tool_call: Option<ToolCall>,
    ) -> (Vec<AssistantContent>, Option<usize>) {
        let current_slot = self.pending_tool_calls.len();
        let mut calls: VecDeque<_> = self
            .pending_tool_calls
            .iter()
            .cloned()
            .chain(current_tool_call)
            .enumerate()
            .collect();
        let mut content = Vec::new();
        let mut current = None;
        let mut push_call = |content: &mut Vec<AssistantContent>,
                             (slot, call): (usize, ToolCall)| {
            if slot == current_slot {
                current = Some(content.len());
            }
            content.push(AssistantContent::ToolCall(call));
        };
        for part in &self.content {
            match part {
                AssistantContent::ToolCall(call) => {
                    let same_id = |(_, peer): &(usize, ToolCall)| peer.id == call.id;
                    let Some(at) = calls.iter().position(same_id) else {
                        continue;
                    };
                    // Reordered duplicate ids need the resolved function to keep
                    // an invalid call from taking a validated peer's position.
                    let first = calls
                        .get(at)
                        .is_some_and(|(_, c)| c.function == call.function);
                    let at = if first
                        || self
                            .content
                            .iter()
                            .filter_map(AssistantContent::as_tool_call)
                            .filter(|peer| peer.id == call.id)
                            .nth(1)
                            .is_none()
                    {
                        at
                    } else if let Some(exact) = calls
                        .iter()
                        .position(|peer| same_id(peer) && peer.1.function == call.function)
                    {
                        exact
                    } else {
                        continue;
                    };
                    let Some((slot, mut kept)) = calls.remove(at) else {
                        continue;
                    };
                    kept.native.clone_from(&call.native);
                    push_call(&mut content, (slot, kept));
                }
                part if !part.is_blank() => content.push(part.clone()),
                _ => {}
            }
        }
        for (slot, mut call) in calls {
            call.native = None;
            push_call(&mut content, (slot, call));
        }
        (content, current)
    }

    /// Rollback messages for a retried or skipped streamed turn: the partial
    /// assistant turn plus a user message carrying `feedback` for the invalid
    /// call and a synthetic "not executed" result for each validated peer.
    pub fn rollback_messages(&self, invalid_tool_call: ToolCall, feedback: String) -> [Message; 2] {
        // `content_with` always places the call it is given, so `invalid_at` is set.
        let (content, invalid_at) = self.content_with(Some(invalid_tool_call));
        super::feedback_messages(
            self.head.clone(),
            content,
            invalid_at.unwrap_or(usize::MAX),
            &feedback,
        )
    }
}

/// The assembled streamed turn, fed to
/// `AgentRun::streamed_turn`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamedTurn {
    /// The turn's origin, stop and provider message, without content.
    pub head: AssistantMessage,
    /// The assistant content to record in history, in response order,
    /// with ignored calls left out and repaired calls renamed.
    pub choice: Vec<AssistantContent>,
    /// The tool policy the turn was prepared with.
    pub policy: TurnPolicy,
    /// The positions in [`Self::choice`] of the calls the reply was cut off
    /// in the middle of
    /// ([`CompletionResponse::cut_off_calls`](rig_core::completion::CompletionResponse::cut_off_calls)).
    /// Each is answered as cut off and never run, whatever its name.
    pub cut_off: Vec<usize>,
}

/// Provisional items released together with their tool name, when known.
/// Items are owned. The name borrows the turn, so consume or drop the
/// iterator before feeding the next item. No driver-side name table is needed.
#[derive(Debug)]
pub struct Forwarded<'a> {
    prefix: std::vec::IntoIter<Item<StreamEvent>>,
    last: Option<Item<StreamEvent>>,
    name: Option<&'a ToolName>,
}

impl<'a> Iterator for Forwarded<'a> {
    type Item = (Item<StreamEvent>, Option<&'a ToolName>);

    fn next(&mut self) -> Option<Self::Item> {
        let item = self.prefix.next().or_else(|| self.last.take())?;
        Some((item, self.name))
    }
}

fn forward(
    prefix: Vec<Item<StreamEvent>>,
    item: Option<Item<StreamEvent>>,
    name: Option<&ToolName>,
) -> Forwarded<'_> {
    Forwarded {
        prefix: prefix.into_iter(),
        last: item,
        name,
    }
}

/// Result of resolving a mid-stream invalid tool call.
#[derive(Debug)]
#[must_use]
pub enum StreamedResolution<'a> {
    /// The tool name was repaired and held fragments released.
    Repaired {
        /// The validated replacement tool name.
        tool_name: String,
        /// The released provisional items, in order.
        items: Forwarded<'a>,
    },
    /// The turn was rolled back (retry) or the call skipped; corrective
    /// messages, the skip's tool results among them, are already in the
    /// history, where [`project`](crate::run::project) reads them. Finish the
    /// provider stream for usage, record the completion call, then call
    /// `AgentRun::next_step`.
    TurnAbandoned,
    /// Nothing of the invalid call enters the run. Keep consuming the stream.
    Ignored,
}

/// A live call needs only its name. A held call owns the prefix that a
/// repair will release, including the start that will need renaming.
#[derive(Clone, Serialize, Deserialize)]
enum OpenCall {
    Live(ToolName),
    Held(Vec<Item<StreamEvent>>),
}

/// A tool call that ended this turn and was settled without abandoning it.
#[derive(Clone, Serialize, Deserialize)]
struct EndedCall {
    part: Part,
    /// The call with any repair applied.
    call: ToolCall,
    /// Whether a [`StreamedResolution::Ignored`] dropped it.
    ignored: bool,
}

/// Serializable accumulator for one streamed turn. Persisted state requires the
/// same library version; it does not itself resume a provider connection.
/// Drivers must resolve pending invalid calls before ingesting more events.
/// Dropping warns once if assistant content was excluded, otherwise stays silent.
#[derive(Clone, Serialize, Deserialize)]
pub struct StreamedTurnAssembler {
    policy: TurnPolicy,
    /// Tool calls still streaming, by the part's position.
    #[serde(default)]
    open_calls: BTreeMap<usize, OpenCall>,
    /// Settled calls in end order, including ignored calls.
    ended_calls: Vec<EndedCall>,
    /// A complete tool call with a disallowed name, awaiting resolution.
    pending_invalid: Option<(Part, ToolCall)>,
    /// Replayed assistant blocks excluded from assembly this turn (see
    /// [`unknown_payload_loses_assistant_content`]): counted per item,
    /// surfaced as one warning when the guard drops.
    excluded_assistant_content: ExclusionCount,
}

/// Persisted count of excluded assistant blocks. Each clone warns once on drop
/// when nonzero, including cancellation and error paths. A separate drop guard
/// leaves the assembler's fields movable.
#[derive(Default, Clone, Serialize, Deserialize)]
#[serde(transparent)]
struct ExclusionCount(usize);

impl Drop for ExclusionCount {
    fn drop(&mut self) {
        if self.0 > 0 {
            tracing::warn!(
                excluded = self.0,
                "stream items matching rig's tagged assistant-content \
                 serialization were excluded from the assembled assistant \
                 message — replayed assistant blocks are not stream-item \
                 shapes, and their content is lost from assembled history"
            );
        }
    }
}

impl StreamedTurnAssembler {
    /// Create an assembler for one streamed turn with the policy the turn
    /// was prepared with.
    pub fn new(policy: TurnPolicy) -> Self {
        Self {
            policy,
            open_calls: BTreeMap::new(),
            ended_calls: Vec::new(),
            pending_invalid: None,
            excluded_assistant_content: ExclusionCount::default(),
        }
    }

    /// Replayed assistant blocks excluded from assembly so far this turn.
    /// Zero on well-formed provider streams; non-zero means transcript
    /// content was lost (one warning summarizes the count).
    pub fn excluded_assistant_content(&self) -> usize {
        self.excluded_assistant_content.0
    }

    /// The tool the open call named as it started.
    pub fn streaming_tool_name(&self, index: usize) -> Option<&ToolName> {
        match self.open_calls.get(&index)? {
            OpenCall::Live(name) => Some(name),
            OpenCall::Held(prefix) => match prefix.first()? {
                Item::Event(StreamEvent::Start { name, .. }) => name.as_ref(),
                _ => None,
            },
        }
    }

    /// Ingest one item. `Continue` releases zero or more provisional items.
    /// `Break` requires resolving the pending invalid call before continuing.
    ///
    /// # Errors
    /// Returns an error when an invalid tool call is still awaiting resolution.
    pub fn ingest(
        &mut self,
        item: Item<StreamEvent>,
    ) -> Result<ControlFlow<StreamedInvalidToolCall, Forwarded<'_>>, ProviderError> {
        if self.pending_invalid.is_some() {
            return Err(ProviderError::Response(
                "streamed turn ingested while an invalid tool call awaits resolution".to_string(),
            ));
        }
        match item {
            Item::Unknown(ref payload) => {
                if unknown_payload_loses_assistant_content(payload.value()) {
                    self.excluded_assistant_content.0 += 1;
                    tracing::debug!(
                        excluded = self.excluded_assistant_content.0,
                        "stream item is a replayed assistant block, not a \
                         stream-item shape; excluded from assembly"
                    );
                }
            }
            Item::Event(
                event @ (StreamEvent::Start {
                    kind: PartKind::ToolCall,
                    ..
                }
                | StreamEvent::Arguments { .. }),
            ) => {
                let index = event.part().index();
                if let StreamEvent::Start { name, .. } = &event {
                    let call = match name {
                        Some(name) if self.policy.allows(name.as_str()) => {
                            OpenCall::Live(name.clone())
                        }
                        _ => OpenCall::Held(Vec::new()),
                    };
                    self.open_calls.insert(index, call);
                }
                let call = self
                    .open_calls
                    .entry(index)
                    .or_insert_with(|| OpenCall::Held(Vec::new()));
                return Ok(ControlFlow::Continue(match call {
                    OpenCall::Live(name) => {
                        forward(Vec::new(), Some(Item::Event(event)), Some(name))
                    }
                    OpenCall::Held(prefix) => {
                        prefix.push(Item::Event(event));
                        forward(Vec::new(), None, None)
                    }
                }));
            }
            Item::Event(StreamEvent::End {
                part,
                content: AssistantContent::ToolCall(call),
            }) => {
                if !self.policy.allows(call.function.name.as_str()) {
                    self.pending_invalid = Some((part, call.clone()));
                    return Ok(ControlFlow::Break(self.invalid(call)));
                }
                return Ok(ControlFlow::Continue(self.end_call(part, call)));
            }
            Item::Event(_) => {}
        }
        Ok(ControlFlow::Continue(forward(Vec::new(), Some(item), None)))
    }

    fn invalid(&self, call: ToolCall) -> StreamedInvalidToolCall {
        StreamedInvalidToolCall {
            args: Some(call.function.arguments_json()),
            tool_call: call,
            policy: self.policy.clone(),
        }
    }

    /// Recover the unresolved call after restoring a checkpoint.
    pub fn pending_invalid(&self) -> Option<StreamedInvalidToolCall> {
        self.pending_invalid
            .as_ref()
            .map(|(_, call)| self.invalid(call.clone()))
    }

    fn take_invalid(&mut self, run: &AgentRun) -> Result<(Part, ToolCall), PromptError> {
        self.pending_invalid
            .take()
            .ok_or_else(|| run.protocol_violation("no streamed call awaits resolution"))
    }

    /// Release a cut-off call unchanged. The run answers it as cut off
    /// rather than resolving it as invalid.
    pub fn keep_pending_cut_off(&mut self) -> Forwarded<'_> {
        match self.pending_invalid.take() {
            Some((part, call)) => self.end_call(part, call),
            None => forward(Vec::new(), None, None),
        }
    }

    fn end_call(&mut self, part: Part, call: ToolCall) -> Forwarded<'_> {
        let mut prefix = match self.open_calls.remove(&part.index()) {
            Some(OpenCall::Held(prefix)) => prefix,
            _ => Vec::new(),
        };
        if let Some(Item::Event(StreamEvent::Start { name, .. })) = prefix.first_mut() {
            *name = Some(call.function.name.clone());
        }
        let end = StreamEvent::End {
            part,
            content: AssistantContent::ToolCall(call.clone()),
        };
        self.ended_calls.push(EndedCall {
            part,
            call,
            ignored: false,
        });
        forward(
            prefix,
            Some(Item::Event(end)),
            self.ended_calls
                .last()
                .map(|ended| &ended.call.function.name),
        )
    }

    /// Snapshot of the turn so far, for diagnostics and rollback messages:
    /// `partial` is what the stream folded so far
    /// ([`Streamed::partial`](rig_core::streaming::Streamed::partial)).
    /// For a replay with repeated ids, include exactly the calls ingested
    /// through this end, in part order within each id.
    pub fn partial_turn(
        &self,
        partial: &rig_core::completion::CompletionResponse,
    ) -> PartialStreamedTurn {
        self.partial_with_buffered(partial, std::iter::empty())
    }

    pub(crate) fn partial_with_buffered<'a>(
        &'a self,
        partial: &rig_core::completion::CompletionResponse,
        buffered: impl Iterator<Item = &'a Item<StreamEvent>>,
    ) -> PartialStreamedTurn {
        // Lookahead has already folded these calls into the response. Reserve
        // their occurrences without publishing them in the rejected turn.
        let unseen = buffered.filter_map(|item| match item {
            Item::Event(StreamEvent::End {
                part,
                content: AssistantContent::ToolCall(call),
            }) => Some((*part, call)),
            _ => None,
        });
        PartialStreamedTurn {
            head: partial.continued(Vec::new()),
            content: self.resolved(&partial.choice, unseen),
            pending_tool_calls: self
                .ended_calls
                .iter()
                .filter(|ended| !ended.ignored)
                .map(|ended| ended.call.clone())
                .collect(),
        }
    }

    /// Assemble the completed turn from the response the stream folded
    /// into: its choice in response order, with the calls this turn ignored
    /// left out and the ones it repaired renamed. Calls sharing an id must
    /// occur in part order within that id.
    pub fn finish(self, response: &rig_core::completion::CompletionResponse) -> StreamedTurn {
        let choice = self.resolved(&response.choice, std::iter::empty());
        // An ignored call shifts positions, so mark them in the resolved choice.
        let cuts: Vec<_> = response.cut_off_calls().collect();
        let cut_off = choice
            .iter()
            .enumerate()
            .filter_map(|(at, content)| {
                let call = content.as_tool_call()?;
                cuts.iter().any(|cut| cut.id == call.id).then_some(at)
            })
            .collect();
        StreamedTurn {
            head: response.head(),
            choice,
            policy: self.policy,
            cut_off,
        }
    }

    /// A wire can reorder the choice, but issues distinct ids. A replay
    /// may repeat an id, in which case its occurrences follow part order.
    fn resolved<'a>(
        &'a self,
        choice: &[AssistantContent],
        unseen: impl Iterator<Item = (Part, &'a ToolCall)>,
    ) -> Vec<AssistantContent> {
        let pending = self
            .pending_invalid
            .as_ref()
            .map(|(part, call)| (*part, call, false));
        let mut ended: VecDeque<_> = self
            .ended_calls
            .iter()
            .map(|ended| (ended.part, &ended.call, ended.ignored))
            .chain(pending)
            .chain(unseen.map(|(part, call)| (part, call, true)))
            .collect();
        ended
            .make_contiguous()
            .sort_unstable_by_key(|(part, ..)| *part);
        choice
            .iter()
            .filter_map(|content| {
                let AssistantContent::ToolCall(call) = content else {
                    return Some(content.clone());
                };
                let Some((_, ended, ignored)) = ended
                    .iter()
                    .position(|(_, c, _)| c.id == call.id)
                    .and_then(|at| ended.remove(at))
                else {
                    return Some(content.clone());
                };
                (!ignored).then(|| {
                    let mut call = call.clone();
                    call.function.name.clone_from(&ended.function.name);
                    AssistantContent::ToolCall(call)
                })
            })
            .collect()
    }
}

impl AgentRun {
    /// Resolve the assembler's pending call, applying the run's unhandled-call
    /// policy if no hook decided. A repair releases the call for forwarding.
    /// `partial` must describe this attempt at the invalid call's end.
    /// Errors without a pending attempt and invalid call, or on rejected recovery.
    pub fn resolve_streamed_invalid_tool_call<'a>(
        &mut self,
        assembler: &'a mut StreamedTurnAssembler,
        partial: &PartialStreamedTurn,
        action: Option<InvalidToolCallAction>,
    ) -> Result<StreamedResolution<'a>, PromptError> {
        let Some(action) = action.or_else(|| self.unhandled_action()) else {
            return self.ignore_streamed_invalid_tool_call(assembler);
        };
        let recorded = self.pending_attempt("resolve_streamed_invalid_tool_call")?;
        let (part, invalid) = assembler.take_invalid(self)?;
        // Rollback bypasses `streamed_turn`, which normally pins the output tool.
        self.pin_output_tool(&assembler.policy);
        match self.validate_invalid_tool_call_action(
            action,
            &invalid,
            &assembler.policy,
            |run| run.streamed_diagnostic_history(partial, &invalid),
        )? {
            Recovery::Retry(feedback) | Recovery::Skip(feedback) => {
                assembler.open_calls.remove(&part.index());
                self.history
                    .commit(partial.rollback_messages(invalid, feedback));
                self.state = RunState::PreparingRequest {
                    rollback_owed: !recorded,
                };
                Ok(StreamedResolution::TurnAbandoned)
            }
            Recovery::Repair(tool_name) => {
                let mut call = invalid;
                call.function.name = tool_name.clone();
                Ok(StreamedResolution::Repaired {
                    tool_name: tool_name.into(),
                    items: assembler.end_call(part, call),
                })
            }
        }
    }

    /// Drop the pending call without abandoning its peers. Errors without
    /// a pending attempt and invalid call.
    pub fn ignore_streamed_invalid_tool_call<'a>(
        &mut self,
        assembler: &'a mut StreamedTurnAssembler,
    ) -> Result<StreamedResolution<'a>, PromptError> {
        self.pending_attempt("ignore_streamed_invalid_tool_call")?;
        let (part, invalid) = assembler.take_invalid(self)?;
        assembler.open_calls.remove(&part.index());
        assembler.ended_calls.push(EndedCall {
            part,
            call: invalid,
            ignored: true,
        });
        Ok(StreamedResolution::Ignored)
    }
}

#[cfg(test)]
mod tests;
