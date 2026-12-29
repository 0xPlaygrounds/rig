//! What a streamed reply may show before it is whole.
//!
//! [`StreamGate`] lets the items of a stream through as they arrive, but
//! holds back a tool call the turn does not allow. The run judges the calls
//! once the reply is whole, as it does an unstreamed one
//! ([`AgentRun::model_response`](super::AgentRun::model_response)), and the
//! gate then releases the held calls the accepted turn kept.
//!
//! ```
//! use rig_agent::run::streamed::StreamGate;
//! let gate = StreamGate::new(Default::default());
//! assert_eq!(gate.excluded_assistant_content(), 0);
//! assert!(gate.release(&[]).is_empty());
//! ```

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use rig_core::message::{AssistantContent, ToolCall, ToolName};
use rig_core::streaming::{Item, Part, PartKind, StreamEvent};

use super::TurnPolicy;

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

/// The items one input released, with the tool name of their call, if any.
/// The name borrows the gate, so consume or drop this before the next item.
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
    last: Option<Item<StreamEvent>>,
    name: Option<&ToolName>,
) -> Forwarded<'_> {
    Forwarded {
        prefix: prefix.into_iter(),
        last,
        name,
    }
}

/// A live call needs only its name. A held call owns the items so far,
/// including the start that a repair renames.
#[derive(Clone, Serialize, Deserialize)]
enum OpenCall {
    Live(ToolName),
    Held(Vec<Item<StreamEvent>>),
}

/// A call that ended, with the items before its end.
#[derive(Clone, Serialize, Deserialize)]
struct HeldCall {
    prefix: Vec<Item<StreamEvent>>,
    part: Part,
    call: ToolCall,
}

impl HeldCall {
    /// Its items, as a call of `name`.
    fn into_items(mut self, name: &ToolName) -> Vec<Item<StreamEvent>> {
        if let Some(Item::Event(StreamEvent::Start { name: started, .. })) = self.prefix.first_mut()
        {
            *started = Some(name.clone());
        }
        self.call.function.name = name.clone();
        self.prefix.push(Item::Event(StreamEvent::End {
            part: self.part,
            content: AssistantContent::ToolCall(self.call),
        }));
        self.prefix
    }
}

/// Holds back the tool calls of one streamed reply that its turn does not
/// allow. Persisted state requires the same library version; it does not
/// itself resume a provider connection. Dropping warns once if assistant
/// content was excluded, otherwise stays silent.
#[derive(Clone, Serialize, Deserialize)]
pub struct StreamGate {
    policy: TurnPolicy,
    /// The calls seen so far, by the part's position.
    #[serde(default)]
    calls: BTreeMap<usize, OpenCall>,
    /// Whole calls the turn does not allow, in end order.
    held: Vec<HeldCall>,
    /// Whole calls already shown, so that none stands in for a held one.
    shown: Vec<ToolCall>,
    /// Replayed assistant blocks the reply leaves out (see
    /// [`unknown_payload_loses_assistant_content`]): counted per item,
    /// surfaced as one warning when the guard drops.
    excluded_assistant_content: ExclusionCount,
}

/// Persisted count of excluded assistant blocks. Each clone warns once on drop
/// when nonzero, including cancellation and error paths. A separate drop guard
/// leaves the gate's fields movable.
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

impl StreamGate {
    /// A gate for one streamed reply, with the policy its turn was prepared
    /// with.
    pub fn new(policy: TurnPolicy) -> Self {
        Self {
            policy,
            calls: BTreeMap::new(),
            held: Vec::new(),
            shown: Vec::new(),
            excluded_assistant_content: ExclusionCount::default(),
        }
    }

    /// Replayed assistant blocks left out of the reply so far. Zero on
    /// well-formed provider streams; non-zero means transcript content was
    /// lost (one warning summarizes the count).
    pub fn excluded_assistant_content(&self) -> usize {
        self.excluded_assistant_content.0
    }

    /// Take one item, and return what may be shown now: the item, nothing
    /// for a call the turn does not allow, or a whole call that settled on
    /// an allowed name at its end.
    pub fn ingest(&mut self, item: Item<StreamEvent>) -> Forwarded<'_> {
        match item {
            Item::Unknown(ref payload) => {
                if unknown_payload_loses_assistant_content(payload.value()) {
                    self.excluded_assistant_content.0 += 1;
                    tracing::debug!(
                        excluded = self.excluded_assistant_content.0,
                        "stream item is a replayed assistant block, not a \
                         stream-item shape; excluded from the reply"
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
                let call = self
                    .calls
                    .entry(event.part().index())
                    .or_insert_with(|| OpenCall::Held(Vec::new()));
                if let StreamEvent::Start { name, .. } = &event {
                    *call = match name {
                        Some(name) if self.policy.allows(name.as_str()) => {
                            OpenCall::Live(name.clone())
                        }
                        _ => OpenCall::Held(Vec::new()),
                    };
                }
                return match call {
                    OpenCall::Live(name) => {
                        forward(Vec::new(), Some(Item::Event(event)), Some(name))
                    }
                    OpenCall::Held(prefix) => {
                        prefix.push(Item::Event(event));
                        forward(Vec::new(), None, None)
                    }
                };
            }
            Item::Event(StreamEvent::End {
                part,
                content: AssistantContent::ToolCall(call),
            }) => {
                let ended = OpenCall::Live(call.function.name.clone());
                let prefix = match self.calls.insert(part.index(), ended) {
                    Some(OpenCall::Held(prefix)) => prefix,
                    _ => Vec::new(),
                };
                let allowed = self.policy.allows(call.function.name.as_str());
                let call = HeldCall { prefix, part, call };
                if !allowed {
                    self.held.push(call);
                    return forward(Vec::new(), None, None);
                }
                self.shown.push(call.call.clone());
                let name = match self.calls.get(&part.index()) {
                    Some(OpenCall::Live(name)) => Some(name),
                    _ => None,
                };
                let items = name.map(|name| call.into_items(name)).unwrap_or_default();
                return forward(items, None, name);
            }
            Item::Event(_) => {}
        }
        forward(Vec::new(), Some(item), None)
    }

    /// The held calls that `accepted`, the content of the accepted turn
    /// ([`AgentRun::accepted_content`](super::AgentRun::accepted_content)),
    /// kept, each under the name it has there. One the turn left out is
    /// never shown.
    pub fn release(self, accepted: &[AssistantContent]) -> Vec<(Item<StreamEvent>, ToolName)> {
        // A repair changes only the name; calls can share an id.
        let same = |a: &ToolCall, b: &ToolCall| {
            a.id == b.id
                && a.function.arguments == b.function.arguments
                && a.function.invalid_arguments == b.function.invalid_arguments
        };
        let mut kept: Vec<_> = accepted
            .iter()
            .filter_map(AssistantContent::as_tool_call)
            .collect();
        for shown in &self.shown {
            let at = kept
                .iter()
                .position(|call| call.function.name == shown.function.name && same(call, shown));
            if let Some(at) = at {
                kept.remove(at);
            }
        }
        let mut released = Vec::new();
        for held in self.held {
            let at = kept.iter().position(|call| same(call, &held.call));
            if let Some(at) = at {
                let name = &kept.remove(at).function.name;
                let items = held.into_items(name).into_iter();
                released.extend(items.map(|item| (item, name.clone())));
            }
        }
        released
    }
}

#[cfg(test)]
mod tests;
