//! Conversation history for views, including the entries each compaction replaced.
//!
//! ```
//! use rig_ecs::archive::ordered;
//! use rig_core::conversation::Conversation;
//!
//! let conversation = Conversation::default();
//! assert!(ordered(&conversation, None).is_empty());
//! ```

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use rig_core::conversation::{self, ResultFacts};
use rig_memory::{summarized_in_log, summarized_prefix, summary_in};

use crate::prelude::*;
use crate::session_log::SessionStore;

/// Entries removed from the conversation, keyed by the summary that replaced them.
#[derive(Component, Clone, Debug, Default)]
pub struct Replaced(pub BTreeMap<MessageId, Vec<Entry>>);

/// A live or archived entry, borrowed from its conversation or archive.
#[derive(Clone, Copy)]
pub struct HistoryEntry<'a> {
    pub message: &'a Arc<message::Message>,
    pub id: Option<MessageId>,
    pub author: Option<&'a Author>,
    pub made: Option<u64>,
    pub facts: &'a ResultFacts,
    pub stop: bool,
    pub archived: bool,
    /// Whether the archive has an entry for this id, even if empty.
    pub summary: bool,
    /// Whether this occurrence was reached before any other with this id.
    pub first: bool,
    /// Number of originals expanded above it, counting a nested summary as its originals.
    pub stands_for: usize,
}

/// The live entries with their archived originals immediately before them.
/// Follows each id once across the whole conversation, even in a cycle.
pub fn ordered<'a>(
    conversation: &'a conversation::Conversation,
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
            summary: false,
            first: true,
            stands_for: 0,
        };
        pending.push((root, None));
        while let Some((mut item, before)) = pending.pop() {
            if let Some(before) = before {
                item.stands_for = leaves - before;
            } else if let Some(id) = item.id
                && let Some(archive) = replaced
            {
                item.first = seen.insert(id);
                let entries = archive.get(&id);
                item.summary = entries.is_some();
                if let Some(entries) = entries.filter(|_| item.first) {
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
            leaves += usize::from(item.stands_for == 0);
            ordered.push(item);
        }
    }
    ordered
}

/// Retains only summaries made since the last reset in this batch.
pub(crate) fn forget_at_resets(
    mut changed: MessageReader<ConversationChanged>,
    mut agents: Query<&mut Replaced>,
) {
    let mut since = BTreeMap::<Entity, Vec<MessageId>>::new();
    for ConversationChanged { agent, change } in changed.read() {
        if matches!(change.change, Change::Reset { .. }) {
            since.insert(*agent, Vec::new());
        } else if let (Some(summaries), Some(summary)) =
            (since.get_mut(agent), summary_in(&change.change))
        {
            summaries.push(summary);
        }
    }
    for (agent, summaries) in since {
        if let Ok(mut replaced) = agents.get_mut(agent) {
            replaced.0.retain(|summary, _| summaries.contains(summary));
        }
    }
}

/// Records the entries removed by `apply_summary` before the log is flushed.
pub fn keep(commands: &mut Commands, agent: Entity, spliced: &Spliced, taken: Vec<Entry>) {
    let Some(&summary) = spliced.changed.first() else {
        return;
    };
    commands
        .entity(agent)
        .entry::<Replaced>()
        .or_default()
        .and_modify(move |mut replaced| {
            replaced.0.insert(summary, taken);
        });
}

/// Reads the logs of restored agents that have summaries.
pub(crate) fn replaced_from_logs(
    store: Option<Res<SessionStore>>,
    agents: Query<(Entity, &AgentId, &Conversation)>,
    mut commands: Commands,
) {
    let Some(store) = store else {
        return;
    };
    for (agent, id, conversation) in &agents {
        if summarized_prefix(conversation) > 0 {
            read_replaced(&store, (agent, id), &mut commands);
        }
    }
}

/// A fork's log stops at its cut, unlike the source's archive.
pub(crate) fn replaced_in_fork(
    forked: On<AgentForked>,
    store: Option<Res<SessionStore>>,
    ids: Query<&AgentId>,
    mut commands: Commands,
) {
    if let (Some(store), Ok(id)) = (store, ids.get(forked.fork)) {
        read_replaced(&store, (forked.fork, id), &mut commands);
    }
}

fn read_replaced(store: &SessionStore, (agent, id): (Entity, &AgentId), commands: &mut Commands) {
    match summarized_in_log(&*store.0, &id.0) {
        Ok(replaced) if replaced.is_empty() => {}
        Ok(replaced) => {
            commands.entity(agent).try_insert(Replaced(replaced));
        }
        Err(error) => bevy_log::warn!(
            "what the compactions of {} replaced is not shown: {error}",
            id.0
        ),
    }
}

/// A summary made without `keep` can be recovered once the log has it.
pub(crate) fn load_missing(
    mut changed: MessageReader<ConversationChanged>,
    store: Option<Res<SessionStore>>,
    agents: Query<(&AgentId, Option<&Replaced>)>,
    mut commands: Commands,
) {
    let Some(store) = store else { return };
    let mut loaded = HashSet::new();
    for ConversationChanged { agent, change } in changed.read() {
        if let Some(summary) = summary_in(&change.change)
            && let Ok((id, archive)) = agents.get(*agent)
            && archive.is_none_or(|archive| !archive.0.contains_key(&summary))
            && loaded.insert(*agent)
        {
            read_replaced(&store, (*agent, id), &mut commands);
        }
    }
}
