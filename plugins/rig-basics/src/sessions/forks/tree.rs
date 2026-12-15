//! Project branch logs into a navigable tree without storing a second transcript.

use std::collections::{HashMap, HashSet};

use bevy_ecs::prelude::*;
use bevy_reflect::prelude::*;
use rig_core::conversation::{Author, AuthorKind, Change, Conversation, Entry, Lineage, MessageId};
use rig_core::message::Message;
use rig_ecs::agent::AgentId;
use rig_ecs::fork::{ForkBase, ForkedFrom};
use rig_ecs::session_log::{Never, ReflectSaved};
use rig_harness::pick::{PickItem, Picker};
use rig_memory::{LogRecord, Stamp, fork::at_rest, summary_author, summary_in};
use serde::{Deserialize, Serialize};

pub(super) const PURPOSE: &str = "branch_summary";

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct NodeKey {
    pub origin: AgentId,
    pub id: MessageId,
    // Edits and resets can reuse an id; a copied record keeps its sequence.
    pub seq: u64,
}

#[derive(Component, Reflect, Clone, Default, Serialize, Deserialize)]
#[reflect(opaque, Component, Saved(Never), Serialize, Deserialize)]
pub(super) struct BranchLabels(pub Vec<Label>);

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Label {
    pub id: MessageId,
    pub seq: u64,
    pub lineage: Lineage,
    pub text: String,
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) enum TreeFilter {
    #[default]
    Default,
    NoTools,
    UserOnly,
    LabeledOnly,
    All,
}

pub(crate) fn family<'a>(id: &'a AgentId, from: Option<&'a ForkedFrom>) -> &'a str {
    from.and_then(|from| from.agents().last())
        .map_or(id.0.as_str(), |id| id)
}

pub(super) struct Snapshot {
    pub entity: Entity,
    pub id: AgentId,
    pub base: Option<ForkBase>,
    pub from: Option<ForkedFrom>,
    pub live: Conversation,
    pub history: Vec<(Stamp, LogRecord)>,
    pub archives: std::collections::BTreeMap<MessageId, Vec<Entry>>,
}

#[derive(Clone, Copy)]
pub(super) struct Cut {
    pub source: Entity,
    pub lineage: Lineage,
    pub seq: u64,
}

#[derive(Clone)]
pub(super) enum Selection {
    SwitchToExistingTip(Entity),
    BranchAfter {
        cut: Cut,
    },
    RewindUser {
        cut: Cut,
        draft: String,
    },
    NotAtBoundary {
        fallback_target: Cut,
        notice: &'static str,
    },
}

impl Selection {
    pub fn source(&self) -> Entity {
        match self {
            Self::SwitchToExistingTip(entity) => *entity,
            Self::BranchAfter { cut, .. }
            | Self::RewindUser { cut, .. }
            | Self::NotAtBoundary {
                fallback_target: cut,
                ..
            } => cut.source,
        }
    }
}

struct Version {
    entry: Entry,
    seq: u64,
    before: Rest,
    after: Option<Rest>,
}

#[derive(Clone, Copy, Default)]
struct Rest {
    seq: u64,
    tip: Option<(MessageId, u64)>,
}

struct Replay {
    versions: HashMap<MessageId, Vec<Version>>,
}

impl Replay {
    fn new(snapshot: &Snapshot) -> Option<Self> {
        let mut conversation = Conversation::new();
        let mut versions = HashMap::<_, Vec<Version>>::new();
        let mut rest = Rest::default();
        for (stamp, record) in &snapshot.history {
            let LogRecord::Change(change) = record else {
                continue;
            };
            let (start, count) = match &change.change {
                Change::Push { entries } => (conversation.messages().len(), entries.len()),
                Change::Splice { from, with, .. } => (*from, with.len()),
                Change::Reset { .. } => (0, usize::MAX),
                _ => (0, 0),
            };
            let summary = summary_in(&change.change);
            let before_summary = match &change.change {
                Change::Splice { from, removed, .. } if summary.is_some() => {
                    // The summary is shown after its archive, not after the retained tail.
                    conversation
                        .entries()
                        .take(from.saturating_add(removed.len()))
                        .rev()
                        .find_map(|entry| versions.get(&entry.id)?.last()?.after)
                        .unwrap_or_default()
                }
                _ => rest,
            };
            conversation.apply(change).ok()?;
            for entry in conversation.entries().skip(start).take(count) {
                let own = conversation.entry(entry.index)?;
                let versions = versions.entry(entry.id).or_default();
                if matches!(change.change, Change::Reset { .. })
                    || versions.last().is_none_or(|last| last.entry != own)
                {
                    versions.push(Version {
                        entry: own,
                        seq: stamp.seq,
                        before: if summary == Some(entry.id) {
                            before_summary
                        } else {
                            rest
                        },
                        after: None,
                    });
                }
            }
            if at_rest(&conversation) {
                let tip = conversation.entries().next_back().and_then(|entry| {
                    let version = versions.get_mut(&entry.id)?.last_mut()?;
                    let at = Rest {
                        seq: stamp.seq,
                        tip: Some((entry.id, version.seq)),
                    };
                    version.after.get_or_insert(at);
                    at.tip
                });
                rest = Rest {
                    seq: stamp.seq,
                    tip,
                };
            }
        }
        Some(Self { versions })
    }
}

struct Node {
    parent: Option<usize>,
    children: Vec<usize>,
    key: NodeKey,
    entry: Entry,
    action: Selection,
    target: Option<NodeKey>,
    origin_lineage: Lineage,
}

pub(super) struct Tree {
    nodes: Vec<Node>,
    roots: Vec<usize>,
    tips: Vec<(Entity, Option<usize>)>,
    pub active: Entity,
}

pub(super) enum Row {
    Message(usize, String),
    Tip(Entity),
}

fn same_prefix(source: &Snapshot, child: &Snapshot, base: &ForkBase) -> bool {
    let prefix = |history: &[(Stamp, LogRecord)]| {
        history.partition_point(|(at, _)| at.seq <= base.last_included_seq)
    };
    let (source_end, child_end) = (prefix(&source.history), prefix(&child.history));
    base.source_lineage == source.live.lineage()
        && base.child_lineage == child.live.lineage()
        && u64::try_from(source_end).ok() == Some(base.last_included_seq)
        && source.history.get(..source_end) == child.history.get(..child_end)
}

fn expanded(snapshot: &Snapshot) -> Vec<Entry> {
    let mut pending: Vec<_> = snapshot
        .live
        .entries()
        .rev()
        .filter_map(|entry| snapshot.live.entry(entry.index))
        .map(|entry| (entry, false))
        .collect();
    let mut result = Vec::new();
    let mut visited = HashSet::new();
    while let Some((entry, expanded)) = pending.pop() {
        let Some(id) = entry.id else { continue };
        if expanded {
            result.push(entry);
        } else if visited.insert(id) {
            if let Some(archive) = snapshot.archives.get(&id) {
                pending.push((entry, true));
                pending.extend(archive.iter().rev().cloned().map(|entry| (entry, false)));
            } else {
                result.push(entry);
            }
        }
    }
    result
}

pub(super) fn project_tree(family: &[Snapshot], active: Entity) -> Tree {
    let by_id: HashMap<_, _> = family
        .iter()
        .map(|snapshot| (&snapshot.id.0, snapshot))
        .collect();
    let verified: HashMap<_, _> = family
        .iter()
        .filter_map(|child| {
            let base = child.base.as_ref()?;
            let source = *by_id.get(&base.source_agent.0)?;
            (source.entity != child.entity && same_prefix(source, child, base))
                .then_some((child.entity, (source, base.last_included_seq)))
        })
        .collect();
    let mut tree = Tree {
        nodes: Vec::new(),
        roots: Vec::new(),
        tips: Vec::new(),
        active,
    };
    let mut known = HashMap::<_, usize>::new();
    for branch in family {
        let Some(replay) = Replay::new(branch) else {
            continue;
        };
        let key = |id, seq| {
            let mut origin = branch;
            for _ in family {
                match verified.get(&origin.entity) {
                    Some((source, limit)) if seq <= *limit => origin = source,
                    _ => break,
                }
            }
            let legacy = if origin.base.is_none() {
                origin.from.as_ref().and_then(|from| from.made_by(id))
            } else {
                None
            };
            NodeKey {
                origin: legacy.map_or_else(|| origin.id.clone(), |id| AgentId(id.to_owned())),
                id,
                seq,
            }
        };
        let mut parent = None;
        for entry in expanded(branch) {
            let Some(id) = entry.id else { continue };
            let Some(versions) = replay.versions.get(&id) else {
                continue;
            };
            let newest = || versions.iter().rev();
            // Prefer the exact archived version; live blobs can differ from the replay.
            let Some(version) = newest()
                .find(|v| v.entry == entry)
                .or_else(|| newest().find(|v| v.entry.made == entry.made))
            else {
                continue;
            };
            let node_key = key(id, version.seq);
            let identity = (parent, node_key.clone());
            if let Some(index) = known.get(&identity).copied().filter(|index| {
                tree.nodes
                    .get(*index)
                    .is_some_and(|node| node.entry.made == entry.made)
            }) {
                parent = Some(index);
                continue;
            }
            let cut = |at: Rest| Cut {
                source: branch.entity,
                lineage: branch.live.lineage(),
                seq: at.seq,
            };
            let (action, target) = if is_user(&entry) {
                let text = Conversation::from_messages([entry.message.clone()]);
                let draft = rig_harness::prelude::typed(&text, 0).unwrap_or_default();
                (
                    Selection::RewindUser {
                        cut: cut(version.before),
                        draft,
                    },
                    version.before,
                )
            } else if let Some(after) = version.after {
                (Selection::BranchAfter { cut: cut(after) }, after)
            } else {
                (
                    Selection::NotAtBoundary {
                        fallback_target: cut(version.before),
                        notice: "Not a turn boundary; branched at the preceding resting point.",
                    },
                    version.before,
                )
            };
            let index = tree.nodes.len();
            let origin_lineage = by_id
                .get(&node_key.origin.0)
                .map_or(branch.live.lineage(), |origin| origin.live.lineage());
            tree.nodes.push(Node {
                parent,
                children: Vec::new(),
                key: node_key,
                entry,
                action,
                target: target.tip.map(|(id, seq)| key(id, seq)),
                origin_lineage,
            });
            match parent.and_then(|parent| tree.nodes.get_mut(parent)) {
                Some(node) => node.children.push(index),
                None => tree.roots.push(index),
            }
            known.insert(identity, index);
            parent = Some(index);
        }
        tree.tips.push((branch.entity, parent));
    }
    tree
}

fn is_user(entry: &Entry) -> bool {
    entry
        .author
        .as_ref()
        .is_none_or(|author| author.kind == AuthorKind::User && author.title.is_none())
        && matches!(entry.message.as_ref(), Message::User { content } if content.iter().any(|part| part.as_tool_result().is_none()))
}

impl Tree {
    pub fn node_at(&self, source: Entity, id: MessageId) -> Option<usize> {
        self.path(self.leaf(source))
            .find(|&index| self.nodes.get(index).is_some_and(|node| node.key.id == id))
    }

    pub fn label_key(&self, index: usize) -> Option<(&NodeKey, Lineage)> {
        self.nodes
            .get(index)
            .map(|node| (&node.key, node.origin_lineage))
    }

    pub fn resolve_selection(&self, index: usize, existing: bool) -> Option<Selection> {
        let node = self.nodes.get(index)?;
        if existing
            && !is_user(&node.entry)
            && let Some((entity, _)) = self.tips.iter().find(|(_, leaf)| *leaf == Some(index))
        {
            return Some(Selection::SwitchToExistingTip(*entity));
        }
        Some(node.action.clone())
    }

    fn leaf(&self, entity: Entity) -> Option<usize> {
        self.tips
            .iter()
            .find_map(|(tip, leaf)| (*tip == entity).then_some(*leaf))
            .flatten()
    }

    fn path(&self, leaf: Option<usize>) -> impl Iterator<Item = usize> + '_ {
        std::iter::successors(leaf, |&index| self.nodes.get(index)?.parent)
    }

    fn lca(&self, old_leaf: Option<usize>, target: Option<usize>) -> Option<usize> {
        let path: HashSet<_> = self.path(target).collect();
        self.path(old_leaf).find(|node| path.contains(node))
    }

    pub fn abandoned_suffix(&self, (index, action): (Option<usize>, &Selection)) -> Vec<Entry> {
        let leaf = self.leaf(self.active);
        let target = match action {
            Selection::SwitchToExistingTip(entity) => self.leaf(*entity),
            _ => index
                .and_then(|index| self.nodes.get(index))
                .and_then(|node| {
                    let target = node.target.as_ref()?;
                    self.path(index).find(|&index| {
                        self.nodes
                            .get(index)
                            .is_some_and(|node| &node.key == target)
                    })
                }),
        };
        let lca = self.lca(leaf, target);
        // Detached histories do not prove a common prefix.
        if lca.is_none() && action.source() != self.active {
            return Vec::new();
        }
        self.path(leaf)
            .take_while(|node| Some(*node) != lca)
            .filter_map(|node| self.nodes.get(node).map(|node| node.entry.clone()))
            .collect()
    }

    pub fn rows<'a>(
        &self,
        picker: &mut Picker,
        agent: impl Fn(Entity) -> Option<&'a AgentId>,
        filter: TreeFilter,
        label: impl Fn(&NodeKey, Lineage) -> Option<String>,
    ) -> Vec<Row> {
        let active: HashSet<_> = self.path(self.leaf(self.active)).collect();
        let mut rows = Vec::new();
        let tip_item = |tip, parent, picker: &mut Picker| {
            let marker = if tip == self.active {
                picker.selected = picker.items.len();
                "● current"
            } else {
                "○"
            };
            let label = match agent(tip) {
                Some(id) => format!("{marker} branch tip · {}", id.short()),
                None => format!("{marker} branch tip"),
            };
            picker.items.push(PickItem {
                label,
                parent,
                ..Default::default()
            });
            Row::Tip(tip)
        };
        let mut pending: Vec<_> = self
            .roots
            .iter()
            .rev()
            .map(|&root| (root, None, String::new(), ""))
            .collect();
        while let Some((index, parent, gutter, connector)) = pending.pop() {
            let Some(node) = self.nodes.get(index) else {
                continue;
            };
            let bookmark = label(&node.key, node.origin_lineage);
            let user = is_user(&node.entry);
            let assistant = matches!(node.entry.message.as_ref(), Message::Assistant { .. });
            let summary = node.entry.author.as_ref() == Some(&summary_author());
            let transfer = node.entry.author.as_ref() == Some(&Author::plugin(PURPOSE));
            let visible = match filter {
                TreeFilter::Default => {
                    bookmark.is_some() || user || assistant || summary || transfer
                }
                TreeFilter::NoTools => {
                    user || summary
                        || transfer
                        || matches!(node.entry.message.as_ref(), Message::Assistant(reply) if reply.tool_calls().next().is_none())
                }
                TreeFilter::UserOnly => user,
                TreeFilter::LabeledOnly => bookmark.is_some(),
                TreeFilter::All => true,
            };
            let mut owner = parent;
            if visible {
                let role = if user {
                    "user"
                } else if summary {
                    "compaction"
                } else if transfer {
                    "branch summary"
                } else if assistant {
                    "assistant"
                } else {
                    "tool / plugin"
                };
                let marker = if active.contains(&index) {
                    "●"
                } else {
                    "○"
                };
                let text = rig_memory::serialize_conversation(&[node.entry.message.as_ref()]);
                let excerpt: String = text
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .chars()
                    .take(120)
                    .collect();
                let bookmark = bookmark.map_or_else(String::new, |text| format!(" [{text}]"));
                if node.children.len() > 1 {
                    owner = Some(rows.len());
                }
                picker.items.push(PickItem {
                    label: format!(
                        "{gutter}{connector}{marker} {role} {}{bookmark} {excerpt}",
                        node.key.id
                    ),
                    parent,
                    ..Default::default()
                });
                rows.push(Row::Message(index, text));
            }
            let split = node.children.len() > 1;
            for (at, &child) in node.children.iter().enumerate().rev() {
                let last = at + 1 == node.children.len();
                let continuation = match connector {
                    "├─ " => "│  ",
                    "└─ " => "   ",
                    _ => "",
                };
                let gutter = format!("{gutter}{continuation}");
                let connector = if !split {
                    ""
                } else if last {
                    "└─ "
                } else {
                    "├─ "
                };
                pending.push((child, owner, gutter, connector));
            }
            for &(tip, leaf) in &self.tips {
                if leaf == Some(index) {
                    rows.push(tip_item(tip, owner, picker));
                }
            }
        }
        for &(tip, leaf) in &self.tips {
            if leaf.is_none() {
                rows.push(tip_item(tip, None, picker));
            }
        }
        rows
    }
}

#[cfg(test)]
mod tests;
