use super::*;
use rig_memory::{MemoryStore, Writer, history, load};
use std::{io, sync::Arc};

fn write(
    writer: &Writer,
    name: &str,
    c: &mut Conversation,
    messages: impl IntoIterator<Item = Message>,
) {
    for message in messages {
        c.push(message);
        writer.save(name, c);
    }
}

#[test]
fn nested_cut_before_its_sources_divergence_shares_only_the_copied_prefix() {
    fn check() -> Result<(Tree, Entity, Entity, Entity), Box<dyn std::error::Error>> {
        let store = Arc::new(MemoryStore::default());
        let (writer, _) = Writer::open(store.clone())?;
        writer.start();
        let mut world = World::new();
        let (a, b, c) = (
            world.spawn_empty().id(),
            world.spawn_empty().id(),
            world.spawn_empty().id(),
        );
        let mut root = Conversation::new();
        write(
            &writer,
            "root",
            &mut root,
            [
                Message::user("one?"),
                Message::assistant("one"),
                Message::user("two?"),
                Message::assistant("two"),
            ],
        );
        let copy = |from: &str, to: &str, through, messages| {
            let mut base = None;
            let mut child = writer
                .fork_with_state(
                    from,
                    to,
                    rig_memory::fork::ForkPoint::Through(through),
                    |child_lineage, source_lineage, last_included_seq, _| {
                        base = Some(ForkBase {
                            child_lineage,
                            source_agent: AgentId(from.to_owned()),
                            source_lineage,
                            last_included_seq,
                        });
                        Ok(Default::default())
                    },
                )?
                .conversation;
            write(&writer, to, &mut child, messages);
            Ok::<_, rig_memory::SessionError>((base, child))
        };
        let (first, _) = copy(
            "root",
            "left",
            None,
            [Message::user("left?"), Message::assistant("left")],
        )?;
        let (second, _) = copy(
            "left",
            "right",
            Some(
                root.id(1)
                    .ok_or_else(|| io::Error::other("no first reply"))?,
            ),
            [Message::user("right?"), Message::assistant("right")],
        )?;
        writer.flush()?;
        let snapshot = |name: &str, entity, base, from| -> Result<_, rig_memory::SessionError> {
            Ok(Snapshot {
                entity,
                id: AgentId(name.to_owned()),
                base,
                from,
                live: load(&*store, name)?,
                history: history(&*store, name)?,
                archives: Default::default(),
            })
        };
        let legacy = ForkedFrom(vec![rig_ecs::fork::Ancestor {
            agent: "root".to_owned(),
            since: root.next_id(),
        }]);
        let mut snapshots = vec![
            snapshot("root", a, None, None)?,
            snapshot("left", b, first, Some(legacy))?,
            snapshot("right", c, second, None)?,
        ];
        let verified = project_tree(&snapshots, b);
        let left = snapshots
            .get_mut(1)
            .ok_or_else(|| io::Error::other("no left branch"))?;
        left.base = None;
        verify(&project_tree(&snapshots, b), a, b, c);
        Ok((verified, a, b, c))
    }
    let checked = check();
    assert!(checked.is_ok(), "{:?}", checked.as_ref().err());
    if let Ok((tree, a, b, c)) = checked {
        verify(&tree, a, b, c);
    }
}

fn verify(tree: &Tree, a: Entity, b: Entity, c: Entity) {
    assert_eq!(tree.nodes.len(), 8);
    let lca = tree.lca(tree.leaf(b), tree.leaf(c));
    assert_eq!(lca, tree.lca(tree.leaf(c), tree.leaf(b)));
    let suffix = tree.abandoned_suffix((None, &Selection::SwitchToExistingTip(c)));
    assert_eq!(
        suffix
            .iter()
            .map(|e| e.message.as_ref())
            .collect::<Vec<_>>(),
        [
            &Message::assistant("left"),
            &Message::user("left?"),
            &Message::assistant("two"),
            &Message::user("two?")
        ]
    );
    assert_eq!(
        tree.abandoned_suffix((None, &Selection::SwitchToExistingTip(a)))
            .len(),
        2
    );
    for (filter, count) in [
        (TreeFilter::All, 8),
        (TreeFilter::Default, 8),
        (TreeFilter::UserOnly, 4),
        (TreeFilter::NoTools, 8),
        (TreeFilter::LabeledOnly, 1),
    ] {
        let rows = tree.rows(filter, |key, _| {
            (key.origin.0 == "root" && key.id == MessageId::default())
                .then(|| "bookmark".to_owned())
        });
        assert_eq!(rows.iter().filter(|r| r.node.is_some()).count(), count);
        assert!(
            rows.iter()
                .enumerate()
                .all(|(i, r)| r.parent.is_none_or(|p| p < i))
        );
    }
}

#[test]
fn mid_turn_tool_row_snaps_to_the_prior_resting_record() {
    use rig_core::message::{
        AssistantContent, AssistantMessage, CallId, LocalCallId, ToolCall, ToolFunction, ToolName,
    };
    fn build(
        messages: impl IntoIterator<Item = Message>,
    ) -> Result<(Tree, MessageId), Box<dyn std::error::Error>> {
        let store = Arc::new(MemoryStore::default());
        let (writer, _) = Writer::open(store.clone())?;
        writer.start();
        let mut live = Conversation::new();
        write(&writer, "root", &mut live, messages);
        writer.flush()?;
        let entity = Entity::PLACEHOLDER;
        let id = live
            .id(3)
            .ok_or_else(|| io::Error::other("no tool message"))?;
        let snapshot = Snapshot {
            entity,
            id: AgentId("root".to_owned()),
            base: None,
            from: None,
            live: load(&*store, "root")?,
            history: history(&*store, "root")?,
            archives: Default::default(),
        };
        Ok((project_tree(&[snapshot], entity), id))
    }
    let tool = ToolName::new("read");
    assert!(tool.is_ok());
    let Ok(tool) = tool else { return };
    let call = ToolCall::new(
        CallId::Local(LocalCallId::new()),
        ToolFunction::new(tool, serde_json::json!({})),
    );
    let built = build([
        Message::user("one?"),
        Message::assistant("one"),
        Message::user("two?"),
        Message::Assistant(AssistantMessage::new(vec![AssistantContent::ToolCall(
            call,
        )])),
    ]);
    assert!(built.is_ok(), "{:?}", built.as_ref().err());
    let Ok((tree, id)) = built else { return };
    let action = tree
        .node_at(Entity::PLACEHOLDER, id)
        .and_then(|node| tree.resolve_selection(node, false));
    assert!(matches!(
        action,
        Some(Selection::NotAtBoundary {
            fallback_target: Cut { seq: 2, .. },
            ..
        })
    ));
    let count = |filter| {
        tree.rows(filter, |_, _| None)
            .into_iter()
            .filter(|row| row.node.is_some())
            .count()
    };
    assert_eq!(count(TreeFilter::Default), 4);
    assert_eq!(count(TreeFilter::NoTools), 3);
}
