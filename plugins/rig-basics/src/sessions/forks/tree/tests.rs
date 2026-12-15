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
        let mut picker = Picker::default();
        let rows = tree.rows(
            &mut picker,
            |_| None,
            filter,
            |key, _| {
                (key.origin.0 == "root" && key.id == MessageId::default())
                    .then(|| "bookmark".to_owned())
            },
        );
        assert_eq!(rows.len(), picker.items.len());
        assert_eq!(
            rows.iter()
                .filter(|r| matches!(r, Row::Message(..)))
                .count(),
            count
        );
        assert!(
            picker
                .items
                .iter()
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
        tree.rows(&mut Picker::default(), |_| None, filter, |_, _| None)
            .into_iter()
            .filter(|row| matches!(row, Row::Message(..)))
            .count()
    };
    assert_eq!(count(TreeFilter::Default), 4);
    assert_eq!(count(TreeFilter::NoTools), 3);
}

fn snapshot(store: &MemoryStore, live: Conversation) -> Result<Snapshot, rig_memory::SessionError> {
    Ok(Snapshot {
        entity: Entity::PLACEHOLDER,
        id: AgentId("root".into()),
        base: None,
        from: None,
        live,
        history: history(store, "root")?,
        archives: rig_memory::summarized_in_log(store, "root")?,
    })
}

#[test]
fn r1_selecting_a_compaction_summary_snaps_to_the_archived_turn_not_its_descendant() {
    fn build() -> Result<(Tree, u64), Box<dyn std::error::Error>> {
        let store = Arc::new(MemoryStore::default());
        let (writer, _) = Writer::open(store.clone())?;
        writer.start();
        let mut live = Conversation::new();
        write(
            &writer,
            "root",
            &mut live,
            [
                Message::user("one?"),
                Message::assistant("one"),
                Message::user("two?"),
                Message::assistant("two"),
            ],
        );
        let prefix = live
            .messages()
            .get(..2)
            .ok_or_else(|| io::Error::other("missing prefix"))?
            .to_vec();
        rig_memory::apply_summary(
            &mut live,
            &prefix,
            &rig_memory::SummaryState {
                summary: "first exchange".into(),
                ..Default::default()
            },
        )
        .ok_or_else(|| io::Error::other("no compaction"))?;
        writer.save("root", &mut live);
        writer.flush()?;
        let snapshot = snapshot(&store, live)?;
        let checkpoint = snapshot
            .history
            .get(1)
            .ok_or_else(|| io::Error::other("missing first reply"))?
            .0
            .seq;
        Ok((project_tree(&[snapshot], Entity::PLACEHOLDER), checkpoint))
    }
    let built = build();
    assert!(built.is_ok(), "{:?}", built.as_ref().err());
    let Ok((tree, checkpoint)) = built else {
        return;
    };
    let entity = Entity::PLACEHOLDER;
    let lookup = |id: &str| tree.node_at(entity, id.parse().ok()?);
    let summary = lookup("m4");
    let Some((index, action)) =
        summary.and_then(|index| Some((index, tree.resolve_selection(index, true)?)))
    else {
        assert!(summary.is_some(), "missing compaction summary");
        return;
    };
    assert!(
        matches!(action, Selection::NotAtBoundary { fallback_target: Cut { seq, .. }, .. } if seq == checkpoint)
    );
    let target = tree.nodes.get(index).and_then(|node| node.target.as_ref());
    assert!(target.is_some());
    assert_eq!(
        target,
        lookup("m1")
            .and_then(|i| tree.label_key(i))
            .map(|(key, _)| key)
    );
    let ids: Vec<_> = tree
        .abandoned_suffix((Some(index), &action))
        .iter()
        .filter_map(|entry| entry.id)
        .map(|id| id.to_string())
        .collect();
    assert_eq!(ids, ["m3", "m2", "m4"]);
}

#[test]
fn r1_a_live_image_is_projected_when_the_log_reloads_it_in_a_different_representation() {
    use rig_core::message::{DocumentSourceKind, Image, UserContent};
    fn build() -> Result<Tree, rig_memory::SessionError> {
        let store = Arc::new(MemoryStore::default());
        let (writer, _) = Writer::open(store.clone())?;
        writer.start();
        let mut live = Conversation::new();
        write(
            &writer,
            "root",
            &mut live,
            [
                Message::User {
                    content: vec![UserContent::Image(Image {
                        data: DocumentSourceKind::Raw(vec![1, 2, 3, 4]),
                        ..Default::default()
                    })],
                },
                Message::assistant("I see it"),
            ],
        );
        writer.flush()?;
        Ok(project_tree(
            &[snapshot(&store, live)?],
            Entity::PLACEHOLDER,
        ))
    }
    let built = build();
    assert!(built.is_ok(), "{:?}", built.as_ref().err());
    if let Ok(tree) = built {
        assert!(
            tree.node_at(Entity::PLACEHOLDER, MessageId::default())
                .is_some()
        );
        assert_eq!(tree.nodes.len(), 2);
    }
}

#[test]
fn r1_a_tip_on_a_split_is_a_child_of_the_foldable_split_row() {
    fn build() -> Result<(Tree, Entity), rig_memory::SessionError> {
        let store = Arc::new(MemoryStore::default());
        let (writer, _) = Writer::open(store.clone())?;
        writer.start();
        let mut live = Conversation::new();
        write(
            &writer,
            "root",
            &mut live,
            [Message::user("question"), Message::assistant("answer")],
        );
        let mut world = World::new();
        let left = world.spawn_empty().id();
        let right = world.spawn_empty().id();
        writer.flush()?;
        let mut snapshots = vec![snapshot(&store, live)?];
        for (name, entity) in [("left", left), ("right", right)] {
            let mut base = None;
            let mut live = writer
                .fork_with_state(
                    "root",
                    name,
                    rig_memory::fork::ForkPoint::Through(None),
                    |child_lineage, source_lineage, last_included_seq, _| {
                        base = Some(ForkBase {
                            child_lineage,
                            source_lineage,
                            last_included_seq,
                            source_agent: AgentId("root".into()),
                        });
                        Ok(Default::default())
                    },
                )?
                .conversation;
            write(&writer, name, &mut live, [Message::user(name)]);
            writer.flush()?;
            snapshots.push(Snapshot {
                entity,
                id: AgentId(name.into()),
                base,
                from: None,
                live,
                history: history(&*store, name)?,
                archives: Default::default(),
            });
        }
        Ok((project_tree(&snapshots, left), left))
    }
    let built = build();
    assert!(built.is_ok(), "{:?}", built.as_ref().err());
    if let Ok((tree, left)) = built {
        let mut picker = Picker::default();
        let rows = tree.rows(&mut picker, |_| None, TreeFilter::All, |_, _| None);
        assert_eq!(rows.len(), picker.items.len());
        let split = picker
            .items
            .iter()
            .position(|row| row.label.contains("assistant m1"));
        assert!(split.is_some());
        assert_eq!(
            rows.iter()
                .zip(&picker.items)
                .find(|(row, _)| matches!(row, Row::Tip(tip) if *tip == Entity::PLACEHOLDER))
                .map(|(_, item)| item.parent),
            Some(split),
            "{:?}",
            picker
                .items
                .iter()
                .map(|row| (&row.label, row.parent))
                .collect::<Vec<_>>()
        );
        assert!(matches!(rows.get(picker.selected), Some(Row::Tip(tip)) if *tip == left));
    }
}
