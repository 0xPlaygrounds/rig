use super::*;
use rig_nodes::SessionCommand;

fn chunk(at: usize, more: bool, data: &[u8]) -> SessionCommand {
    SessionCommand::Put {
        id: "key".into(),
        name: "note.txt".into(),
        kind: "text/plain".into(),
        at,
        more,
        data: STANDARD.encode(data),
    }
}

#[test]
fn only_the_sender_on_the_same_agent_can_take_the_exact_sealed_bytes_once() {
    let mut files = Files::default();
    let mut world = World::new();
    let agent = world.spawn_empty().id();
    let other = world.spawn_empty().id();
    let head = chunk(0, true, b"one");
    let tail = chunk(3, false, b"two");
    assert!(files.put("a", agent, &tail).is_err());
    assert!(files.put("a", agent, &head).is_ok());
    assert!(files.put("a", agent, &head).is_ok());
    assert!(files.take("a", agent, &["key".into()]).is_err());
    assert!(files.put("a", other, &tail).is_err());
    assert!(files.put("b", agent, &tail).is_err());
    let sealed = files.put("a", agent, &tail);
    assert_eq!(files.put("a", agent, &tail), sealed);
    assert_eq!(
        files.put("a", agent, &chunk(3, false, b"bad")),
        Err(Reject::Conflict)
    );
    let ids: Vec<_> = files.0.iter().filter_map(|f| f.ready.clone()).collect();
    assert_eq!(ids.len(), 1);
    assert!(files.take("a", other, &ids).is_err());
    assert!(files.take("b", agent, &ids).is_err());
    let parts = files.take("a", agent, &ids).unwrap_or_default();
    assert!(
        matches!(parts.as_slice(), [MessagePart::Attachment(Attachment { content: UserContent::Text(text), .. })] if text.text.contains("onetwo"))
    );
    assert!(files.take("a", agent, &ids).is_err());
}
