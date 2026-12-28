use std::collections::BTreeMap;

use rig_core::completion::Message;
use rig_core::conversation::Conversation;
use rig_core::message::{AssistantContent, AssistantMessage, CallId, ToolName};
use serde_json::json;

use crate::{Files, MemoryStore, SessionMeta, excerpt};

/// A listing written by an older rig, with a field this one does not know
/// (a name), reads with it skipped.
#[test]
fn a_listing_reads_back_and_unknown_fields_are_skipped() {
    let store = MemoryStore::default();
    assert_eq!(SessionMeta::read(&store), None);
    let old = br#"{"name":"release","title":"fix the parser","labels":{"spent":"$1"},"updated":7}"#;
    assert!(store.write_file("meta.json", old).is_ok());
    let meta = SessionMeta {
        title: "fix the parser".to_owned(),
        labels: BTreeMap::from([("spent".to_owned(), "$1".to_owned())]),
        updated: 7,
        ..SessionMeta::default()
    };
    assert_eq!(SessionMeta::read(&store).as_ref(), Some(&meta));
    assert!(SessionMeta::default().write(&store).is_ok());
    assert_eq!(SessionMeta::read(&store), Some(SessionMeta::default()));
}

/// A picker's line for each kind of message says who wrote it and the
/// start of its text: the tools an assistant called when it said nothing,
/// and nothing for the user's tool results.
#[test]
fn an_excerpt_says_who_wrote_a_message_and_how_it_starts() {
    let shell = ToolName::new("shell").expect("a tool name");
    let read = ToolName::new("read").expect("a tool name");
    let calls = vec![
        AssistantContent::tool_call("c1", shell.clone(), json!({})),
        AssistantContent::tool_call("c2", read, json!({})),
    ];
    let conversation = Conversation::from_messages([
        Message::system("be brief"),
        Message::user(format!("fix\n  the parser {}", "x".repeat(80))),
        Message::Assistant(AssistantMessage::new(calls)),
        Message::tool_result(CallId::from_wire("c1"), shell, "a.rs"),
        Message::assistant("done"),
    ]);
    let lines: Vec<String> = conversation
        .entries()
        .map(|entry| excerpt(&entry))
        .collect();
    let cut = format!("user: fix the parser {}…", "x".repeat(44));
    assert_eq!(
        lines,
        [
            "system: be brief",
            cut.as_str(),
            "calls: shell, read",
            "tool results:",
            "assistant: done",
        ]
    );
}

/// A listed value is the current agent's, else that of the first other
/// agent by id that has one, whatever order the agents started in.
#[test]
fn relisting_takes_a_value_from_the_current_agent_then_by_id() {
    let agent = |id: &str, value: Option<&str>| crate::SavedAgent {
        id: id.to_owned(),
        saved: value
            .map(|value| BTreeMap::from([("k".to_owned(), json!(value))]))
            .unwrap_or_default(),
        ..crate::SavedAgent::default()
    };
    let session = |current: &str| crate::Session {
        agents: vec![
            agent("c", Some("from c")),
            agent("b", Some("from b")),
            agent("a", Some("from a")),
            agent("d", None),
        ],
        saved: BTreeMap::from([(crate::CURRENT.to_owned(), json!(current))]),
        ..crate::Session::default()
    };
    let listed = std::collections::BTreeSet::from(["k".to_owned()]);
    let relisted = |current: &str| {
        let mut meta = SessionMeta::default();
        meta.relist(&session(current), &listed);
        meta.listed.get("k").cloned()
    };
    assert_eq!(relisted("b"), Some(json!("from b")));
    assert_eq!(relisted("d"), Some(json!("from a")));
}

/// `try_read` distinguishes a missing listing (`Ok(None)`) from corrupt
/// JSON (`Err(InvalidData)`) and I/O read failures (`Err`).
#[test]
fn try_read_distinguishes_missing_from_corrupt_and_unreadable() {
    let store = MemoryStore::default();
    assert!(matches!(SessionMeta::try_read(&store), Ok(None)));

    assert!(store.write_file(crate::META, b"{ corrupt").is_ok());
    let corrupt = SessionMeta::try_read(&store);
    assert!(
        corrupt
            .as_ref()
            .is_err_and(|error| error.kind() == std::io::ErrorKind::InvalidData),
        "{corrupt:?}"
    );
    assert_eq!(SessionMeta::read(&store), None);

    struct BrokenFiles;
    impl Files for BrokenFiles {
        fn read_file(&self, _name: &str) -> std::io::Result<Vec<u8>> {
            Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "denied",
            ))
        }
        fn write_file(&self, _name: &str, _bytes: &[u8]) -> std::io::Result<()> {
            Ok(())
        }
        fn append_file(&self, _name: &str, _bytes: &[u8]) -> std::io::Result<()> {
            Ok(())
        }
        fn remove_file(&self, _name: &str) -> std::io::Result<()> {
            Ok(())
        }
        fn files(&self) -> std::io::Result<Vec<String>> {
            Ok(Vec::new())
        }
    }
    let denied = SessionMeta::try_read(&BrokenFiles);
    assert!(
        denied
            .as_ref()
            .is_err_and(|error| error.kind() == std::io::ErrorKind::PermissionDenied),
        "{denied:?}"
    );
}

/// An agent under a retired one is gone with it, as a restore has it.
#[test]
fn relisting_takes_nothing_from_under_a_retired_agent() {
    let agent = |id: &str, key: &str| crate::SavedAgent {
        id: id.to_owned(),
        saved: BTreeMap::from([(key.to_owned(), json!(id))]),
        ..crate::SavedAgent::default()
    };
    let session = crate::Session {
        agents: vec![
            crate::SavedAgent {
                retired: true,
                ..agent("gone", "a")
            },
            crate::SavedAgent {
                parent: Some("gone".to_owned()),
                ..agent("under", "goal")
            },
            agent("live", "kept"),
        ],
        ..crate::Session::default()
    };
    let listed = ["a", "goal", "kept"].map(str::to_owned);
    let mut meta = SessionMeta::default();
    meta.relist(&session, &listed.into_iter().collect());
    let left: Vec<_> = meta.listed.keys().map(String::as_str).collect();
    assert_eq!(left, ["kept"]);
}
