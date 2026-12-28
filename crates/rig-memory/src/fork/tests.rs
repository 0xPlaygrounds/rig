use std::sync::Arc;

use rig_core::completion::Message;
use rig_core::conversation::{Aside, Author, Conversation, MessageId};

use crate::{MemoryStore, Session, Writer, apply_summary, as_of, history, load, summarized_in_log};

/// A running writer on a fresh store, started.
fn writer() -> (Arc<MemoryStore>, Writer) {
    let store = Arc::new(MemoryStore::default());
    let (writer, _) = Writer::open(store.clone()).expect("opened");
    writer.start();
    (store, writer)
}

/// Pushes each of `messages` to `conversation` and saves it to the log
/// `log` after each, so each is a record of its own.
fn say(writer: &Writer, log: &str, conversation: &mut Conversation, messages: &[Message]) {
    for message in messages {
        conversation.push(message.clone());
        writer.save(log, conversation);
    }
}

/// Messages of `texts`: a user's question for each ending in `?`, an
/// answer for the others.
fn said(texts: &[&str]) -> Vec<Arc<Message>> {
    let message = |text: &&str| match text.ends_with('?') {
        true => Message::user(*text),
        false => Message::assistant(*text),
    };
    texts.iter().map(message).map(Arc::new).collect()
}

/// A fork copies the log up to a turn boundary at or before the message it
/// is given: the whole log, through an answer, just before a question (a
/// question that asks for a turn is at no boundary), or nothing; and it
/// goes on as a log of its own, read back as it was written.
#[test]
fn a_fork_copies_the_log_up_to_a_turn_boundary_and_goes_on_by_itself() {
    let (store, writer) = writer();
    let mut main = Conversation::new();
    let turns = [
        Message::user("one?"),
        Message::assistant("one."),
        Message::user("two?"),
        Message::assistant("two."),
    ];
    say(&writer, "main", &mut main, &turns);
    let id = |at: usize| main.id(at).expect("an id");
    let fork = |to: &str, through: Option<MessageId>| writer.fork_log("main", to, through);

    let whole = fork("whole", None).expect("forked");
    assert_eq!(whole.conversation.messages(), main.messages());
    let answered = fork("answered", Some(id(1))).expect("forked");
    assert_eq!(answered.conversation.messages(), said(&["one?", "one."]));
    let asked = fork("asked", Some(id(2))).expect("forked");
    assert_eq!(asked.conversation.messages(), said(&["one?", "one."]));
    let first = fork("first", Some(id(0))).expect("forked");
    assert!(first.conversation.messages().is_empty());
    let nowhere: MessageId = "m99".parse().expect("an id");
    assert!(fork("nowhere", Some(nowhere)).is_err());
    assert!(fork("whole", None).is_err(), "a log that exists is refused");

    // The copy keeps the ids and goes on in its own log, with no reset.
    assert_eq!(answered.conversation.id(1), Some(id(1)));
    let mut copy = answered.conversation;
    let saved = {
        copy.push(Message::user("three?"));
        writer.save("answered", &mut copy)
    };
    assert_eq!(saved.len(), 1, "one push, not a reset");
    writer.flush().expect("flushed");
    assert_eq!(load(&*store, "answered").expect("read"), copy);
    assert_eq!(load(&*store, "main").expect("read"), main);
    let read = Session::read(&*store).expect("read");
    assert_eq!(read.agents.len(), 5);
}

#[test]
fn a_fork_of_a_retired_agent_stays_live_on_reopen() {
    let (store, writer) = writer();
    let mut main = Conversation::new();
    say(
        &writer,
        "main",
        &mut main,
        &[Message::user("one?"), Message::assistant("one.")],
    );
    writer.retire("main");
    let child = writer.fork_log("main", "child", None).expect("forked");
    assert!(!child.retired);
    assert_eq!(child.conversation.messages(), main.messages());

    let (_, reopened) = Writer::open(store).expect("reopened");
    assert!(reopened.agent("main").is_none());
    assert_eq!(reopened.agent("child"), Some(&child));
}

#[test]
fn a_historical_cut_can_stop_inside_a_copied_prefix_but_the_stored_log_cannot() {
    use crate::{SessionError, Store};

    let (store, writer) = writer();
    writer.save_value("root", "mode", Some(serde_json::json!(1)), true);
    writer.retire("root");
    let child = writer.fork_log("root", "child", None).expect("forked");
    let records = history(&*store, "child").expect("child history");
    let (retired, _) = records.last().expect("copied retirement");
    let before = Session::as_of(&*store, retired.n).expect("inside copied prefix");
    assert_eq!(before.agent("child"), Some(&child));

    let bytes = store.read_log("child").expect("child log");
    let lines = crate::format::LogLines::parse(bytes);
    let (_, end, _) = lines.iter().nth(1).expect("saved value");
    store
        .replace_log("child", lines.len(), lines.prefix(end))
        .expect("shortened");
    assert!(matches!(
        Writer::open(store),
        Err(SessionError::Record { log, line: 1, .. }) if log == "child"
    ));
}

#[test]
fn only_retirements_after_the_copied_prefix_retire_the_fork() {
    use super::ForkPoint;
    use serde_json::json;

    let (store, writer) = writer();
    writer.save_value("root", "mode", Some(json!("early")), true);
    writer.retire("root");
    writer.save_value("root", "mode", Some(json!("late")), true);
    let child = writer.fork_log("root", "child", None).expect("forked");
    let copied = history(&*store, "child").expect("child history");
    assert_eq!(copied, history(&*store, "root").expect("root history"));
    assert_eq!(child.saved.get("mode"), Some(&json!("late")));

    writer.retire("child");
    writer.flush().expect("flushed");
    let source = history(&*store, "child").expect("child history");
    let (retired, _) = source.last().expect("child retirement");
    let before = Session::as_of(&*store, retired.n).expect("before retirement");
    assert_eq!(before.agent("child"), Some(&child));
    let lineage = child.conversation.lineage();
    let point = ForkPoint::Checkpoint {
        lineage,
        seq: retired.seq,
    };
    let mut base = None;
    let copy = writer
        .fork_with_state("child", "copy", point, |_, parent, seq, _| {
            base = Some((parent, seq));
            Ok(std::collections::BTreeMap::from([("new".into(), json!(1))]))
        })
        .expect("forked again");
    assert_eq!(base, Some((lineage, retired.seq)));
    let records = history(&*store, "copy").expect("copy history");
    let ((added, _), prefix) = records.split_last().expect("initial state");
    assert_eq!(prefix, source.as_slice());
    assert_eq!(added.seq, retired.seq + 1);
    assert!(added.n > retired.n);
    assert_eq!(copy.saved.get("new"), Some(&json!(1)));
    assert_eq!(copy.saved.get("mode"), Some(&json!("late")));
    let (_, reopened) = Writer::open(store).expect("reopened");
    assert!(reopened.agent("root").is_none());
    assert!(reopened.agent("child").is_none());
    assert_eq!(reopened.agent("copy"), Some(&copy));
}

/// A fork made after a compaction holds what it replaced: the copy has
/// the records that made the summary, with their stamps.
#[test]
fn a_fork_made_after_a_compaction_holds_what_it_replaced() {
    let (store, writer) = writer();
    let mut main = Conversation::new();
    let turns = [
        Message::user("one?"),
        Message::assistant("one."),
        Message::user("two?"),
        Message::assistant("two."),
    ];
    say(&writer, "main", &mut main, &turns);
    let read = main.messages().get(..2).unwrap_or_default().to_vec();
    assert!(apply_summary(&mut main, &read, "Asked one.").is_some());
    writer.save("main", &mut main);
    say(&writer, "main", &mut main, &[Message::user("three?")]);
    say(&writer, "main", &mut main, &[Message::assistant("three.")]);

    let copy = writer.fork_log("main", "fork", None).expect("forked");
    assert_eq!(copy.conversation.messages(), main.messages());
    let found = summarized_in_log(&*store, "fork").expect("read");
    let replaced = copy
        .conversation
        .id(0)
        .and_then(|summary| found.get(&summary));
    let replaced = replaced.map(|entries| entries.iter().map(|entry| entry.message.clone()));
    let replaced: Option<Vec<_>> = replaced.map(Iterator::collect);
    assert_eq!(replaced.as_deref(), Some(&*said(&["one?", "one."])));
    // The copy's history reads as the source's did, record for record.
    let copied = history(&*store, "fork").expect("history");
    let source = history(&*store, "main").expect("history");
    assert_eq!(copied, source);
    let (stamp, _) = copied.get(2).expect("a third record");
    let then = as_of(&*store, "fork", stamp.n).expect("as of");
    assert_eq!(then.messages(), said(&["one?", "one."]));
}

#[test]
fn r1_a_fork_of_an_unlogged_empty_agent_uses_a_real_source_header() {
    use super::ForkPoint;
    use crate::session::{log_lines, read_header};

    fn check() -> Result<bool, crate::SessionError> {
        let (store, writer) = writer();
        say(
            &writer,
            "earlier",
            &mut Conversation::new(),
            &[Message::user("earlier")],
        );
        writer.flush()?;
        let header = |name| {
            let lines = log_lines(&*store, name)?.unwrap_or_default();
            let (_, _, first) = lines
                .iter()
                .next()
                .ok_or_else(|| std::io::Error::other(format!("missing {name} header")))?;
            read_header(name, first)
        };
        let mut base = (Default::default(), 0);
        let child = writer.fork_with_state(
            "empty",
            "child",
            ForkPoint::Through(None),
            |_, source, seq, _| {
                base = (source, seq);
                Ok(Default::default())
            },
        )?;
        let (source_stamp, source) = header("empty")?;
        let (child_stamp, _) = header("child")?;
        Ok(child.conversation.messages().is_empty()
            && base.0 != Default::default()
            && base == (source.lineage, source_stamp.seq)
            && child_stamp.n == source_stamp.n
            && source_stamp.n > header("earlier")?.0.n)
    }
    let checked = check();
    assert!(matches!(checked, Ok(true)), "{checked:?}");
}

/// A message that waits for its agent is the source's to deliver: no fork
/// has it, in the same session or in one of its own, and other asides stay.
#[test]
fn a_fork_leaves_the_messages_that_wait_for_the_source_to_it() {
    let (store, writer) = writer();
    let mut main = Conversation::new();
    say(&writer, "main", &mut main, &[Message::user("one?")]);
    for kind in ["rig.inbox", "rig.inbox.held", "rig.inboxes"] {
        let value = serde_json::json!(format!("waits in {kind}"));
        main.add_aside(Aside::new(kind, Author::rig(), value));
    }
    say(&writer, "main", &mut main, &[Message::assistant("one.")]);
    let gone = main.add_aside(Aside::new("rig.inbox", Author::rig(), "read".into()));
    main.remove_aside(gone);
    writer.save("main", &mut main);
    let kinds = |conversation: &Conversation| {
        let asides = conversation.asides();
        asides
            .map(|(_, aside)| aside.kind.clone())
            .collect::<Vec<_>>()
    };

    let copy = writer.fork_log("main", "copy", None).expect("forked");
    assert_eq!(copy.conversation.messages(), main.messages());
    assert_eq!(kinds(&copy.conversation), ["rig.inboxes"]);
    writer.flush().expect("flushed");
    assert_eq!(
        kinds(&load(&*store, "copy").expect("read")),
        ["rig.inboxes"]
    );
    assert_eq!(kinds(&load(&*store, "main").expect("read")).len(), 3);
    let again = writer.fork_log("copy", "again", None).expect("forked");
    assert_eq!(kinds(&again.conversation), ["rig.inboxes"]);

    let other = MemoryStore::default();
    let settings = std::collections::BTreeMap::new();
    super::extract(&*store, &other, ("main", "own"), None, settings).expect("extracted");
    let own = load(&other, "own").expect("read");
    assert_eq!(own.messages(), main.messages());
    assert_eq!(kinds(&own), ["rig.inboxes"]);
}
