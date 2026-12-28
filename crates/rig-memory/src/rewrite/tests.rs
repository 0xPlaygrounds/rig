use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::Arc;

use rig_core::completion::Message;
use rig_core::conversation::{Aside, Author, Change, Conversation};
use rig_core::message::{ImageMediaType, UserContent};
use serde_json::json;

use super::{Messages, Place, Rewrite, Strings, map_strings, rewrite_file};
use crate::format::stamp_of;
use crate::{
    Files, LogRewrite, MemoryStore, SESSION, Session, SessionError, Store, Writer, load, rewrite,
    save,
};
use rig_core::tool::content_hash;

/// Replaces `sk-1` with `[R]` everywhere.
fn redact() -> Strings<impl Fn(&mut String) -> bool + Send + Sync> {
    Strings(|text: &mut String| {
        let hit = text.contains("sk-1");
        if hit {
            *text = text.replace("sk-1", "[R]");
        }
        hit
    })
}

fn image(data: &str, media_type: ImageMediaType) -> UserContent {
    UserContent::image_base64(data, Some(media_type), None)
}

/// Every log of `store` with its bytes.
fn logs(store: &dyn Store) -> BTreeMap<String, Vec<u8>> {
    let names = store.logs().expect("listed");
    let read = |name: String| {
        let bytes = store.read_log(&name).expect("read");
        (name, bytes)
    };
    names.into_iter().map(read).collect()
}

/// Everything `store` holds, to tell that nothing was written.
fn everything(store: &MemoryStore) -> (BTreeMap<String, Vec<u8>>, Vec<String>, Vec<String>) {
    let mut files = store.files().expect("listed");
    files.sort();
    let blobs = files.iter().filter(|name| name.starts_with("blobs/"));
    let blobs = blobs.cloned().collect();
    (logs(store), blobs, files)
}

fn lines(bytes: &[u8]) -> Vec<&[u8]> {
    bytes
        .split_inclusive(|byte| *byte == b'\n')
        .collect::<Vec<_>>()
}

/// A rewrite maps every value of every record in place: each record keeps
/// its place and stamp, an unchanged one its bytes; a changed log gets a
/// fresh lineage and says who rewrote it; every file goes through it; a
/// value read before it no longer saves; a blob no record names any more
/// is removed.
#[test]
fn a_rewrite_maps_every_value_in_place_keeping_each_records_stamp() {
    let store = Arc::new(MemoryStore::default());
    let (writer, _) = Writer::open(store.clone()).expect("opened");
    writer.start();
    let mut main = Conversation::new();
    let look = main.push(Message::User {
        content: vec![
            UserContent::text("look at sk-1"),
            image("cG5n", ImageMediaType::PNG),
        ],
    });
    main.push(Message::User {
        content: vec![image("Z2lm", ImageMediaType::GIF)],
    });
    main.push(Message::assistant("the key sk-1 is set"));
    let note = json!({ "sk-1": "about sk-1" });
    main.add_aside(Aside::new("note", Author::plugin("btw"), note).after(Some(look)));
    writer.save("main", &mut main);
    writer.save_value("main", "rig::title", Some(json!("about sk-1")), true);
    writer.save_value(SESSION, "theme", Some(json!("dark")), false);
    let mut other = Conversation::from_messages([Message::user("plain")]);
    writer.save("other", &mut other);
    let mut plain = Conversation::from_messages([Message::user("unchanged reset")]);
    let reset = writer.save("other", &mut plain);
    assert!(matches!(reset.as_slice(), [only] if matches!(only.change, Change::Reset { .. })));
    let mut replaced = Conversation::from_messages([Message::user("a reset with sk-1")]);
    let reset = writer.save("other", &mut replaced);
    assert!(matches!(reset.as_slice(), [only] if matches!(only.change, Change::Reset { .. })));
    let mut clean = Conversation::from_messages([Message::user("nothing to hide")]);
    writer.save("clean", &mut clean);
    writer.flush().expect("flushed");
    let files: [(&str, &[u8]); 4] = [
        ("meta.json", b"{\n  \"title\": \"sk-1\"\n}\n"),
        (
            "effects.jsonl",
            b"{\"a\":\"sk-1\"}\n{\"b\":1}\n{\"torn sk-1",
        ),
        ("notes.md", b"a line with sk-1\n"),
        ("image.bin", &[0xff, 0xfe, b's', b'k', b'-', b'1']),
    ];
    for (name, bytes) in files {
        store.write_file(name, bytes).expect("written");
    }
    let before = logs(&*store);
    let stale = load(&*store, "main").expect("loaded");
    let blobs = crate::blobs::blob_names(&*store).expect("listed");
    assert_eq!(blobs.len(), 2);

    let by = Author::plugin("redact");
    let rewritten = rewrite(&*store, by.clone(), &redact()).expect("rewritten");
    let names: Vec<&str> = rewritten.logs.iter().map(|log| log.log.as_str()).collect();
    assert_eq!(names, ["main", "other"]);
    let main_log = rewritten.logs.first().expect("main");
    // Two pushes, the aside and the title; the push of only an image is
    // left.
    assert_eq!(main_log.records, 4);
    assert_eq!(
        rewritten.files,
        ["effects.jsonl", "meta.json", "notes.md"],
        "a binary file is left"
    );
    assert!(rewritten.blobs_removed.is_empty());

    let after = logs(&*store);
    for (name, old) in &before {
        let new = after.get(name).expect("still there");
        let (old, new) = (lines(old), lines(new));
        assert_eq!(old.len(), new.len(), "{name}");
        for (at, (old, new)) in old.iter().zip(&new).enumerate() {
            assert_eq!(
                stamp_of(old).expect("a stamp"),
                stamp_of(new).expect("a stamp")
            );
            let secret = String::from_utf8_lossy(old).contains("sk-1");
            if at > 0 && !secret {
                assert_eq!(old, new, "an unchanged record keeps its bytes");
            }
            assert!(!String::from_utf8_lossy(new).contains("sk-1"), "{name}");
        }
    }
    assert_eq!(after.get("clean"), before.get("clean"));
    assert_eq!(after.get(SESSION), before.get(SESSION));
    let read = |name| store.read_file(name).expect("a file");
    assert_eq!(read("meta.json"), b"{\n  \"title\": \"[R]\"\n}\n");
    assert_eq!(
        read("effects.jsonl"),
        b"{\"a\":\"[R]\"}\n{\"b\":1}\n{\"torn [R]"
    );
    assert_eq!(read("notes.md"), b"a line with [R]\n");

    let session = Session::read(&*store).expect("read");
    let saved = session.agent("main").expect("main");
    assert_eq!(saved.saved.get("rig::title"), Some(&json!("about [R]")));
    assert_eq!(saved.conversation.revision(), main.revision());
    assert_ne!(saved.conversation.lineage(), main.lineage());
    let rewrote = &saved.rewrites;
    assert!(matches!(rewrote.as_slice(), [LogRewrite { by: who, .. }] if *who == by));
    let texts: Vec<String> = saved
        .conversation
        .messages()
        .iter()
        .map(|message| text_of(message))
        .collect();
    assert_eq!(texts, ["look at [R]", "", "the key [R] is set"]);
    assert!(
        saved
            .conversation
            .messages()
            .first()
            .is_some_and(|message| message.images().count() == 1),
        "the image is read back from its blob"
    );
    let (_, aside) = saved.conversation.asides().next().expect("the aside");
    assert_eq!(aside.value, json!({ "[R]": "about [R]" }));
    let other = session.agent("other").expect("other");
    assert_eq!(
        other.conversation.messages(),
        [Message::user("a reset with [R]")].map(std::sync::Arc::new)
    );
    let mut stale = stale;
    stale.push(Message::user("more sk-1"));
    let refused = save(&*store, "main", &mut stale);
    assert!(
        matches!(&refused, Err(SessionError::Changed { log }) if log == "main"),
        "{refused:?}"
    );

    // A map that takes an image out of every record leaves its blob unnamed.
    let images_only = |content: &[UserContent]| {
        content
            .iter()
            .all(|item| matches!(item, UserContent::Image(_)))
    };
    let drop_images = Messages(move |message: &mut Message| match message {
        Message::User { content } if images_only(content.as_slice()) => {
            *message = Message::user("[an image]");
            true
        }
        _ => false,
    });
    let rewritten = rewrite(&*store, Author::plugin("tidy"), &drop_images).expect("rewritten");
    assert_eq!(rewritten.blobs_removed.len(), 1);
    assert!(rewritten.files.is_empty(), "messages only");
    assert_eq!(crate::blobs::blob_names(&*store).expect("listed").len(), 1);
    assert!(
        blobs
            .iter()
            .any(|blob| rewritten.blobs_removed.contains(blob))
    );
    let main = Session::read(&*store).expect("read");
    assert_eq!(
        main.agent("main").map(|agent| agent.rewrites.len()),
        Some(2)
    );
}

/// Shortening text can invalidate a citation. Check the bytes, since a
/// later read would silently drop an invalid span even if it was written.
#[test]
fn a_reset_keeps_only_citations_that_still_fit() {
    use crate::format::{Out, Stamp, parse, write};
    use rig_core::message::{Citation, Text};

    let stamp = Stamp {
        n: 1,
        seq: 1,
        t: 42,
    };
    let line = |text| {
        let mut state = Conversation::new();
        state.dated(42, |state| {
            state.push(Message::User {
                content: vec![UserContent::Text(text)],
            })
        });
        let change = Change::Reset {
            state: Box::new(state),
        };
        let mut bytes = Vec::new();
        write(&mut bytes, stamp, None, Out::Change(&change)).expect("written");
        bytes
    };
    let text = Text::new("Dock Seven");
    let mut citation = Citation::new([]);
    citation.span = Some(text.span(5..10).expect("the span of Seven"));
    let original = line(text.with_citations([citation]));
    let (_, body) = parse(&original).expect("a reset");
    let shorten = Messages(|message: &mut Message| {
        if let Message::User { content } = message
            && let Some(UserContent::Text(text)) = content.first_mut()
        {
            text.text.truncate(4);
            return true;
        }
        false
    });
    let mut bytes = Vec::new();
    assert!(
        super::map_record(
            "main",
            stamp,
            body,
            &shorten,
            &MemoryStore::default(),
            &mut bytes
        )
        .expect("rewritten")
    );
    assert_eq!(bytes, line(Text::new("Dock")));
}

fn text_of(message: &Message) -> String {
    match message {
        Message::User { content } => content
            .iter()
            .filter_map(|item| match item {
                UserContent::Text(text) => Some(text.text.clone()),
                _ => None,
            })
            .collect(),
        Message::Assistant(_) | Message::System { .. } => serde_json::to_value(message)
            .ok()
            .and_then(|value| {
                let text = value.pointer("/content/0/text")?.as_str()?.to_owned();
                Some(text)
            })
            .unwrap_or_default(),
    }
}

/// A session of another format, or broken, is refused before anything is
/// written.
#[test]
fn a_session_it_cannot_read_is_refused_before_anything_is_written() {
    let store = MemoryStore::default();
    let mut conversation = Conversation::from_messages([Message::user("sk-1")]);
    save(&store, "main", &mut conversation).expect("saved");
    store.write_file("notes.md", b"sk-1").expect("written");
    let old = store.clone();
    old.append_log(
        "old",
        0,
        b"{\"seq\":0,\"n\":9,\"t\":0,\"type\":\"header\",\"format\":\"rig-session/1\",\"log\":\"old\",\"lineage\":7}\n",
    )
    .expect("written");
    let before = everything(&store);
    let refused = rewrite(&store, Author::plugin("redact"), &redact());
    assert!(
        matches!(&refused, Err(SessionError::Format { found: Some(found), .. }) if found == "rig-session/1"),
        "{refused:?}"
    );
    assert_eq!(everything(&store), before);

    // An empty log holds no record.
    let held = |log| store.read_log(log).map_or(0, |bytes| bytes.len() as u64);
    store.replace_log("old", held("old"), b"").expect("emptied");
    store
        .append_log(
            "main",
            held("main"),
            b"{\"seq\":2,\"n\":2,\"t\":0,\"type\":\"mystery\"}\n",
        )
        .expect("written");
    let before = everything(&store);
    let refused = rewrite(&store, Author::plugin("redact"), &redact());
    assert!(
        matches!(&refused, Err(SessionError::Record { line: 3, .. })),
        "{refused:?}"
    );
    assert_eq!(everything(&store), before);
}

/// A rewrite reads every log before it writes, then sets every torn tail
/// aside, as opening the session does: a cut last record, and a log whose
/// first write was cut short, so what each held is mapped as a file.
#[test]
fn a_rewrite_sets_aside_every_torn_tail_once_every_log_reads() {
    let store = MemoryStore::default();
    let mut conversation = Conversation::from_messages([Message::user("sk-1")]);
    save(&store, "main", &mut conversation).expect("saved");
    let held = |log| store.read_log(log).map_or(0, |bytes| bytes.len() as u64);
    let (tail, first): (&[u8], &[u8]) = (b"{\"seq\":2,\"sk-1", b"{\"seq\":0,\"sk-1");
    store.append_log("main", held("main"), tail).expect("torn");
    store.append_log("fresh", 0, first).expect("torn");
    // Sort last in key order so premature repair of `fresh` or `main`
    // before every log validates would mutate the store before refusal.
    store
        .append_log("z-bad", 0, b"{\"seq\":0}\n")
        .expect("written");
    let before = everything(&store);
    let refused = rewrite(&store, Author::plugin("redact"), &redact());
    assert!(
        matches!(&refused, Err(SessionError::Format { log, .. }) if log == "z-bad"),
        "{refused:?}"
    );
    assert_eq!(everything(&store), before);

    store
        .replace_log("z-bad", held("z-bad"), b"")
        .expect("emptied");
    let rewritten = rewrite(&store, Author::plugin("redact"), &redact()).expect("rewritten");
    let part = |log, tail| format!("recovered/{log}-{}.part", content_hash(tail).0);
    let (main, fresh) = (part("main", tail), part("fresh", first));
    let mut parts = [fresh.clone(), main.clone()];
    parts.sort();
    assert_eq!(rewritten.files, parts);
    assert_eq!(
        store.read_file(&main).expect("set aside"),
        b"{\"seq\":2,\"[R]"
    );
    assert_eq!(
        store.read_file(&fresh).expect("set aside"),
        b"{\"seq\":0,\"[R]"
    );
    assert_eq!(store.read_log("fresh").expect("a log"), b"");
    assert_eq!(Session::read(&store).expect("read").repairs, []);
}

/// A 200-byte log name fits `<log>.jsonl` on a 255-byte filesystem component
/// limit, while `<log>-<sha256>.part` would exceed it. Setting aside its
/// torn first header on `DirStore` uses `recovered/long/<log>/<sha256>.part`,
/// which also avoids colliding with a flat recovery file whose name matches
/// a second log's name.
#[cfg(feature = "fs")]
#[test]
fn a_long_log_name_sets_aside_a_torn_first_header_on_dirstore() {
    let dir = std::env::temp_dir().join(format!("rig-memory-long-log-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let outcome = (|| {
        let store = crate::DirStore::open(&dir)?;
        let short = "a".repeat(120);
        let first = b"{\"seq\":0,\"sk-1";
        let hash = content_hash(first).0;
        let colliding = format!("{short}-{hash}.part");
        store.append_log(&short, 0, first)?;
        store.append_log(&colliding, 0, first)?;
        let rewritten = rewrite(&store, Author::plugin("redact"), &redact())?;
        let flat = format!("recovered/{short}-{hash}.part");
        let nested = format!("recovered/long/{colliding}/{hash}.part");
        let mut expected = vec![flat.clone(), nested.clone()];
        expected.sort();
        assert_eq!(rewritten.files, expected);
        assert_eq!(store.read_file(&flat)?, b"{\"seq\":0,\"[R]");
        assert_eq!(store.read_file(&nested)?, b"{\"seq\":0,\"[R]");
        assert_eq!(store.read_log(&short)?, b"");
        assert_eq!(store.read_log(&colliding)?, b"");
        assert_eq!(Session::read(&store)?.repairs, []);
        Ok::<_, Box<dyn std::error::Error>>(())
    })();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(outcome.is_ok(), "{outcome:?}");
}

/// A map that also changes a field name or a tag of a message keeps the
/// message readable and still maps its data.
#[test]
fn a_map_that_hits_a_field_name_keeps_the_message_readable() {
    let text = Strings(|text: &mut String| {
        let hit = text.contains("text");
        if hit {
            *text = text.replace("text", "[R]");
        }
        hit
    });
    let mut message = Message::user("my text");
    assert!(text.message(&Place::File { name: "x" }, &mut message));
    assert_eq!(message, Message::user("my [R]"));
}

/// An object's values are mapped before its keys, and a key the map
/// changed while saying it changed nothing stays as it was.
#[test]
fn an_object_maps_its_values_before_its_keys_and_drops_an_unreported_key_edit() {
    let hits = Cell::new(0);
    let first_hit_only = |text: &mut String| {
        let hit = hits.get() == 0 && text.contains("sk");
        if hit {
            hits.set(1);
            *text = text.replace("sk", "[R]");
        }
        hit
    };
    let mut value = json!({"a-sk": "no", "m": "sk-val"});
    assert!(map_strings(&mut value, &first_hit_only));
    assert_eq!(value, json!({"a-sk": "no", "m": "[R]-val"}));

    let unreported = |text: &mut String| {
        text.push('!');
        false
    };
    let mut value = json!({"a": 1, "b": 2});
    assert!(!map_strings(&mut value, &unreported));
    assert_eq!(value, json!({"a": 1, "b": 2}));
}

#[test]
fn what_a_plugin_keeps_outside_the_store_maps_through_the_same_rewrite() {
    let kept = MemoryStore::default();
    kept.write_file("tui/history.jsonl", b"\"my key is sk-1\"\n\"hello\"\n")
        .expect("written");
    assert!(rewrite_file(&kept, "tui/history.jsonl", &redact()).expect("mapped"));
    let mapped = kept.read_file("tui/history.jsonl").expect("read");
    assert_eq!(mapped, b"\"my key is [R]\"\n\"hello\"\n");
    assert!(!rewrite_file(&kept, "tui/missing.jsonl", &redact()).expect("left"));
}

/// What the calls of an entry published is rewritten with it, in a push
/// and in a reset, so a redaction or a path remap reaches a saved diff.
#[test]
fn a_rewrite_reaches_what_the_calls_of_an_entry_published() {
    use rig_core::conversation::{CallRef, Entry, ResultFacts};
    use rig_core::message::{CallId, ToolName};
    use rig_core::tool::{FileRead, FilesRead, ToolContext, content_hash};

    let store = Arc::new(MemoryStore::default());
    let (writer, _) = Writer::open(store.clone()).expect("opened");
    writer.start();
    let call = CallId::from_wire("c1");
    let mut context = ToolContext::new();
    let read = FileRead::new("/home/sk-1/a.rs", content_hash(b""));
    context
        .insert_result(FilesRead(vec![read]))
        .expect("inserted");
    let facts: ResultFacts = [(call.clone(), context.result_context())]
        .into_iter()
        .collect();
    let name = ToolName::new("read").expect("a name");
    let results = Message::tool_result(call.clone(), name, "a.rs");
    let results = Entry::new(results).with_facts(facts);
    let mut pushed = Conversation::new();
    pushed.push(results.clone());
    writer.save("pushed", &mut pushed);
    let mut first = Conversation::from_messages([Message::user("before")]);
    writer.save("reset", &mut first);
    let mut replaced = Conversation::new();
    replaced.push(results);
    let reset = writer.save("reset", &mut replaced);
    assert!(matches!(reset.as_slice(), [only] if matches!(only.change, Change::Reset { .. })));
    writer.flush().expect("flushed");

    rewrite(&*store, Author::plugin("redact"), &redact()).expect("rewritten");
    let session = Session::read(&*store).expect("read");
    for agent in session.agents {
        let facts = agent.conversation.entries().find_map(|entry| {
            // Facts saved without their call's place pair with it by id.
            let at = CallRef {
                reply: entry.id,
                index: 0,
            };
            let facts = entry.facts.of([(at, &call)]).into_iter().next()??;
            let read = facts.get::<FilesRead>().ok()??;
            Some(read.paths().map(str::to_owned).collect::<Vec<_>>())
        });
        assert_eq!(
            facts,
            Some(vec!["/home/[R]/a.rs".to_owned()]),
            "{}",
            agent.id
        );
    }
}
