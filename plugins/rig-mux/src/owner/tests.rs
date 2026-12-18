use super::*;
use std::io::BufReader;
use std::path::PathBuf;

/// The value of an `Option` the test needs, else it fails.
macro_rules! need {
    ($value:expr) => {{
        let found = $value;
        assert!(
            found.is_some(),
            "expected a value for `{}`",
            stringify!($value)
        );
        let Some(value) = found else { return };
        value
    }};
}

/// A file path of this test's own, removed when dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let file = format!("rig-mux-owner-{}-{name}", std::process::id());
        let path = std::env::temp_dir().join(file);
        let _ = std::fs::remove_file(&path);
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn list(items: usize, multiple: bool, free_text: bool) -> ChoiceList {
    let item = Item {
        label: "item".into(),
        detail: None,
        more: None,
        checked: false,
        parent: None,
    };
    ChoiceList {
        token: Uuid::new_v4(),
        title: "title".into(),
        body: String::new(),
        items: vec![item; items],
        selected: 0,
        multiple,
        open_all: false,
        free_text,
        secret: false,
        ..ChoiceList::default()
    }
}

fn subscribe(version: u32, session: &str) -> Request {
    Request::Subscribe {
        version,
        session: session.into(),
    }
}

/// A repeat of a command answers what the first got, the same id with
/// another command conflicts, and a runtime that keeps no more receipts
/// says so instead of forgetting one.
#[test]
fn a_repeated_command_answers_its_first_receipt() {
    let mut receipts = Receipts::open(None);
    let (first, other) = (Uuid::new_v4(), Uuid::new_v4());
    assert_eq!(receipts.seen(&first, 1), None);
    assert_eq!(receipts.status(&first), Receipt::Unknown);
    receipts.record(first, 1, Receipt::Delivered);
    receipts.record(other, 2, Receipt::Rejected);
    for _ in 0..3 {
        assert_eq!(receipts.seen(&first, 1), Some(Receipt::Delivered));
    }
    assert_eq!(receipts.seen(&first, 9), Some(Receipt::Conflict));
    assert_eq!(receipts.status(&first), Receipt::Delivered);
    assert_eq!(receipts.status(&other), Receipt::Rejected);
    assert!(!receipts.full());
    for key in 0..RECEIPTS as u64 {
        receipts.record(Uuid::new_v4(), key, Receipt::Delivered);
    }
    assert!(receipts.full());
    // Nothing was let go to make room.
    assert_eq!(receipts.seen(&first, 1), Some(Receipt::Delivered));
}

/// The next runtime knows what became of a command the agent took in, not
/// of one whose runtime ended first, and the journal holds ids and
/// outcomes only.
#[test]
fn the_journal_tells_the_next_runtime_only_of_commands_handed_over() {
    let scratch = Scratch::new("journal");
    let (taken, refused, lost) = (Uuid::new_v4(), Uuid::new_v4(), Uuid::new_v4());
    {
        let mut receipts = Receipts::open(Some(&scratch.0));
        receipts.record(taken, 11, Receipt::Delivered);
        receipts.record(refused, 12, Receipt::Rejected);
        receipts.written();
        // The runtime ends before this one is handed over.
        receipts.record(lost, 13, Receipt::Delivered);
    }
    let text = need!(std::fs::read_to_string(&scratch.0).ok());
    assert_eq!(text.lines().count(), 2);
    assert!(
        text.lines().all(|line| journalled(line).is_some()),
        "{text}"
    );
    // An id, a space and a letter: nothing of what was asked.
    assert!(text.lines().all(|line| line.len() == 38), "{text}");

    let mut next = Receipts::open(Some(&scratch.0));
    assert_eq!(next.status(&taken), Receipt::Delivered);
    assert_eq!(next.status(&refused), Receipt::Rejected);
    assert_eq!(next.status(&lost), Receipt::Unknown);
    // The new runtime cannot establish that a repeated Act is identical.
    assert_eq!(next.seen(&taken, 999), Some(Receipt::Conflict));
    assert_eq!(next.seen(&lost, 13), None);
    // The runtime after that still knows.
    next.record(lost, 13, Receipt::Stale);
    next.written();
    drop(next);
    let last = Receipts::open(Some(&scratch.0));
    assert_eq!(last.status(&taken), Receipt::Delivered);
    assert_eq!(last.status(&lost), Receipt::Stale);
}

/// A journal longer than the bound is cut to its newest receipts, and a
/// line that is no receipt is passed over.
#[test]
fn a_long_journal_keeps_its_newest_receipts() {
    let scratch = Scratch::new("long-journal");
    let ids: Vec<Uuid> = (0..RECEIPTS + 3).map(|_| Uuid::new_v4()).collect();
    let mut text = String::from("not a receipt\n");
    for id in &ids {
        text.push_str(&need!(journal_line(*id, Receipt::Delivered)));
    }
    need!(std::fs::write(&scratch.0, text).ok());
    let receipts = Receipts::open(Some(&scratch.0));
    assert_eq!(receipts.earlier.len(), RECEIPTS);
    assert_eq!(receipts.status(need!(ids.first())), Receipt::Unknown);
    assert_eq!(receipts.status(need!(ids.last())), Receipt::Delivered);
    let kept = need!(std::fs::read_to_string(&scratch.0).ok());
    assert_eq!(kept.lines().count(), RECEIPTS);
    assert_eq!(journal_line(Uuid::new_v4(), Receipt::Busy), None);
    assert_eq!(journal_line(Uuid::new_v4(), Receipt::Conflict), None);
}

/// An answer is one the list offers, or it is rejected before any command
/// is triggered.
#[test]
fn an_answer_must_be_one_the_list_offers() {
    let single = list(3, false, false);
    let several = list(3, true, true);
    let answer = |items: &[usize], text: Option<&str>| (items.to_vec(), text.map(String::from));
    assert!(offers(&single, None));
    assert!(offers(&single, Some(&answer(&[2], None))));
    assert!(offers(&single, Some(&answer(&[], None))));
    assert!(offers(&several, Some(&answer(&[0, 2], Some("typed")))));
    for (list, refused) in [
        (&single, answer(&[3], None)),
        (&single, answer(&[0, 1], None)),
        (&single, answer(&[0], Some("typed"))),
        (&several, answer(&[2, 0], None)),
        (&several, answer(&[1, 1], None)),
        (&several, answer(&[0, usize::MAX], None)),
    ] {
        assert!(!offers(list, Some(&refused)), "{refused:?}");
    }
}

/// Choices keep the order they were first offered in.
#[test]
fn choices_are_listed_in_the_order_they_were_offered() {
    let mut choices = HashMap::new();
    let mut tokens = Vec::new();
    for order in [5_u64, 1, 9, 3, 7, 2] {
        let list = list(1, false, false);
        tokens.push((order, list.token));
        choices.insert(
            order * 31 % 17,
            Offered {
                order,
                list,
                actions: Actions::Commands(None, vec![]),
            },
        );
    }
    tokens.sort();
    let listed: Vec<Uuid> = ordered(&choices).iter().map(|list| list.token).collect();
    let wanted: Vec<Uuid> = tokens.iter().map(|(_, token)| *token).collect();
    assert_eq!(listed, wanted);
}

/// A newer client is spoken to in this owner's version, an older one than
/// it supports, another session and a first request that does not
/// subscribe are refused, without repeating what was sent.
#[test]
fn a_client_is_answered_in_a_version_both_speak() {
    assert_eq!(
        negotiate(&subscribe(wire::VERSION, "s"), "s"),
        Ok(wire::VERSION)
    );
    assert_eq!(
        negotiate(&subscribe(wire::VERSION + 7, "s"), "s"),
        Ok(wire::VERSION)
    );
    assert_eq!(
        negotiate(&subscribe(wire::MIN_VERSION, "s"), "s"),
        Ok(wire::MIN_VERSION)
    );
    let other = negotiate(&subscribe(wire::VERSION, "a-private-name"), "s");
    assert!(other.is_err_and(|why| !why.contains("a-private-name")));
    assert!(negotiate(&subscribe(wire::MIN_VERSION - 1, "s"), "s").is_err());
    assert!(negotiate(&Request::Status(Uuid::new_v4()), "s").is_err());
}

/// A reader is welcomed, gets each batch whole and in order, and is
/// reported gone as soon as it disconnects.
#[test]
fn a_reader_gets_batches_in_order_and_is_forgotten_when_it_leaves() {
    let (server, client) = need!(UnixStream::pair().ok());
    let (tx, input) = bounded(8);
    let runtime = Uuid::new_v4();
    let serving =
        std::thread::spawn(move || attach(server, "s".into(), runtime, tx, Wake::new(|| {})));
    let mut writer = need!(client.try_clone().ok());
    let mut reader = BufReader::new(client);
    need!(wire::write(&mut writer, &subscribe(wire::VERSION, "s")).ok());
    let welcome = need!(wire::read::<Record>(&mut reader).ok());
    assert!(matches!(
        welcome,
        Record::Welcome { version, runtime: named, .. } if version == wire::VERSION && named == runtime
    ));
    let first = need!(input.recv().ok());
    assert!(matches!(
        first.event,
        Event::Request(Request::Subscribe { .. })
    ));
    let ids = [Uuid::new_v4(), Uuid::new_v4(), Uuid::new_v4()];
    let outcome = |id| Record::Outcome {
        id,
        receipt: Receipt::Delivered,
    };
    let [a, b, c] = ids;
    need!(
        first
            .from
            .try_send(Arc::new(vec![outcome(a), outcome(b)]))
            .ok()
    );
    need!(first.from.try_send(one(outcome(c))).ok());
    for wanted in ids {
        let record = need!(wire::read::<Record>(&mut reader).ok());
        assert!(matches!(record, Record::Outcome { id, .. } if id == wanted));
    }
    need!(wire::write(&mut writer, &Request::Status(a)).ok());
    let asked = need!(input.recv().ok());
    assert!(matches!(asked.event, Event::Request(Request::Status(id)) if id == a));
    assert!(asked.from.same_channel(&first.from));

    drop(writer);
    drop(reader);
    let gone = need!(input.recv().ok());
    assert!(matches!(gone.event, Event::Gone));
    assert!(gone.from.same_channel(&first.from));
    assert!(need!(serving.join().ok()).is_ok());
}

/// A connection for another session is refused and one that sends nothing
/// costs the owner no event.
#[test]
fn a_refused_or_silent_connection_reaches_no_frame() {
    let (server, client) = need!(UnixStream::pair().ok());
    let (tx, input) = bounded(8);
    let serving = std::thread::spawn(move || {
        attach(server, "s".into(), Uuid::new_v4(), tx, Wake::new(|| {}))
    });
    let mut writer = need!(client.try_clone().ok());
    let mut reader = BufReader::new(client);
    need!(wire::write(&mut writer, &subscribe(wire::VERSION, "other")).ok());
    let answer = need!(wire::read::<Record>(&mut reader).ok());
    assert!(matches!(answer, Record::Refused(_)));
    assert!(need!(serving.join().ok()).is_ok());
    assert!(input.try_recv().is_err());

    let (server, probe) = need!(UnixStream::pair().ok());
    let (tx, input) = bounded(8);
    drop(probe);
    let ended = attach(server, "s".into(), Uuid::new_v4(), tx, Wake::new(|| {}));
    assert!(ended.is_err());
    assert!(input.try_recv().is_err());
}

#[test]
fn falling_behind_closes_both_halves_even_if_input_keeps_a_sender() {
    use std::io::Read;
    let (socket, mut client) = need!(UnixStream::pair().ok());
    let (queue, _unread) = bounded(1);
    let peer = Output {
        queue,
        socket: Arc::new(socket),
    };
    let input = peer.clone();
    let batch = one(Record::Refused("trial".into()));
    assert!(peer.try_send(batch.clone()).is_ok());
    assert!(peer.try_send(batch).is_err());
    assert!(
        client
            .set_read_timeout(Some(Duration::from_secs(1)))
            .is_ok()
    );
    assert_eq!(client.read(&mut [0]).ok(), Some(0));
    assert!(client.write_all(b"late").is_err());
    drop(input);
}

/// A list keeps its token while its items stay the same ones in the same
/// places, counting what else changed, and gets a new one when they do
/// not: an answer's positions never mean another item.
#[test]
fn a_list_keeps_its_token_until_its_items_change() {
    let first = revised(None, list(3, true, false));
    assert!(!first.token.is_nil());
    let same = revised(Some(&first), list(3, true, false));
    assert_eq!((same.token, same.revision), (first.token, first.revision));

    let mut ticked = list(3, true, false);
    if let Some(item) = ticked.items.first_mut() {
        item.checked = true;
    }
    ticked.body = "1 change".into();
    ticked.preview = Some("about the first".into());
    let ticked = revised(Some(&first), ticked);
    assert_eq!(ticked.token, first.token);
    assert_eq!(ticked.revision, first.revision + 1);
    assert!(same_shape(&first, &ticked));

    let mut renamed = list(3, true, false);
    if let Some(item) = renamed.items.last_mut() {
        item.label = "another".into();
    }
    let longer = list(4, true, false);
    let single = list(3, false, false);
    for other in [renamed, longer, single] {
        let other = revised(Some(&ticked), other);
        assert_ne!(other.token, ticked.token);
        assert!(!same_shape(&ticked, &other));
    }
}

/// The paths a reader completes: each directory once, before what it
/// holds, files outside the root left out, no more than the bound.
#[test]
fn paths_list_each_directory_before_its_files_within_the_bound() {
    let root = Path::new("/project");
    let files: Vec<PathBuf> = [
        "a.rs",
        "src/b.rs",
        "src/deep/c.rs",
        "src/d.rs",
        "~/e",
        "x:y",
    ]
    .iter()
    .map(|file| root.join(file))
    .chain([PathBuf::from("/elsewhere/secret")])
    .collect();
    let (paths, more) = relative_paths(root, &files, 100);
    assert!(!more);
    assert_eq!(
        paths,
        [
            "a.rs",
            "src/",
            "src/b.rs",
            "src/deep/",
            "src/deep/c.rs",
            "src/d.rs",
            "./~/",
            "./~/e",
            "./x:y"
        ]
    );
    let (cut, more) = relative_paths(root, &files, 4);
    assert!(more);
    assert_eq!(cut, paths.iter().take(4).cloned().collect::<Vec<_>>());
    let (all, more) = relative_paths(root, &files, paths.len());
    assert!(!more);
    assert_eq!(all, paths);
}

#[test]
fn an_unchanged_label_cannot_retarget_an_answer() {
    let mut offered = Offered {
        order: 1,
        list: revised(None, list(1, false, false)),
        actions: Actions::Commands(None, vec!["first".into()]),
    };
    for next in [
        Actions::Commands(None, vec!["second".into()]),
        Actions::Commands(Some(Entity::PLACEHOLDER), vec!["second".into()]),
        Actions::Answers(None, vec!["yes".into()]),
        Actions::Answers(None, vec!["no".into()]),
    ] {
        let token = offered.list.token;
        offered.update(next, list(1, false, false));
        assert_ne!(token, offered.list.token);
    }
}

#[test]
fn a_large_update_is_reassembled_before_delivery_or_rejected_as_incomplete() {
    let text = "界+".repeat(wire::MAX as usize / 4);
    let mut stream = Vec::new();
    assert!(wire::write_update(&mut stream, &Record::Refused(text.clone())).is_ok());
    assert!(stream.len() as u64 > wire::MAX);
    assert!(
        stream
            .split_inclusive(|c| *c == b'\n')
            .all(|line| line.len() as u64 <= wire::MAX)
    );
    assert!(
        matches!(wire::read_update(&mut stream.as_slice()),Ok(Record::Refused(received)) if received==text)
    );
    stream.truncate(wire::MAX as usize);
    assert!(wire::read_update(&mut stream.as_slice()).is_err());
}
